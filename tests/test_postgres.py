"""Postgres integration: migrations, ingest, queries, the daily flow, backtests."""

from __future__ import annotations

import os
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("psycopg")
pytest.importorskip("lightgbm")

from sqlalchemy import text

from energy_forecasting.backtest import InSampleWindowError, run_backtest
from energy_forecasting.config import ROOT_DIR
from energy_forecasting.db.engine import get_engine
from energy_forecasting.db.ingest import ingest_frame
from energy_forecasting.db.migrate import apply_migrations
from energy_forecasting.db.repo import (
    count_forecasts,
    count_observations,
    read_query,
    register_model_version,
)
from energy_forecasting.model.lgbm import LGBMQuantileForecaster
from energy_forecasting.model.metrics import pinball_loss
from energy_forecasting.pipeline.features import build_issue_frame, usable_feature_columns
from energy_forecasting.pipeline.steps import issue_timestamp, run_daily

pytestmark = pytest.mark.postgres


@pytest.fixture
def pg():
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    engine = get_engine(url)
    apply_migrations(engine)
    apply_migrations(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                TRUNCATE forecasts, observations, daily_scores, drift_reports,
                         pipeline_runs, backtest_runs, model_versions, series
                RESTART IDENTITY CASCADE
                """
            )
        )
    yield engine
    engine.dispose()


def test_migrations_are_idempotent(pg):
    again = apply_migrations(pg)
    assert again == []


def test_ingest_is_idempotent(pg, synthetic_hourly, synthetic_metadata):
    first = ingest_frame(synthetic_hourly, synthetic_metadata, pg, migrate=False)
    second = ingest_frame(synthetic_hourly, synthetic_metadata, pg, migrate=False)
    assert first == second
    assert count_observations(pg) == first


def test_pinball_query_matches_metrics(pg):
    registered = register_model_version(
        pg,
        name="lgbm-solar-quantile",
        version="1",
        family="lightgbm",
        stage="Production",
        params={},
        metrics={},
    )
    ingest_frame(
        pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2020-01-01 01:00", tz="UTC")],
                "plant_id": ["DE_PV_001"],
                "power_mw": [5.0],
                "ghi_wm2": [100.0],
                "temp_c": [10.0],
                "cloud_cover_pct": [1.0],
            }
        ),
        pd.DataFrame(
            {"plant_id": ["DE_PV_001"], "capacity_mw": [20.0], "lat": [51.0], "lon": [10.0]}
        ),
        pg,
        migrate=False,
    )
    with pg.begin() as conn:
        series_id = conn.execute(text("SELECT series_id FROM series WHERE variable = 'power_mw'")).scalar_one()
        model_version_id = int(registered["model_version_id"])
        conn.execute(
            text(
                """
                INSERT INTO forecasts (
                    model_version_id, series_id, issue_time, target_time, quantile, value
                )
                VALUES
                    (:id, :series_id, '2020-01-01 00:00+00', '2020-01-01 01:00+00', 0.1, 1.0),
                    (:id, :series_id, '2020-01-01 00:00+00', '2020-01-01 01:00+00', 0.5, 4.0),
                    (:id, :series_id, '2020-01-01 00:00+00', '2020-01-01 01:00+00', 0.9, 6.0)
                """
            ),
            {"id": model_version_id, "series_id": int(series_id)},
        )
    pinball = read_query(pg, (ROOT_DIR / "sql" / "queries" / "pinball_by_month.sql").read_text(encoding="utf-8"))
    q50 = pinball.loc[np.isclose(pinball["quantile"].astype(float), 0.5), "pinball"].iloc[0]
    assert float(q50) == pytest.approx(pinball_loss([5.0], [4.0], 0.5))

    coverage = read_query(pg, (ROOT_DIR / "sql" / "queries" / "coverage_by_horizon.sql").read_text(encoding="utf-8"))
    assert float(coverage.iloc[0]["coverage"]) == pytest.approx(1.0)
    assert int(coverage.iloc[0]["horizon_h"]) == 1

    latest = read_query(
        pg,
        (ROOT_DIR / "sql" / "queries" / "latest_forecast_per_series.sql").read_text(encoding="utf-8"),
    )
    assert len(latest) == 3


def _register_fitted(pg, synthetic_hourly, synthetic_metadata) -> int:
    ingest_frame(synthetic_hourly, synthetic_metadata, pg, migrate=False)
    issue = pd.Timestamp("2019-06-02 00:00", tz="UTC")
    frame = build_issue_frame(synthetic_hourly, synthetic_metadata, issue, include_solar=False)
    columns = usable_feature_columns(frame)
    model = LGBMQuantileForecaster(n_estimators=15, min_data_in_leaf=1)
    model.fit(frame, columns)
    registered = register_model_version(
        pg,
        name="lgbm-solar-quantile",
        family="lightgbm",
        stage="Production",
        trained_from=issue_timestamp(date(2019, 6, 2)),
        trained_until=issue_timestamp(date(2019, 6, 2)),
        artifact=model.to_bytes(),
        params={"features": columns},
        metrics={},
    )
    return int(registered["model_version_id"])


def test_daily_flow_is_idempotent(pg, synthetic_hourly, synthetic_metadata):
    model_version_id = _register_fitted(pg, synthetic_hourly, synthetic_metadata)
    as_of = date(2019, 6, 3)
    first = run_daily(
        as_of,
        engine=pg,
        hourly=synthetic_hourly,
        metadata=synthetic_metadata,
        include_solar=False,
        dry_run_issue=True,
    )
    second = run_daily(
        as_of,
        engine=pg,
        hourly=synthetic_hourly,
        metadata=synthetic_metadata,
        include_solar=False,
        dry_run_issue=True,
    )
    assert first["status"] == "degraded"
    assert first["n_forecasts"] == second["n_forecasts"]
    assert first["n_forecasts"] == count_forecasts(
        pg, model_version_id=model_version_id, issue_time=issue_timestamp(as_of)
    )
    assert first["n_forecasts"] == 2 * 24 * 3


def test_daily_flow_aci_is_idempotent(pg, synthetic_hourly, synthetic_metadata):
    _register_fitted(pg, synthetic_hourly, synthetic_metadata)
    as_of = date(2019, 6, 3)
    first = run_daily(
        as_of,
        engine=pg,
        hourly=synthetic_hourly,
        metadata=synthetic_metadata,
        include_solar=False,
        dry_run_issue=True,
        interval_method="aci",
        aci_gamma=0.01,
    )
    second = run_daily(
        as_of,
        engine=pg,
        hourly=synthetic_hourly,
        metadata=synthetic_metadata,
        include_solar=False,
        dry_run_issue=True,
        interval_method="aci",
        aci_gamma=0.01,
    )
    assert first["steps"]["interval_method"] == "aci"
    assert first["n_forecasts"] == second["n_forecasts"]


def test_backtest_refuses_in_sample_and_scores_a_later_window(pg, synthetic_hourly, synthetic_metadata):
    _register_fitted(pg, synthetic_hourly, synthetic_metadata)
    with pytest.raises(InSampleWindowError):
        run_backtest(
            pg,
            model_name="lgbm-solar-quantile",
            start=date(2019, 6, 2),
            end=date(2019, 6, 2),
            include_solar=False,
        )
    result = run_backtest(
        pg,
        model_name="lgbm-solar-quantile",
        start=date(2019, 6, 3),
        end=date(2019, 6, 4),
        include_solar=False,
        write_forecasts=True,
    )
    assert result["backtest_run_id"] > 0
    assert result["metrics"]["n"] > 0
    assert np.isfinite(result["metrics"]["overall"]["pinball_q50"])
