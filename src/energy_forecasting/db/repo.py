"""Read and write the production-loop tables."""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

VARIABLES = {
    "power_mw": "MW",
    "ghi_wm2": "W/m2",
    "temp_c": "C",
    "cloud_cover_pct": "pct",
}


def _dumps(payload: Any) -> str:
    return json.dumps(payload, default=str)


def upsert_series(conn, rows: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    """Insert or update series metadata. Returns ``(plant_id, variable) -> series_id``."""
    ids: dict[tuple[str, str], int] = {}
    statement = text(
        """
        INSERT INTO series (plant_id, variable, unit, capacity_mw, lat, lon)
        VALUES (:plant_id, :variable, :unit, :capacity_mw, :lat, :lon)
        ON CONFLICT (plant_id, variable) DO UPDATE SET
            unit = EXCLUDED.unit,
            capacity_mw = EXCLUDED.capacity_mw,
            lat = EXCLUDED.lat,
            lon = EXCLUDED.lon
        RETURNING series_id
        """
    )
    for row in rows:
        series_id = conn.execute(statement, row).scalar_one()
        ids[(row["plant_id"], row["variable"])] = int(series_id)
    return ids


def upsert_observations(conn, rows: list[dict[str, Any]], *, chunk: int = 5000) -> int:
    """Upsert measurement rows. Returns the number of rows submitted."""
    statement = text(
        """
        INSERT INTO observations (series_id, obs_time, value)
        VALUES (:series_id, :obs_time, :value)
        ON CONFLICT (series_id, obs_time) DO UPDATE SET
            value = EXCLUDED.value,
            ingested_at = now()
        """
    )
    for start in range(0, len(rows), chunk):
        conn.execute(statement, rows[start : start + chunk])
    return len(rows)


def read_plant_metadata(engine: Engine) -> pd.DataFrame:
    """One row per plant from the power series."""
    frame = pd.read_sql(
        text(
            """
            SELECT plant_id, capacity_mw, lat, lon
            FROM series
            WHERE variable = 'power_mw'
            ORDER BY plant_id
            """
        ),
        engine,
    )
    return frame


def read_observations(
    engine: Engine,
    *,
    start: datetime,
    end: datetime,
    plant_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Wide hourly frame: timestamp, plant_id, power_mw, weather, capacity, lat, lon."""
    params: dict[str, Any] = {"start": start, "end": end}
    clause = ""
    if plant_ids:
        names = [f"p{i}" for i in range(len(plant_ids))]
        clause = "AND s.plant_id IN (" + ", ".join(f":{name}" for name in names) + ")"
        params.update(dict(zip(names, plant_ids, strict=True)))
    frame = pd.read_sql(
        text(
            f"""
            SELECT s.plant_id, s.variable, s.capacity_mw, s.lat, s.lon,
                   o.obs_time AS timestamp, o.value
            FROM observations AS o
            INNER JOIN series AS s ON s.series_id = o.series_id
            WHERE o.obs_time >= :start
              AND o.obs_time <= :end
              {clause}
            """
        ),
        engine,
        params=params,
    )
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "plant_id",
                "power_mw",
                "ghi_wm2",
                "temp_c",
                "cloud_cover_pct",
                "capacity_mw",
                "lat",
                "lon",
            ]
        )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    meta = (
        frame[["plant_id", "capacity_mw", "lat", "lon"]]
        .drop_duplicates("plant_id")
        .set_index("plant_id")
    )
    wide = frame.pivot_table(
        index=["timestamp", "plant_id"],
        columns="variable",
        values="value",
        aggfunc="last",
    ).reset_index()
    wide.columns.name = None
    for column in ("power_mw", "ghi_wm2", "temp_c", "cloud_cover_pct"):
        if column not in wide.columns:
            wide[column] = float("nan")
    wide["capacity_mw"] = wide["plant_id"].map(meta["capacity_mw"])
    wide["lat"] = wide["plant_id"].map(meta["lat"])
    wide["lon"] = wide["plant_id"].map(meta["lon"])
    return wide.sort_values(["timestamp", "plant_id"]).reset_index(drop=True)


def power_series_ids(engine: Engine) -> dict[str, int]:
    """Map plant_id to the power_mw series id."""
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT plant_id, series_id FROM series WHERE variable = 'power_mw'")
        ).fetchall()
    return {str(plant_id): int(series_id) for plant_id, series_id in rows}


def register_model_version(
    engine: Engine,
    *,
    name: str,
    family: str,
    stage: str,
    version: str | None = None,
    trained_from: datetime | None = None,
    trained_until: datetime | None = None,
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    artifact: bytes | None = None,
    artifact_uri: str | None = None,
    mlflow_run_id: str | None = None,
) -> dict[str, Any]:
    """Insert a model version. Promotes ``stage`` by demoting other rows of the same name."""
    with engine.begin() as conn:
        if version is None:
            current = conn.execute(
                text("SELECT COUNT(*) FROM model_versions WHERE name = :name"),
                {"name": name},
            ).scalar_one()
            version = str(int(current) + 1)
        if stage == "Production":
            conn.execute(
                text(
                    """
                    UPDATE model_versions
                    SET stage = 'Archived'
                    WHERE name = :name AND stage = 'Production'
                    """
                ),
                {"name": name},
            )
        row = conn.execute(
            text(
                """
                INSERT INTO model_versions (
                    name, version, family, stage, trained_from, trained_until,
                    params, metrics, artifact, artifact_uri, mlflow_run_id
                )
                VALUES (
                    :name, :version, :family, :stage, :trained_from, :trained_until,
                    CAST(:params AS jsonb), CAST(:metrics AS jsonb),
                    :artifact, :artifact_uri, :mlflow_run_id
                )
                RETURNING model_version_id, name, version, family, stage
                """
            ),
            {
                "name": name,
                "version": version,
                "family": family,
                "stage": stage,
                "trained_from": trained_from,
                "trained_until": trained_until,
                "params": _dumps(params or {}),
                "metrics": _dumps(metrics or {}),
                "artifact": artifact,
                "artifact_uri": artifact_uri,
                "mlflow_run_id": mlflow_run_id,
            },
        ).mappings().one()
    return dict(row)


def get_model_version(
    engine: Engine,
    name: str,
    version: str | None = None,
    *,
    stage: str | None = None,
) -> dict[str, Any] | None:
    """Fetch one model version. ``version`` wins; otherwise the requested stage, else latest."""
    with engine.connect() as conn:
        if version is not None:
            row = conn.execute(
                text(
                    """
                    SELECT * FROM model_versions
                    WHERE name = :name AND version = :version
                    """
                ),
                {"name": name, "version": version},
            ).mappings().first()
        elif stage is not None:
            row = conn.execute(
                text(
                    """
                    SELECT * FROM model_versions
                    WHERE name = :name AND stage = :stage
                    ORDER BY model_version_id DESC
                    LIMIT 1
                    """
                ),
                {"name": name, "stage": stage},
            ).mappings().first()
        else:
            row = conn.execute(
                text(
                    """
                    SELECT * FROM model_versions
                    WHERE name = :name
                    ORDER BY model_version_id DESC
                    LIMIT 1
                    """
                ),
                {"name": name},
            ).mappings().first()
    return dict(row) if row is not None else None


def replace_forecasts(
    engine: Engine,
    rows: list[dict[str, Any]],
    *,
    model_version_id: int,
    issue_time: datetime,
    backtest_run_id: int | None = None,
) -> int:
    """Delete then insert one vintage. A re-run of the same issue replaces those rows only."""
    if not rows:
        return 0
    with engine.begin() as conn:
        if backtest_run_id is None:
            conn.execute(
                text(
                    """
                    DELETE FROM forecasts
                    WHERE model_version_id = :model_version_id
                      AND issue_time = :issue_time
                      AND backtest_run_id IS NULL
                    """
                ),
                {"model_version_id": model_version_id, "issue_time": issue_time},
            )
        else:
            conn.execute(
                text(
                    """
                    DELETE FROM forecasts
                    WHERE model_version_id = :model_version_id
                      AND issue_time = :issue_time
                      AND backtest_run_id = :backtest_run_id
                    """
                ),
                {
                    "model_version_id": model_version_id,
                    "issue_time": issue_time,
                    "backtest_run_id": backtest_run_id,
                },
            )
        conn.execute(
            text(
                """
                INSERT INTO forecasts (
                    model_version_id, series_id, issue_time, target_time,
                    quantile, value, backtest_run_id
                )
                VALUES (
                    :model_version_id, :series_id, :issue_time, :target_time,
                    :quantile, :value, :backtest_run_id
                )
                """
            ),
            rows,
        )
    return len(rows)


def count_forecasts(
    engine: Engine,
    *,
    model_version_id: int,
    issue_time: datetime,
    backtest_run_id: int | None = None,
) -> int:
    clause = "AND backtest_run_id IS NULL" if backtest_run_id is None else "AND backtest_run_id = :backtest_run_id"
    with engine.connect() as conn:
        return int(
            conn.execute(
                text(
                    f"""
                    SELECT COUNT(*) FROM forecasts
                    WHERE model_version_id = :model_version_id
                      AND issue_time = :issue_time
                      {clause}
                    """
                ),
                {
                    "model_version_id": model_version_id,
                    "issue_time": issue_time,
                    "backtest_run_id": backtest_run_id,
                },
            ).scalar_one()
        )


def record_pipeline_run(
    engine: Engine,
    *,
    as_of: date,
    status: str,
    steps: dict[str, Any],
    finished: bool,
) -> None:
    finished_at = datetime.now().astimezone() if finished else None
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO pipeline_runs (as_of, status, steps, started_at, finished_at)
                VALUES (:as_of, :status, CAST(:steps AS jsonb), now(), :finished_at)
                ON CONFLICT (as_of) DO UPDATE SET
                    status = EXCLUDED.status,
                    steps = EXCLUDED.steps,
                    finished_at = EXCLUDED.finished_at
                """
            ),
            {
                "as_of": as_of,
                "status": status,
                "steps": _dumps(steps),
                "finished_at": finished_at,
            },
        )


def latest_successful_as_of(engine: Engine) -> date | None:
    with engine.connect() as conn:
        value = conn.execute(
            text(
                """
                SELECT as_of FROM pipeline_runs
                WHERE status IN ('success', 'degraded')
                ORDER BY as_of DESC
                LIMIT 1
                """
            )
        ).scalar()
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def upsert_daily_score(engine: Engine, row: dict[str, Any]) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO daily_scores (
                    score_date, model_version_id, pinball_q10, pinball_q50,
                    pinball_q90, pi_coverage, n_points
                )
                VALUES (
                    :score_date, :model_version_id, :pinball_q10, :pinball_q50,
                    :pinball_q90, :pi_coverage, :n_points
                )
                ON CONFLICT (score_date, model_version_id) DO UPDATE SET
                    pinball_q10 = EXCLUDED.pinball_q10,
                    pinball_q50 = EXCLUDED.pinball_q50,
                    pinball_q90 = EXCLUDED.pinball_q90,
                    pi_coverage = EXCLUDED.pi_coverage,
                    n_points = EXCLUDED.n_points
                """
            ),
            row,
        )


def recent_daily_scores(engine: Engine, *, days: int) -> pd.DataFrame:
    return pd.read_sql(
        text(
            """
            SELECT s.score_date, s.pinball_q10, s.pinball_q50, s.pinball_q90,
                   s.pi_coverage, s.n_points, m.name AS model_name, m.version AS model_version
            FROM daily_scores AS s
            INNER JOIN model_versions AS m ON m.model_version_id = s.model_version_id
            ORDER BY s.score_date DESC
            LIMIT :days
            """
        ),
        engine,
        params={"days": days},
    )


def upsert_drift_report(engine: Engine, row: dict[str, Any]) -> None:
    payload = dict(row)
    payload["feature_psi"] = _dumps(payload["feature_psi"])
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO drift_reports (
                    report_date, feature_psi, prediction_psi, dataset_drift, report_path
                )
                VALUES (
                    :report_date, CAST(:feature_psi AS jsonb), :prediction_psi,
                    :dataset_drift, :report_path
                )
                ON CONFLICT (report_date) DO UPDATE SET
                    feature_psi = EXCLUDED.feature_psi,
                    prediction_psi = EXCLUDED.prediction_psi,
                    dataset_drift = EXCLUDED.dataset_drift,
                    report_path = EXCLUDED.report_path,
                    created_at = now()
                """
            ),
            payload,
        )


def latest_drift_report(engine: Engine) -> dict[str, Any] | None:
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT report_date, feature_psi, prediction_psi, dataset_drift, report_path
                FROM drift_reports
                ORDER BY report_date DESC
                LIMIT 1
                """
            )
        ).mappings().first()
    if row is None:
        return None
    payload = dict(row)
    psi = payload["feature_psi"]
    if isinstance(psi, str):
        payload["feature_psi"] = json.loads(psi)
    return payload


def insert_backtest_run(
    engine: Engine,
    *,
    model_version_id: int,
    window_start: datetime,
    window_end: datetime,
    status: str,
    metrics: dict[str, Any],
) -> int:
    with engine.begin() as conn:
        return int(
            conn.execute(
                text(
                    """
                    INSERT INTO backtest_runs (
                        model_version_id, window_start, window_end, status, metrics
                    )
                    VALUES (
                        :model_version_id, :window_start, :window_end, :status,
                        CAST(:metrics AS jsonb)
                    )
                    RETURNING backtest_run_id
                    """
                ),
                {
                    "model_version_id": model_version_id,
                    "window_start": window_start,
                    "window_end": window_end,
                    "status": status,
                    "metrics": _dumps(metrics),
                },
            ).scalar_one()
        )


def read_query(engine: Engine, sql: str) -> pd.DataFrame:
    return pd.read_sql(text(sql), engine)


def count_observations(engine: Engine) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text("SELECT COUNT(*) FROM observations")).scalar_one())


def read_forecast_vintage(
    engine: Engine,
    *,
    model_version_id: int,
    issue_time: datetime,
) -> pd.DataFrame:
    """Wide P10/P50/P90 frame for one live vintage."""
    frame = pd.read_sql(
        text(
            """
            SELECT s.plant_id, f.target_time, f.horizon_h AS horizon, f.quantile, f.value
            FROM forecasts AS f
            INNER JOIN series AS s ON s.series_id = f.series_id
            WHERE f.model_version_id = :model_version_id
              AND f.issue_time = :issue_time
              AND f.backtest_run_id IS NULL
            """
        ),
        engine,
        params={"model_version_id": model_version_id, "issue_time": issue_time},
    )
    if frame.empty:
        return frame
    frame["target_time"] = pd.to_datetime(frame["target_time"], utc=True)
    wide = frame.pivot_table(
        index=["plant_id", "target_time", "horizon"],
        columns="quantile",
        values="value",
        aggfunc="last",
    ).reset_index()
    wide.columns.name = None
    renamed = {}
    for column in list(wide.columns):
        if isinstance(column, (int, float, Decimal)):
            renamed[column] = f"pred_q{int(round(float(column) * 100)):02d}"
    return wide.rename(columns=renamed)
