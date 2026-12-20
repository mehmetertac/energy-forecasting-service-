"""Plain step functions for the daily loop. Prefect wraps them in flow.py."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

# LightGBM must load before pandas. Pandas imports pyarrow, and on Windows that
# order makes a later booster.predict call an access violation.
import lightgbm  # noqa: F401
import pandas as pd
from sqlalchemy.engine import Engine

from energy_forecasting.config import (
    ACI_GAMMA,
    CONFORMAL_CAL_DAYS,
    DRIFT_CURRENT_DAYS,
    DRIFT_REFERENCE_DAYS,
    INTERVAL_METHOD,
    LGBM_MODEL_NAME,
    PSI_RETRAIN_THRESHOLD,
    REPLAY_END,
    REPLAY_START,
    REPORTS_DIR,
)
from energy_forecasting.db.ingest import ingest_frame
from energy_forecasting.db.repo import (
    count_forecasts,
    get_model_version,
    latest_drift_report,
    power_series_ids,
    read_forecast_vintage,
    read_observations,
    read_plant_metadata,
    recent_daily_scores,
    record_pipeline_run,
    register_model_version,
    replace_forecasts,
    upsert_daily_score,
    upsert_drift_report,
)
from energy_forecasting.model.conformal import apply_interval_method, published_model_name
from energy_forecasting.model.lgbm import LGBMQuantileForecaster
from energy_forecasting.model.registry import REGISTERED_MODEL_NAME
from energy_forecasting.model.tft_infer import TFTUnavailable, forecast_tft_checkpoint, tft_runtime_available
from energy_forecasting.monitoring.drift import psi
from energy_forecasting.monitoring.evidently_report import write_drift_report
from energy_forecasting.monitoring.retrain import evaluate_retrain_rule, open_retrain_issue
from energy_forecasting.pipeline.features import FEATURE_COLUMNS, build_issue_frame, usable_feature_columns
from energy_forecasting.pipeline.score import score_wide

logger = logging.getLogger(__name__)

QUANTILE_COLUMNS = ((0.1, "pred_q10"), (0.5, "pred_q50"), (0.9, "pred_q90"))


class MissingModelError(RuntimeError):
    """No Production LightGBM version is registered."""


def issue_timestamp(as_of: date) -> datetime:
    return datetime(as_of.year, as_of.month, as_of.day, tzinfo=UTC)


def next_as_of(engine: Engine) -> date:
    """The day after the last successful or degraded run, or the replay start."""
    from energy_forecasting.db.repo import latest_successful_as_of

    last = latest_successful_as_of(engine)
    start = date.fromisoformat(REPLAY_START)
    if last is None:
        return start
    nxt = last + timedelta(days=1)
    end = date.fromisoformat(REPLAY_END)
    if nxt > end:
        raise RuntimeError(f"replay cursor {nxt.isoformat()} is past {REPLAY_END}")
    if nxt < start:
        return start
    return nxt


def _predict_wide(model: LGBMQuantileForecaster, frame: pd.DataFrame) -> pd.DataFrame:
    predicted = model.predict(frame)
    out = frame[["plant_id", "issue_time", "target_time", "horizon"]].copy()
    out["pred_q10"] = predicted[0.1]
    out["pred_q50"] = predicted[0.5]
    out["pred_q90"] = predicted[0.9]
    return out


def _wide_to_rows(
    wide: pd.DataFrame,
    series_ids: dict[str, int],
    model_version_id: int,
    backtest_run_id: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in wide.itertuples(index=False):
        series_id = series_ids.get(str(record.plant_id))
        if series_id is None:
            continue
        issue_time = pd.Timestamp(record.issue_time).to_pydatetime()
        target_time = pd.Timestamp(record.target_time).to_pydatetime()
        for quantile, column in QUANTILE_COLUMNS:
            rows.append(
                {
                    "model_version_id": model_version_id,
                    "series_id": series_id,
                    "issue_time": issue_time,
                    "target_time": target_time,
                    "quantile": quantile,
                    "value": float(getattr(record, column)),
                    "backtest_run_id": backtest_run_id,
                }
            )
    return rows


def _load_lgbm(engine: Engine) -> tuple[dict[str, Any], LGBMQuantileForecaster]:
    row = get_model_version(engine, LGBM_MODEL_NAME, stage="Production")
    if row is None or row.get("artifact") is None:
        raise MissingModelError(
            f"no Production artifact for {LGBM_MODEL_NAME} — run scripts/train_lgbm.py"
        )
    return row, LGBMQuantileForecaster.from_bytes(bytes(row["artifact"]))


def _try_tft(
    engine: Engine,
    hourly: pd.DataFrame,
    metadata: pd.DataFrame,
    issue: datetime,
) -> tuple[pd.DataFrame | None, str]:
    row = get_model_version(engine, REGISTERED_MODEL_NAME, stage="Production")
    uri = None if row is None else row.get("artifact_uri")
    if not uri or not tft_runtime_available() or not Path(str(uri)).exists():
        return None, "skipped"
    try:
        from energy_forecasting.data.features.build import build_plant_feature_frame
        from energy_forecasting.model.tft_features import prepare_tft_frame

        prepared = prepare_tft_frame(build_plant_feature_frame(hourly, metadata))
        eligible = prepared.loc[pd.to_datetime(prepared["timestamp"], utc=True) <= issue, "time_idx"]
        if eligible.empty:
            return None, "skipped"
        wide = forecast_tft_checkpoint(uri, prepared, max_train_time_idx=int(eligible.max()))
        wide = wide.rename(columns={"plant_id": "plant_id"})
        if "plant_id" not in wide.columns and "unique_id" in wide.columns:
            wide["plant_id"] = wide["unique_id"]
        keep = wide[
            (pd.to_datetime(wide["timestamp"], utc=True) > issue)
            & (pd.to_datetime(wide["timestamp"], utc=True) <= issue + timedelta(hours=24))
        ].copy()
        keep["issue_time"] = issue
        keep["target_time"] = pd.to_datetime(keep["timestamp"], utc=True)
        return keep, "ok"
    except TFTUnavailable:
        return None, "skipped"
    except Exception as exc:
        logger.warning("tft forecast skipped: %s", exc)
        return None, "skipped"


def _drift_for_run(
    engine: Engine,
    model: LGBMQuantileForecaster,
    as_of: date,
    trained_until: datetime | None,
    *,
    include_solar: bool,
) -> dict[str, Any]:
    empty: dict[str, Any] = {"feature_psi": {}, "prediction_psi": None, "dataset_drift": False, "report_path": None}
    from sqlalchemy import text

    with engine.connect() as conn:
        bounds = conn.execute(text("SELECT MIN(obs_time), MAX(obs_time) FROM observations")).one()
    if bounds[0] is None or (bounds[1] - bounds[0]) < timedelta(days=DRIFT_REFERENCE_DAYS):
        return empty
    if trained_until is None:
        return empty
    trained_day = trained_until.date() if isinstance(trained_until, datetime) else trained_until
    reference_days = [
        trained_day - timedelta(days=offset) for offset in range(DRIFT_REFERENCE_DAYS, 0, -1)
    ]
    current_days = [as_of - timedelta(days=offset) for offset in range(DRIFT_CURRENT_DAYS, 0, -1)]

    def _collect(days: list[date]) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        metadata = read_plant_metadata(engine)
        if metadata.empty:
            return pd.DataFrame()
        for day in days:
            issue = issue_timestamp(day)
            hourly = read_observations(
                engine,
                start=issue - timedelta(days=8),
                end=issue + timedelta(hours=24),
            )
            if hourly.empty:
                continue
            built = build_issue_frame(hourly, metadata, issue, include_solar=include_solar)
            built = built.dropna(subset=["y"])
            if not built.empty:
                frames.append(built)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    reference = _collect(reference_days)
    current = _collect(current_days)
    if reference.empty or current.empty:
        return empty

    feature_psi = {
        column: psi(reference[column].to_numpy(), current[column].to_numpy())
        for column in model.feature_names
        if column in reference.columns and column in current.columns
    }
    reference_pred = model.predict(reference)[0.5]
    current_pred = model.predict(current)[0.5]
    prediction_psi = psi(reference_pred, current_pred)
    finite = [value for value in feature_psi.values() if value == value]
    dataset_drift = bool(finite) and max(finite) > PSI_RETRAIN_THRESHOLD
    report_path = REPORTS_DIR / f"drift_{as_of.isoformat()}.html"
    summary = {"feature_psi": feature_psi, "prediction_psi": prediction_psi, "dataset_drift": dataset_drift}
    columns = [column for column in model.feature_names if column in reference.columns]
    write_drift_report(reference[columns], current[columns], report_path, summary)
    return {
        "feature_psi": {key: (None if value != value else float(value)) for key, value in feature_psi.items()},
        "prediction_psi": None if prediction_psi != prediction_psi else float(prediction_psi),
        "dataset_drift": dataset_drift,
        "report_path": str(report_path),
    }


def run_daily(
    as_of: date,
    *,
    engine: Engine | None = None,
    hourly: pd.DataFrame | None = None,
    metadata: pd.DataFrame | None = None,
    include_solar: bool = True,
    dry_run_issue: bool = False,
    interval_method: str | None = None,
    aci_gamma: float | None = None,
    conformal_cal_days: int | None = None,
) -> dict[str, Any]:
    """Run one replay day. Re-running the same date replaces that vintage only."""
    if engine is None:
        from energy_forecasting.db.engine import get_engine

        engine = get_engine()

    steps: dict[str, Any] = {}
    record_pipeline_run(engine, as_of=as_of, status="running", steps=steps, finished=False)
    try:
        result = _run_daily_steps(
            as_of,
            engine=engine,
            hourly=hourly,
            metadata=metadata,
            include_solar=include_solar,
            dry_run_issue=dry_run_issue,
            interval_method=interval_method,
            aci_gamma=aci_gamma,
            conformal_cal_days=conformal_cal_days,
            steps=steps,
        )
    except Exception as exc:
        steps["error"] = str(exc)
        record_pipeline_run(engine, as_of=as_of, status="failed", steps=steps, finished=True)
        raise
    record_pipeline_run(engine, as_of=as_of, status=result["status"], steps=steps, finished=True)
    return result


def _run_daily_steps(
    as_of: date,
    *,
    engine: Engine,
    hourly: pd.DataFrame | None,
    metadata: pd.DataFrame | None,
    include_solar: bool,
    dry_run_issue: bool,
    interval_method: str | None,
    aci_gamma: float | None,
    conformal_cal_days: int | None,
    steps: dict[str, Any],
) -> dict[str, Any]:
    issue = issue_timestamp(as_of)
    if hourly is None:
        from energy_forecasting.data.load import load_plants_hourly, load_plants_metadata

        hourly = load_plants_hourly()
        metadata = metadata if metadata is not None else load_plants_metadata()
    if metadata is None:
        raise ValueError("metadata is required when hourly is passed explicitly")

    written = ingest_frame(
        hourly,
        metadata,
        engine,
        start=issue - timedelta(days=8),
        end=issue + timedelta(hours=24),
    )
    steps["fetch_actuals"] = f"upserted {written}"

    history = read_observations(engine, start=issue - timedelta(days=8), end=issue + timedelta(hours=24))
    meta = read_plant_metadata(engine)
    frame = build_issue_frame(history, meta, issue, include_solar=include_solar)
    steps["build_features"] = f"{len(frame)} rows"

    model_row, model = _load_lgbm(engine)
    model_version_id = int(model_row["model_version_id"])
    wide = _predict_wide(model, frame)
    steps["forecast_lgbm"] = f"{len(wide)} rows"
    method = (interval_method or INTERVAL_METHOD).strip().lower()
    gamma = ACI_GAMMA if aci_gamma is None else float(aci_gamma)
    cal_days = CONFORMAL_CAL_DAYS if conformal_cal_days is None else int(conformal_cal_days)
    published = wide
    published_version_id = model_version_id
    if method != "raw":
        raw_history = _raw_history(engine, model_version_id, as_of, cal_days)
        actuals_hist = read_observations(
            engine,
            start=issue - timedelta(days=cal_days + 1),
            end=issue,
        )
        published = apply_interval_method(
            wide,
            raw_history,
            actuals_hist,
            method=method,
            gamma=gamma,
            cal_days=cal_days,
        )
        published_row = _ensure_published_version(engine, model_row, method)
        published_version_id = int(published_row["model_version_id"])
    steps["interval_method"] = method

    tft_wide, tft_status = _try_tft(engine, history, meta, issue)
    steps["forecast_tft"] = tft_status
    if tft_wide is not None and not tft_wide.empty:
        tft_row = get_model_version(engine, REGISTERED_MODEL_NAME, stage="Production")
        if tft_row is not None:
            replace_forecasts(
                engine,
                _wide_to_rows(tft_wide, power_series_ids(engine), int(tft_row["model_version_id"])),
                model_version_id=int(tft_row["model_version_id"]),
                issue_time=issue,
            )

    n_written = replace_forecasts(
        engine,
        _wide_to_rows(wide, power_series_ids(engine), model_version_id),
        model_version_id=model_version_id,
        issue_time=issue,
    )
    if method != "raw":
        replace_forecasts(
            engine,
            _wide_to_rows(published, power_series_ids(engine), published_version_id),
            model_version_id=published_version_id,
            issue_time=issue,
        )
    steps["write_forecasts"] = n_written

    yesterday = issue_timestamp(as_of - timedelta(days=1))
    vintage = read_forecast_vintage(
        engine, model_version_id=published_version_id, issue_time=yesterday
    )
    actuals = read_observations(engine, start=yesterday, end=yesterday + timedelta(hours=24))
    scored = score_wide(vintage, actuals) if not vintage.empty else None
    if scored is None:
        steps["score_yesterday"] = "skipped"
    else:
        overall = scored["overall"]
        assert isinstance(overall, dict)
        upsert_daily_score(
            engine,
            {
                "score_date": as_of - timedelta(days=1),
                "model_version_id": published_version_id,
                "pinball_q10": overall.get("pinball_q10"),
                "pinball_q50": overall.get("pinball_q50"),
                "pinball_q90": overall.get("pinball_q90"),
                "pi_coverage": overall.get("pi_coverage"),
                "n_points": int(scored["n"]),
            },
        )
        steps["score_yesterday"] = f"n={scored['n']}"

    trained_until = model_row.get("trained_until")
    if isinstance(trained_until, str):
        trained_until = datetime.fromisoformat(trained_until)
    drift = _drift_for_run(
        engine, model, as_of, trained_until, include_solar=include_solar
    )
    stored_psi = {key: value for key, value in drift["feature_psi"].items() if value is not None}
    upsert_drift_report(
        engine,
        {
            "report_date": as_of,
            "feature_psi": stored_psi,
            "prediction_psi": drift["prediction_psi"],
            "dataset_drift": drift["dataset_drift"],
            "report_path": drift["report_path"],
        },
    )
    steps["drift_report"] = "dataset_drift" if drift["dataset_drift"] else "ok"

    scores = recent_daily_scores(engine, days=30)
    coverages = scores.sort_values("score_date")["pi_coverage"].tolist() if not scores.empty else []
    triggered, reasons = evaluate_retrain_rule(coverages, stored_psi, drift["prediction_psi"])
    issue_url = None
    if triggered:
        issue_url = open_retrain_issue(reasons, dry_run=dry_run_issue)
    steps["retrain"] = {"triggered": triggered, "reasons": reasons, "issue": issue_url}

    status = "success" if tft_status == "ok" else "degraded"
    return {
        "as_of": as_of.isoformat(),
        "status": status,
        "steps": steps,
        "n_forecasts": count_forecasts(engine, model_version_id=model_version_id, issue_time=issue),
        "retrain": steps["retrain"],
        "model_version_id": model_version_id,
    }


def _raw_history(
    engine: Engine,
    model_version_id: int,
    as_of: date,
    cal_days: int,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for offset in range(1, cal_days + 1):
        vintage = read_forecast_vintage(
            engine,
            model_version_id=model_version_id,
            issue_time=issue_timestamp(as_of - timedelta(days=offset)),
        )
        if not vintage.empty:
            parts.append(vintage)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _ensure_published_version(
    engine: Engine,
    base_row: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    name = published_model_name(str(base_row["name"]), method)
    existing = get_model_version(engine, name, stage="Production")
    if existing is not None:
        return existing
    return register_model_version(
        engine,
        name=name,
        family="lightgbm",
        stage="Production",
        trained_from=base_row.get("trained_from"),
        trained_until=base_row.get("trained_until"),
        params={"interval_method": method, "base_model": base_row["name"]},
        metrics={},
        artifact=None,
    )


def train_lightgbm_frame(
    frame: pd.DataFrame,
    *,
    n_estimators: int = 200,
    min_data_in_leaf: int = 20,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> tuple[LGBMQuantileForecaster, list[str]]:
    """Fit on rows that have a target. Drops feature columns that are entirely missing."""
    columns = usable_feature_columns(frame, feature_columns)
    model = LGBMQuantileForecaster(n_estimators=n_estimators, min_data_in_leaf=min_data_in_leaf)
    model.fit(frame, columns)
    return model, columns


def register_trained_model(
    engine: Engine,
    model: LGBMQuantileForecaster,
    *,
    trained_from: datetime,
    trained_until: datetime,
    metrics: dict[str, Any],
    stage: str = "Production",
    mlflow_run_id: str | None = None,
) -> dict[str, Any]:
    return register_model_version(
        engine,
        name=LGBM_MODEL_NAME,
        family="lightgbm",
        stage=stage,
        trained_from=trained_from,
        trained_until=trained_until,
        params={
            "quantiles": model.quantiles,
            "n_estimators": model.n_estimators,
            "features": model.feature_names,
            "learning_rate": model.learning_rate,
        },
        metrics=metrics,
        artifact=model.to_bytes(),
        mlflow_run_id=mlflow_run_id,
    )


def load_monitoring_payload(engine: Engine, *, days: int) -> dict[str, Any]:
    """Rows the API and the retrain rule both read."""
    scores = recent_daily_scores(engine, days=days)
    drift = latest_drift_report(engine) or {}
    feature_psi = drift.get("feature_psi") or {}
    if not isinstance(feature_psi, dict):
        feature_psi = {}
    coverages = scores.sort_values("score_date")["pi_coverage"].tolist() if not scores.empty else []
    triggered, reasons = evaluate_retrain_rule(
        coverages,
        {key: float(value) for key, value in feature_psi.items() if value is not None},
        drift.get("prediction_psi"),
    )
    return {
        "scores": scores,
        "feature_psi": feature_psi,
        "prediction_psi": drift.get("prediction_psi"),
        "dataset_drift": bool(drift.get("dataset_drift") or False),
        "retrain_triggered": triggered,
        "retrain_reasons": reasons,
        "report_path": drift.get("report_path"),
    }
