"""Replay a registered model version over a window. Same features as the daily flow."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from energy_forecasting.db.repo import (
    get_model_version,
    insert_backtest_run,
    power_series_ids,
    read_observations,
    read_plant_metadata,
    replace_forecasts,
)
from energy_forecasting.model.conformal import apply_interval_method
from energy_forecasting.model.lgbm import LGBMQuantileForecaster
from energy_forecasting.model.tft_infer import TFTUnavailable, tft_runtime_available
from energy_forecasting.pipeline.features import build_issue_frame
from energy_forecasting.pipeline.score import score_wide
from energy_forecasting.pipeline.steps import _predict_wide, _wide_to_rows, issue_timestamp


class InSampleWindowError(ValueError):
    """The requested window overlaps the version's training period."""


def _trained_day(value: datetime | date | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def run_backtest(
    engine: Engine,
    *,
    model_name: str,
    version: str | None = None,
    start: date,
    end: date,
    plant_ids: list[str] | None = None,
    write_forecasts: bool = False,
    allow_in_sample: bool = False,
    include_solar: bool = True,
    interval_method: str = "raw",
    aci_gamma: float = 0.05,
    conformal_cal_days: int = 21,
) -> dict[str, Any]:
    """Score ``model_name`` version over inclusive issue dates ``start``..``end``.

    Refuses a window that starts on or before ``trained_until`` unless
    ``allow_in_sample`` is set. Forecast rows are stored only when
    ``write_forecasts`` is set, tagged with the new ``backtest_run_id``.
    """
    row = get_model_version(engine, model_name, version, stage=None if version else "Production")
    if row is None:
        raise LookupError(f"model not found: {model_name} version={version}")

    trained = _trained_day(row.get("trained_until"))
    if trained is not None and start <= trained and not allow_in_sample:
        raise InSampleWindowError(
            f"window start {start.isoformat()} is inside training (trained_until {trained.isoformat()}); "
            "pass allow_in_sample to replay it anyway"
        )

    model = _load(row)
    metadata = read_plant_metadata(engine)
    if plant_ids:
        metadata = metadata[metadata["plant_id"].isin(plant_ids)]
    frames: list[pd.DataFrame] = []
    raw_history: list[pd.DataFrame] = []
    issue_frames: list[tuple[datetime, pd.DataFrame]] = []
    for day in pd.date_range(start, end, freq="D"):
        issue = issue_timestamp(day.date())
        hourly = read_observations(
            engine,
            start=issue - timedelta(days=8),
            end=issue + timedelta(hours=24),
            plant_ids=plant_ids,
        )
        if hourly.empty:
            continue
        built = build_issue_frame(hourly, metadata, issue, include_solar=include_solar)
        raw = _predict_wide(model, built)
        history = pd.concat(raw_history, ignore_index=True) if raw_history else pd.DataFrame()
        actuals_hist = read_observations(
            engine,
            start=issue - timedelta(days=conformal_cal_days + 1),
            end=issue,
            plant_ids=plant_ids,
        )
        predicted = apply_interval_method(
            raw,
            history,
            actuals_hist,
            method=interval_method,
            gamma=aci_gamma,
            cal_days=conformal_cal_days,
        )
        raw_history.append(raw)
        frames.append(predicted)
        issue_frames.append((issue, predicted))

    if not frames:
        raise RuntimeError(f"no observations for {start.isoformat()}..{end.isoformat()}")

    combined = pd.concat(frames, ignore_index=True)
    actuals = read_observations(
        engine,
        start=issue_timestamp(start),
        end=issue_timestamp(end) + timedelta(hours=24),
        plant_ids=plant_ids,
    )
    metrics = score_wide(combined, actuals) or {"overall": {}, "by_horizon": {}, "by_month": {}, "n": 0}
    metrics["interval_method"] = interval_method
    metrics["aci_gamma"] = aci_gamma
    run_id = insert_backtest_run(
        engine,
        model_version_id=int(row["model_version_id"]),
        window_start=issue_timestamp(start),
        window_end=datetime(end.year, end.month, end.day, 23, 59, tzinfo=UTC),
        status="success",
        metrics=metrics,
    )
    if write_forecasts:
        series_ids = power_series_ids(engine)
        for issue, predicted in issue_frames:
            replace_forecasts(
                engine,
                _wide_to_rows(
                    predicted,
                    series_ids,
                    int(row["model_version_id"]),
                    backtest_run_id=run_id,
                ),
                model_version_id=int(row["model_version_id"]),
                issue_time=issue,
                backtest_run_id=run_id,
            )
    return {"backtest_run_id": run_id, "model_version_id": int(row["model_version_id"]), "metrics": metrics}


def _load(row: dict[str, Any]) -> LGBMQuantileForecaster:
    family = row["family"]
    if family == "lightgbm":
        if row.get("artifact") is None:
            raise LookupError("lightgbm version has no artifact bytes")
        return LGBMQuantileForecaster.from_bytes(bytes(row["artifact"]))
    if family == "tft":
        if not tft_runtime_available():
            raise TFTUnavailable("torch is not installed; cannot replay a TFT version")
        raise TFTUnavailable("TFT replay needs a checkpoint and a prepared frame; use family=lightgbm here")
    raise ValueError(f"unknown model family: {family}")
