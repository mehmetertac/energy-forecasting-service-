"""Score a wide quantile frame against actuals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecasting.config import DEFAULT_QUANTILES
from energy_forecasting.model.metrics import evaluate_quantile_forecast


def _compact(metrics: dict[str, float]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, value in metrics.items():
        number = float(value)
        out[key] = number if np.isfinite(number) else None
    return out


def _evaluate(frame: pd.DataFrame) -> dict[str, float | None]:
    predictions = {
        0.1: frame["pred_q10"].to_numpy(dtype=float),
        0.5: frame["pred_q50"].to_numpy(dtype=float),
        0.9: frame["pred_q90"].to_numpy(dtype=float),
    }
    return _compact(
        evaluate_quantile_forecast(frame["power_mw"].to_numpy(dtype=float), predictions, quantiles=DEFAULT_QUANTILES)
    )


def score_wide(predictions: pd.DataFrame, actuals: pd.DataFrame) -> dict[str, object] | None:
    """Pinball, coverage, and the same metrics by horizon and month. None when nothing overlaps."""
    if predictions.empty or actuals.empty:
        return None
    merged = predictions.merge(
        actuals[["plant_id", "timestamp", "power_mw"]],
        left_on=["plant_id", "target_time"],
        right_on=["plant_id", "timestamp"],
        how="inner",
    )
    merged = merged.dropna(subset=["power_mw", "pred_q10", "pred_q50", "pred_q90"])
    if merged.empty:
        return None

    merged = merged.copy()
    merged["target_time"] = pd.to_datetime(merged["target_time"], utc=True)
    by_horizon = {
        str(int(horizon)): _evaluate(group) for horizon, group in merged.groupby("horizon")
    }
    months = merged["target_time"].dt.strftime("%Y-%m")
    by_month = {month: _evaluate(group) for month, group in merged.groupby(months)}
    return {
        "overall": _evaluate(merged),
        "by_horizon": by_horizon,
        "by_month": by_month,
        "n": int(len(merged)),
    }
