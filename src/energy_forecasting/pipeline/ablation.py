"""Weather feature-set ablation for LightGBM quantile models."""

from __future__ import annotations

import pandas as pd

from energy_forecasting.pipeline.features import FEATURE_SET_CHOICES, feature_columns_for_set
from energy_forecasting.pipeline.score import score_wide
from energy_forecasting.pipeline.steps import _predict_wide, train_lightgbm_frame


def run_ablation(
    frame: pd.DataFrame,
    *,
    holdout_days: int,
    n_estimators: int,
    min_data_in_leaf: int,
) -> pd.DataFrame:
    work = frame.copy()
    work["issue_day"] = pd.to_datetime(work["issue_time"], utc=True).dt.date
    days = sorted(work["issue_day"].unique())
    if len(days) <= holdout_days + 1:
        raise RuntimeError("not enough issue days for holdout")

    cut = days[-holdout_days]
    train = work[work["issue_day"] < cut]
    holdout = work[work["issue_day"] >= cut]

    rows: list[dict[str, object]] = []
    for name in FEATURE_SET_CHOICES:
        columns = feature_columns_for_set(name)
        model, used = train_lightgbm_frame(
            train,
            n_estimators=n_estimators,
            min_data_in_leaf=min_data_in_leaf,
            feature_columns=columns,
        )
        predicted = _predict_wide(model, holdout)
        scored = score_wide(
            predicted,
            holdout.rename(columns={"target_time": "timestamp", "y": "power_mw"})[
                ["plant_id", "timestamp", "power_mw"]
            ],
        )
        if scored is None:
            continue
        overall = scored["overall"]
        assert isinstance(overall, dict)
        rows.append(
            {
                "feature_set": name,
                "horizon": None,
                "n_features": len(used),
                "n_scored": scored["n"],
                **overall,
            }
        )
        for horizon, metrics in scored["by_horizon"].items():
            rows.append(
                {
                    "feature_set": name,
                    "horizon": int(horizon),
                    "n_features": len(used),
                    "n_scored": scored["n"],
                    **metrics,
                }
            )
    return pd.DataFrame(rows)