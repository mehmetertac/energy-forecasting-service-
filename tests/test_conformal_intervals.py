"""Unit tests for the interval post-processor (no Postgres)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_forecasting.model.conformal import apply_interval_method, published_model_name


def _day_frame(day: str, *, q10: float, q90: float, plant: str = "DE_PV_001") -> pd.DataFrame:
    times = pd.date_range(f"{day} 00:00", periods=24, freq="h", tz="UTC")
    q90s = np.where((times.hour < 6) | (times.hour > 18), 0.0, q90)
    q10s = np.where(q90s == 0.0, 0.0, q10)
    return pd.DataFrame(
        {
            "plant_id": plant,
            "issue_time": pd.Timestamp(day, tz="UTC"),
            "target_time": times,
            "horizon": np.arange(1, 25),
            "pred_q10": q10s,
            "pred_q50": np.where(q90s == 0.0, 0.0, 0.5 * (q10 + q90)),
            "pred_q90": q90s,
        }
    )


def _actuals(history: pd.DataFrame, *, scale: float = 1.4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "plant_id": history["plant_id"],
            "timestamp": history["target_time"],
            "power_mw": history["pred_q50"] * scale,
        }
    )


def test_raw_is_identity() -> None:
    wide = _day_frame("2020-01-10", q10=1.0, q90=5.0)
    out = apply_interval_method(wide, pd.DataFrame(), pd.DataFrame(), method="raw")
    pd.testing.assert_frame_equal(out.reset_index(drop=True), wide.reset_index(drop=True))


def test_cqr_widens_undercovering_bands() -> None:
    history = pd.concat(
        [_day_frame(f"2020-01-{d:02d}", q10=1.0, q90=4.0) for d in range(1, 8)],
        ignore_index=True,
    )
    actuals = _actuals(history, scale=1.8)
    today = _day_frame("2020-01-10", q10=1.0, q90=4.0)
    out = apply_interval_method(today, history, actuals, method="cqr", cal_days=21)
    day_mask = out["pred_q90"] > 0
    assert (out.loc[day_mask, "pred_q90"] >= today.loc[day_mask, "pred_q90"]).all()
    assert (out.loc[day_mask, "pred_q10"] <= today.loc[day_mask, "pred_q10"]).all()
    assert out.loc[day_mask, "pred_q90"].mean() > today.loc[day_mask, "pred_q90"].mean()


def test_night_rows_untouched() -> None:
    history = pd.concat(
        [_day_frame(f"2020-01-{d:02d}", q10=1.0, q90=4.0) for d in range(1, 6)],
        ignore_index=True,
    )
    actuals = _actuals(history, scale=2.0)
    today = _day_frame("2020-01-10", q10=1.0, q90=4.0)
    out = apply_interval_method(today, history, actuals, method="aci")
    night = today["pred_q90"] == 0.0
    pd.testing.assert_series_equal(
        out.loc[night, "pred_q10"].reset_index(drop=True),
        today.loc[night, "pred_q10"].reset_index(drop=True),
    )
    pd.testing.assert_series_equal(
        out.loc[night, "pred_q90"].reset_index(drop=True),
        today.loc[night, "pred_q90"].reset_index(drop=True),
    )


def test_aci_replay_is_deterministic() -> None:
    history = pd.concat(
        [_day_frame(f"2020-01-{d:02d}", q10=1.0, q90=4.0) for d in range(1, 10)],
        ignore_index=True,
    )
    actuals = _actuals(history, scale=1.6)
    today = _day_frame("2020-01-12", q10=1.0, q90=4.0)
    first = apply_interval_method(today, history, actuals, method="aci", gamma=0.01)
    second = apply_interval_method(today, history, actuals, method="aci", gamma=0.01)
    pd.testing.assert_frame_equal(first, second)


def test_unknown_method_raises() -> None:
    wide = _day_frame("2020-01-10", q10=1.0, q90=5.0)
    with pytest.raises(ValueError, match="interval method"):
        apply_interval_method(wide, pd.DataFrame(), pd.DataFrame(), method="enbpi")


def test_published_model_name() -> None:
    assert published_model_name("lgbm-solar-quantile", "raw") == "lgbm-solar-quantile"
    assert published_model_name("lgbm-solar-quantile", "aci") == "lgbm-solar-quantile+aci"
