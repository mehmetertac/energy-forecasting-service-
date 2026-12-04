"""LightGBM quantile model: ordered quantiles and a pinball win over the mean."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from energy_forecasting.model.lgbm import LGBMQuantileForecaster
from energy_forecasting.model.metrics import pinball_loss
from energy_forecasting.pipeline.features import build_issue_frame, usable_feature_columns


def _diurnal(n_days: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    times = pd.date_range("2019-07-01", periods=n_days * 24, freq="h", tz="UTC")
    hour = times.hour.to_numpy()
    ghi = np.clip(900 * np.sin(np.pi * (hour - 5) / 14), 0, None)
    power = 30.0 * np.clip(np.sin(np.pi * (hour - 5) / 14), 0, None)
    hourly = pd.DataFrame(
        {
            "timestamp": times,
            "plant_id": "DE_PV_001",
            "power_mw": power,
            "capacity_mw": 30.0,
            "ghi_wm2": ghi,
            "temp_c": 20.0,
            "cloud_cover_pct": 10.0,
        }
    )
    metadata = pd.DataFrame(
        {
            "plant_id": ["DE_PV_001"],
            "capacity_mw": [30.0],
            "lat": [51.0],
            "lon": [10.0],
        }
    )
    return hourly, metadata


def test_quantiles_do_not_cross_and_roundtrip():
    hourly, metadata = _diurnal()
    frames = []
    for day in pd.date_range("2019-07-03", "2019-07-18", freq="D"):
        frames.append(build_issue_frame(hourly, metadata, day, include_solar=False))
    frame = pd.concat(frames, ignore_index=True)
    columns = usable_feature_columns(frame)
    model = LGBMQuantileForecaster(n_estimators=20, min_data_in_leaf=5)
    model.fit(frame, columns)
    predicted = model.predict(frame.dropna(subset=columns).head(48))
    assert np.all(predicted[0.1] <= predicted[0.5] + 1e-9)
    assert np.all(predicted[0.5] <= predicted[0.9] + 1e-9)

    restored = LGBMQuantileForecaster.from_bytes(model.to_bytes())
    again = restored.predict(frame.dropna(subset=columns).head(48))
    np.testing.assert_allclose(again[0.5], predicted[0.5])


def test_q50_pinball_beats_climatology():
    hourly, metadata = _diurnal()
    frames = []
    for day in pd.date_range("2019-07-03", "2019-07-18", freq="D"):
        frames.append(build_issue_frame(hourly, metadata, day, include_solar=False))
    frame = pd.concat(frames, ignore_index=True).dropna(subset=["y", "lag_24h"])
    frame["issue_day"] = pd.to_datetime(frame["issue_time"], utc=True).dt.date
    days = sorted(frame["issue_day"].unique())
    cut = days[-3]
    train = frame[frame["issue_day"] < cut]
    test = frame[frame["issue_day"] >= cut]
    columns = [column for column in usable_feature_columns(train) if column != "lag_168h"]
    model = LGBMQuantileForecaster(n_estimators=30, min_data_in_leaf=5)
    model.fit(train, columns)
    pred = model.predict(test)[0.5]
    model_loss = pinball_loss(test["y"], pred, 0.5)
    climatology = pinball_loss(test["y"], np.full(len(test), train["y"].mean()), 0.5)
    assert model_loss < climatology
