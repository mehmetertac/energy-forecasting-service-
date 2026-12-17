"""Weather feature-set ablation on synthetic issue-time rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from energy_forecasting.pipeline.ablation import run_ablation
from energy_forecasting.pipeline.features import build_issue_frame


def _supervised_frame() -> pd.DataFrame:
    times = pd.date_range("2019-06-01", periods=24 * 12, freq="h", tz="UTC")
    hourly_rows: list[pd.DataFrame] = []
    for plant_id in ("DE_PV_001", "DE_PV_002"):
        hour = times.hour.to_numpy()
        ghi = np.clip(800 * np.sin(np.pi * (hour - 6) / 12), 0, None)
        power = ghi / 800.0 * 20.0
        hourly_rows.append(
            pd.DataFrame(
                {
                    "timestamp": times,
                    "plant_id": plant_id,
                    "power_mw": power,
                    "capacity_mw": 25.0,
                    "ghi_wm2": ghi,
                    "temp_c": 18.0,
                    "cloud_cover_pct": 20.0,
                }
            )
        )
    hourly = pd.concat(hourly_rows, ignore_index=True)
    metadata = pd.DataFrame(
        {
            "plant_id": ["DE_PV_001", "DE_PV_002"],
            "capacity_mw": [25.0, 25.0],
            "lat": [51.0, 52.0],
            "lon": [10.0, 11.0],
        }
    )
    frames = []
    for day in ("2019-06-05", "2019-06-06", "2019-06-07", "2019-06-08", "2019-06-09"):
        issue = pd.Timestamp(f"{day} 00:00", tz="UTC")
        frames.append(build_issue_frame(hourly, metadata, issue, include_solar=True))
    return pd.concat(frames, ignore_index=True)


def test_run_ablation_returns_three_sets():
    frame = _supervised_frame()
    result = run_ablation(frame, holdout_days=1, n_estimators=5, min_data_in_leaf=1)
    assert not result.empty
    sets = result.loc[result["horizon"].isna(), "feature_set"].tolist()
    assert sets == ["calendar", "solar", "weather"]
    assert "crps" in result.columns