"""Issue-time features do not read power from after the issue."""

from __future__ import annotations

import pandas as pd

from energy_forecasting.pipeline.features import LAG_COLUMNS, build_issue_frame


def test_lags_ignore_power_after_issue(synthetic_hourly, synthetic_metadata):
    issue = pd.Timestamp("2019-06-03 00:00", tz="UTC")
    original = build_issue_frame(
        synthetic_hourly, synthetic_metadata, issue, include_solar=False
    )
    leaked = synthetic_hourly.copy()
    leaked.loc[pd.to_datetime(leaked["timestamp"], utc=True) > issue, "power_mw"] *= 10
    mutated = build_issue_frame(leaked, synthetic_metadata, issue, include_solar=False)

    pd.testing.assert_frame_equal(original[list(LAG_COLUMNS)], mutated[list(LAG_COLUMNS)])
    assert not original["y"].equals(mutated["y"])

    expected = synthetic_hourly.copy()
    expected["timestamp"] = pd.to_datetime(expected["timestamp"], utc=True)
    lookup = expected.set_index(["plant_id", "timestamp"])["power_mw"]
    for row in original.itertuples(index=False):
        lag_time = row.target_time - pd.Timedelta(hours=24)
        assert lag_time <= issue
        assert row.lag_24h == lookup.loc[(row.plant_id, lag_time)]
