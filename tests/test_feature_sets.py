"""Feature-set naming for weather ablation."""

from __future__ import annotations

import pandas as pd
import pytest

from energy_forecasting.pipeline.features import (
    FEATURE_SET_CALENDAR,
    FEATURE_SET_SOLAR,
    FEATURE_SET_WEATHER,
    WEATHER_COLUMNS,
    build_issue_frame,
    feature_columns_for_set,
    usable_feature_columns,
)


def test_feature_columns_for_set_names():
    assert feature_columns_for_set("calendar") == FEATURE_SET_CALENDAR
    assert feature_columns_for_set("Solar") == FEATURE_SET_SOLAR
    assert feature_columns_for_set("weather") == FEATURE_SET_WEATHER
    with pytest.raises(ValueError, match="unknown feature set"):
        feature_columns_for_set("nwp")


def test_usable_columns_drop_all_nan_weather(synthetic_hourly, synthetic_metadata):
    issue = pd.Timestamp("2019-06-03 00:00", tz="UTC")
    work = synthetic_hourly.copy()
    for column in WEATHER_COLUMNS:
        work[column] = float("nan")
    frame = build_issue_frame(work, synthetic_metadata, issue, include_solar=False)
    usable = usable_feature_columns(frame, FEATURE_SET_WEATHER)
    for column in WEATHER_COLUMNS:
        assert column not in usable