"""Issue-time feature rows for the LightGBM quantile model.

Power lags are taken at or before ``issue_time``. Weather at the target hour is a
perfect forecast of the archive (replay has no NWP vintage); that caveat is
documented in sql/README.md. Solar position is deterministic from the clock.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from energy_forecasting.config import DEFAULT_TZ
from energy_forecasting.data.features.calendar import make_calendar_features
from energy_forecasting.data.features.solar import add_solar_features

CALENDAR_COLUMNS = (
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "sin_day_of_year",
    "cos_day_of_year",
)
WEATHER_COLUMNS = ("ghi_wm2", "temp_c", "cloud_cover_pct")
LAG_COLUMNS = ("lag_24h", "lag_168h")
SOLAR_COLUMNS = ("sun_apparent_zenith", "cs_ghi")
FEATURE_COLUMNS = (
    "horizon",
    "capacity_mw",
    *CALENDAR_COLUMNS,
    *WEATHER_COLUMNS,
    *LAG_COLUMNS,
    *SOLAR_COLUMNS,
)

FEATURE_SET_CALENDAR: tuple[str, ...] = (
    "horizon",
    "capacity_mw",
    *CALENDAR_COLUMNS,
    *LAG_COLUMNS,
)
FEATURE_SET_SOLAR: tuple[str, ...] = FEATURE_SET_CALENDAR + SOLAR_COLUMNS
FEATURE_SET_WEATHER: tuple[str, ...] = FEATURE_COLUMNS

FEATURE_SET_CHOICES: dict[str, tuple[str, ...]] = {
    "calendar": FEATURE_SET_CALENDAR,
    "solar": FEATURE_SET_SOLAR,
    "weather": FEATURE_SET_WEATHER,
}


def feature_columns_for_set(name: str) -> tuple[str, ...]:
    """Named ablation feature sets: calendar, solar (geometry + clear-sky), weather (full)."""
    key = name.strip().lower()
    if key not in FEATURE_SET_CHOICES:
        choices = ", ".join(sorted(FEATURE_SET_CHOICES))
        raise ValueError(f"unknown feature set {name!r}; choose one of: {choices}")
    return FEATURE_SET_CHOICES[key]


def _as_utc(value: datetime | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def build_issue_frame(
    hourly: pd.DataFrame,
    metadata: pd.DataFrame,
    issue_time: datetime | pd.Timestamp,
    *,
    horizon: int = 24,
    include_solar: bool = True,
) -> pd.DataFrame:
    """One row per plant and horizon for forecasts issued at ``issue_time``."""
    issue = _as_utc(issue_time)
    work = hourly.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    meta_frame = metadata.copy()
    meta_frame["plant_id"] = meta_frame["plant_id"].astype(str)
    meta = meta_frame.drop_duplicates("plant_id").set_index("plant_id")
    work["plant_id"] = work["plant_id"].astype(str)
    plants = work["plant_id"].unique()
    targets = pd.date_range(issue + pd.Timedelta(hours=1), periods=horizon, freq="h", tz="UTC")
    base = pd.MultiIndex.from_product(
        [plants, targets], names=["plant_id", "target_time"]
    ).to_frame(index=False)
    base["issue_time"] = issue
    base["horizon"] = ((base["target_time"] - issue) / pd.Timedelta(hours=1)).astype(int)

    hist = work.rename(columns={"power_mw": "power_mw"})
    actual = hist[["plant_id", "timestamp", "power_mw"]].rename(
        columns={"timestamp": "target_time", "power_mw": "y"}
    )
    base = base.merge(actual, on=["plant_id", "target_time"], how="left")

    weather_cols = ["plant_id", "timestamp", *[c for c in WEATHER_COLUMNS if c in hist.columns]]
    if "capacity_mw" in hist.columns:
        weather_cols.append("capacity_mw")
    weather = hist[weather_cols].rename(columns={"timestamp": "target_time"})
    base = base.merge(weather, on=["plant_id", "target_time"], how="left")

    for hours, column in ((24, "lag_24h"), (168, "lag_168h")):
        key = f"_{column}_time"
        base[key] = base["target_time"] - pd.Timedelta(hours=hours)
        lagged = hist[["plant_id", "timestamp", "power_mw"]].rename(
            columns={"timestamp": key, "power_mw": column}
        )
        base = base.merge(lagged, on=["plant_id", key], how="left")
        base.loc[base[key] > issue, column] = np.nan
        base = base.drop(columns=[key])

    base["capacity_mw"] = base.get("capacity_mw", pd.Series(np.nan, index=base.index))
    base["capacity_mw"] = base["capacity_mw"].fillna(base["plant_id"].map(meta["capacity_mw"]))
    base["lat"] = base["plant_id"].map(meta["lat"])
    base["lon"] = base["plant_id"].map(meta["lon"])
    for column in WEATHER_COLUMNS:
        if column not in base.columns:
            base[column] = np.nan

    local = pd.DatetimeIndex(base["target_time"]).tz_convert(DEFAULT_TZ)
    calendar = make_calendar_features(local, country="DE").reset_index(drop=True)
    base = pd.concat([base.reset_index(drop=True), calendar[list(CALENDAR_COLUMNS)]], axis=1)

    if include_solar:
        parts: list[pd.DataFrame] = []
        for plant_id, group in base.groupby("plant_id", sort=False):
            index = pd.DatetimeIndex(group["target_time"])
            block = add_solar_features(
                pd.DataFrame(index=index),
                latitude=float(meta.loc[plant_id, "lat"]),
                longitude=float(meta.loc[plant_id, "lon"]),
                tz=DEFAULT_TZ,
            )
            group = group.copy()
            group["sun_apparent_zenith"] = block["sun_apparent_zenith"].to_numpy()
            group["cs_ghi"] = block["cs_ghi"].to_numpy()
            parts.append(group)
        base = pd.concat(parts, ignore_index=True)
    else:
        base["sun_apparent_zenith"] = np.nan
        base["cs_ghi"] = np.nan

    return base.sort_values(["plant_id", "horizon"]).reset_index(drop=True)


def usable_feature_columns(frame: pd.DataFrame, columns: tuple[str, ...] = FEATURE_COLUMNS) -> list[str]:
    """Feature columns that have at least one finite value."""
    usable: list[str] = []
    for column in columns:
        if column not in frame.columns:
            continue
        if frame[column].notna().any():
            usable.append(column)
    return usable
