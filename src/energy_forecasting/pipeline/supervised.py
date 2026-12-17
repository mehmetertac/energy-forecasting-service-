"""Build supervised issue-time frames from Postgres observations."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pandas as pd
from sqlalchemy.engine import Engine

from energy_forecasting.config import DATA_START
from energy_forecasting.db.repo import read_observations, read_plant_metadata
from energy_forecasting.pipeline.features import build_issue_frame
from energy_forecasting.pipeline.steps import issue_timestamp


def build_supervised(
    engine: Engine,
    *,
    train_until: date,
    include_solar: bool,
) -> pd.DataFrame:
    """Issue-time rows from eight days after the archive start through ``train_until``."""
    start = datetime.fromisoformat(DATA_START).replace(tzinfo=UTC)
    end = issue_timestamp(train_until) + timedelta(hours=24)
    hourly = read_observations(engine, start=start, end=end)
    metadata = read_plant_metadata(engine)
    if hourly.empty or metadata.empty:
        raise RuntimeError("no observations in the database — run scripts/ingest.py first")

    first = date.fromisoformat(DATA_START) + timedelta(days=8)
    frames: list[pd.DataFrame] = []
    for day in pd.date_range(first, train_until, freq="D"):
        issue = issue_timestamp(day.date())
        window = hourly[
            (hourly["timestamp"] >= issue - timedelta(days=8))
            & (hourly["timestamp"] <= issue + timedelta(hours=24))
        ]
        if window.empty:
            continue
        frames.append(build_issue_frame(window, metadata, issue, include_solar=include_solar))
    if not frames:
        raise RuntimeError("feature build produced no rows")
    return pd.concat(frames, ignore_index=True)