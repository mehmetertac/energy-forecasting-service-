"""Load plant parquet (or an in-memory frame) into series and observations."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy.engine import Engine

from energy_forecasting.db.migrate import apply_migrations
from energy_forecasting.db.repo import VARIABLES, upsert_observations, upsert_series


def ingest_frame(
    hourly: pd.DataFrame,
    metadata: pd.DataFrame,
    engine: Engine,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    migrate: bool = True,
) -> int:
    """Upsert plant series and observations. Returns the number of observation rows written."""
    if migrate:
        apply_migrations(engine)

    work = hourly.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["plant_id"] = work["plant_id"].astype(str)
    if start is not None:
        work = work[work["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        work = work[work["timestamp"] <= pd.Timestamp(end)]

    meta = metadata.copy()
    meta["plant_id"] = meta["plant_id"].astype(str)
    meta = meta.drop_duplicates("plant_id").set_index("plant_id")
    plants = sorted(set(work["plant_id"]) & set(meta.index))
    series_rows = []
    for plant_id in plants:
        plant = meta.loc[plant_id]
        for variable, unit in VARIABLES.items():
            series_rows.append(
                {
                    "plant_id": plant_id,
                    "variable": variable,
                    "unit": unit,
                    "capacity_mw": float(plant["capacity_mw"]),
                    "lat": float(plant["lat"]),
                    "lon": float(plant["lon"]),
                }
            )

    obs_rows: list[dict[str, object]] = []
    with engine.begin() as conn:
        ids = upsert_series(conn, series_rows)
        for variable in VARIABLES:
            if variable not in work.columns:
                continue
            subset = work[work["plant_id"].isin(plants)][["timestamp", "plant_id", variable]]
            subset = subset.dropna(subset=[variable])
            for timestamp, plant_id, value in subset.itertuples(index=False, name=None):
                obs_rows.append(
                    {
                        "series_id": ids[(str(plant_id), variable)],
                        "obs_time": pd.Timestamp(timestamp).to_pydatetime(),
                        "value": float(value),
                    }
                )
        return upsert_observations(conn, obs_rows)
