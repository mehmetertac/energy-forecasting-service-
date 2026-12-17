"""Upsert OPSD plant parquet into Postgres."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime

from energy_forecasting.data.load import load_plants_hourly, load_plants_metadata
from energy_forecasting.db.engine import get_engine
from energy_forecasting.db.ingest import ingest_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def _parse_day(value: str | None, *, end: bool) -> datetime | None:
    if value is None:
        return None
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    if end and stamp.hour == 0 and stamp.minute == 0:
        stamp = stamp.replace(hour=23, minute=59)
    return stamp


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=None, help="Inclusive UTC date or timestamp")
    parser.add_argument("--end", default=None, help="Inclusive UTC date or timestamp")
    parser.add_argument("--database-url", default=None, help="Overrides DATABASE_URL")
    args = parser.parse_args()

    try:
        engine = get_engine(args.database_url)
        written = ingest_frame(
            load_plants_hourly(),
            load_plants_metadata(),
            engine,
            start=_parse_day(args.start, end=False),
            end=_parse_day(args.end, end=True),
        )
    except Exception as exc:
        logger.error("ingest failed: %s", exc)
        return 1
    logger.info("upserted %d observation rows", written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
