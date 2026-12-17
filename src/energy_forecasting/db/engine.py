"""Postgres engine for the production loop."""

from __future__ import annotations

import os

from energy_forecasting.config import DATABASE_URL


def resolve_database_url(url: str | None = None) -> str:
    """Return the SQLAlchemy URL, or raise if none is configured."""
    chosen = url or os.environ.get("DATABASE_URL") or DATABASE_URL
    if not chosen:
        raise RuntimeError("DATABASE_URL is not set")
    return chosen


def get_engine(url: str | None = None):
    """Create a SQLAlchemy engine. Imports the driver only when called."""
    from sqlalchemy import create_engine

    return create_engine(resolve_database_url(url), future=True)
