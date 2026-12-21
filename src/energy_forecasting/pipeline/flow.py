"""Prefect entrypoint for the daily replay. The step functions live in steps.py."""

from __future__ import annotations

from datetime import date

from energy_forecasting.pipeline.steps import run_daily


def daily_flow(
    as_of: date,
    dry_run_issue: bool = False,
    interval_method: str | None = None,
    aci_gamma: float | None = None,
) -> dict:
    """Fetch, forecast, score, and check drift for one replay date."""
    return run_daily(
        as_of,
        dry_run_issue=dry_run_issue,
        interval_method=interval_method,
        aci_gamma=aci_gamma,
    )


try:
    from prefect import flow

    daily_flow = flow(name="daily-energy-forecast")(daily_flow)
except ImportError:
    pass
