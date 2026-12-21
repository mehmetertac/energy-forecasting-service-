"""Replay any window with any model version stored in Postgres."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

from energy_forecasting.backtest import run_backtest
from energy_forecasting.db.engine import get_engine
from energy_forecasting.db.migrate import apply_migrations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def _split_model(ref: str) -> tuple[str, str | None]:
    if ":" in ref:
        name, version = ref.rsplit(":", 1)
        return name, version
    return ref, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="name or name:version, e.g. lgbm-solar-quantile:3")
    parser.add_argument("--start", required=True, help="First issue date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Last issue date, YYYY-MM-DD")
    parser.add_argument("--plants", default=None, help="Comma-separated plant ids")
    parser.add_argument("--write-forecasts", action="store_true")
    parser.add_argument("--allow-in-sample", action="store_true")
    parser.add_argument("--no-solar", action="store_true")
    parser.add_argument("--interval-method", default="raw", choices=("raw", "cqr", "aci"))
    parser.add_argument("--aci-gamma", type=float, default=0.05)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()

    name, version = _split_model(args.model)
    plants = None if not args.plants else [item.strip() for item in args.plants.split(",") if item.strip()]
    try:
        engine = get_engine(args.database_url)
        apply_migrations(engine)
        result = run_backtest(
            engine,
            model_name=name,
            version=version,
            start=date.fromisoformat(args.start),
            end=date.fromisoformat(args.end),
            plant_ids=plants,
            write_forecasts=args.write_forecasts,
            allow_in_sample=args.allow_in_sample,
            include_solar=not args.no_solar,
            interval_method=args.interval_method,
            aci_gamma=args.aci_gamma,
        )
    except Exception as exc:
        logger.error("backtest failed: %s", exc)
        return 1

    overall = result["metrics"].get("overall", {})
    logger.info(
        "backtest_run_id=%s n=%s pinball_q50=%s coverage=%s",
        result["backtest_run_id"],
        result["metrics"].get("n"),
        overall.get("pinball_q50"),
        overall.get("pi_coverage"),
    )
    print(json.dumps({"backtest_run_id": result["backtest_run_id"], "metrics": result["metrics"]}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
