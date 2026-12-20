"""Run one day of the production loop, or advance the replay cursor."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

from energy_forecasting.db.engine import get_engine
from energy_forecasting.db.migrate import apply_migrations
from energy_forecasting.pipeline.steps import next_as_of, run_daily

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=None, help="Replay this YYYY-MM-DD instead of the cursor")
    parser.add_argument("--advance", action="store_true", help="Run the next date after the last success")
    parser.add_argument(
        "--dry-run-issue",
        action="store_true",
        help="Evaluate the retrain rule without opening an issue",
    )
    parser.add_argument("--interval-method", default=None, choices=("raw", "cqr", "aci"))
    parser.add_argument("--aci-gamma", type=float, default=None)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()
    if args.date and args.advance:
        logger.error("pass only one of --date and --advance")
        return 2

    try:
        engine = get_engine(args.database_url)
        apply_migrations(engine)
        as_of = date.fromisoformat(args.date) if args.date else next_as_of(engine)
        result = run_daily(
            as_of,
            engine=engine,
            dry_run_issue=args.dry_run_issue,
            interval_method=args.interval_method,
            aci_gamma=args.aci_gamma,
        )
    except Exception as exc:
        logger.error("pipeline failed: %s", exc)
        return 1

    logger.info("pipeline %s status=%s forecasts=%s", result["as_of"], result["status"], result["n_forecasts"])
    return 0 if result["status"] in {"success", "degraded"} else 1


if __name__ == "__main__":
    sys.exit(main())
