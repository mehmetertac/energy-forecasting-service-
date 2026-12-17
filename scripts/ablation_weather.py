"""CLI: compare calendar / solar / weather feature sets (LightGBM holdout)."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import lightgbm  # noqa: F401
import matplotlib.pyplot as plt

from energy_forecasting.config import ARTIFACTS_DIR
from energy_forecasting.db.engine import get_engine
from energy_forecasting.db.migrate import apply_migrations
from energy_forecasting.pipeline.ablation import run_ablation
from energy_forecasting.pipeline.supervised import build_supervised

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _plot_summary(summary, path: Path) -> None:

    overall = summary[summary["horizon"].isna()]
    if overall.empty or "crps" not in overall.columns:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(overall["feature_set"], overall["crps"], color=["#4c78a8", "#72b7b2", "#f58518"])
    ax.set_ylabel("CRPS (lower is better)")
    ax.set_title("Weather ablation — holdout CRPS")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-until", required=True)
    parser.add_argument("--holdout-days", type=int, default=14)
    parser.add_argument("--n-estimators", type=int, default=120)
    parser.add_argument("--min-data-in-leaf", type=int, default=20)
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "reports" / "ablation_weather.csv")
    args = parser.parse_args()

    try:
        engine = get_engine(args.database_url)
        apply_migrations(engine)
        frame = build_supervised(
            engine,
            train_until=date.fromisoformat(args.train_until),
            include_solar=True,
        )
        result = run_ablation(
            frame,
            holdout_days=args.holdout_days,
            n_estimators=args.n_estimators,
            min_data_in_leaf=args.min_data_in_leaf,
        )
    except Exception as exc:
        logger.error("ablation failed: %s", exc)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    _plot_summary(result, args.out.with_suffix(".png"))
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())