"""Train the LightGBM quantile model on observations already in Postgres and register it."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

import lightgbm  # noqa: F401  # before mlflow, see tests/conftest.py
import mlflow
import pandas as pd

from energy_forecasting.config import LGBM_MODEL_NAME, MLRUNS_DIR
from energy_forecasting.db.engine import get_engine
from energy_forecasting.db.migrate import apply_migrations
from energy_forecasting.model.tracking import ExperimentTracker
from energy_forecasting.pipeline.score import score_wide
from energy_forecasting.pipeline.steps import (
    _predict_wide,
    issue_timestamp,
    register_trained_model,
    train_lightgbm_frame,
)
from energy_forecasting.pipeline.supervised import build_supervised

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-until", required=True, help="Last available day, YYYY-MM-DD")
    parser.add_argument("--holdout-days", type=int, default=14)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--min-data-in-leaf", type=int, default=20)
    parser.add_argument("--stage", default="Production")
    parser.add_argument("--no-solar", action="store_true")
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()

    train_until = date.fromisoformat(args.train_until)
    try:
        engine = get_engine(args.database_url)
        apply_migrations(engine)
        frame = build_supervised(engine, train_until=train_until, include_solar=not args.no_solar)
        frame["issue_day"] = pd.to_datetime(frame["issue_time"], utc=True).dt.date
        days = sorted(frame["issue_day"].unique())
        if len(days) > args.holdout_days + 1:
            cut = days[-args.holdout_days]
            train = frame[frame["issue_day"] < cut]
            holdout = frame[frame["issue_day"] >= cut]
            trained_until = issue_timestamp(days[-args.holdout_days - 1])
        else:
            train = frame
            holdout = frame.iloc[0:0]
            trained_until = issue_timestamp(days[-1])

        model, _columns = train_lightgbm_frame(
            train,
            n_estimators=args.n_estimators,
            min_data_in_leaf=args.min_data_in_leaf,
        )
        metrics: dict[str, float | None] = {}
        if not holdout.empty:
            predicted = _predict_wide(model, holdout)
            scored = score_wide(
                predicted,
                holdout.rename(columns={"target_time": "timestamp", "y": "power_mw"})[
                    ["plant_id", "timestamp", "power_mw"]
                ],
            )
            if scored is not None:
                overall = scored["overall"]
                assert isinstance(overall, dict)
                metrics = {key: value for key, value in overall.items() if key.startswith(("pinball", "pi_", "crps"))}

        run_id = _log_mlflow(model, metrics, train_until)
        registered = register_trained_model(
            engine,
            model,
            trained_from=issue_timestamp(days[0]),
            trained_until=trained_until,
            metrics={key: value for key, value in metrics.items() if value is not None},
            stage=args.stage,
            mlflow_run_id=run_id,
        )
    except Exception as exc:
        logger.error("train_lgbm failed: %s", exc)
        return 1

    logger.info(
        "registered %s v%s stage=%s trained_until=%s",
        registered["name"],
        registered["version"],
        registered["stage"],
        trained_until.date().isoformat(),
    )
    return 0


def _log_mlflow(model, metrics: dict[str, float | None], train_until: date) -> str | None:
    try:
        tracker = ExperimentTracker(experiment_name="energy-forecasting-lgbm", tracking_uri=MLRUNS_DIR)
        tracker.start_run(
            f"{LGBM_MODEL_NAME}-{train_until.isoformat()}",
            {
                "model": LGBM_MODEL_NAME,
                "n_estimators": model.n_estimators,
                "quantiles": model.quantiles,
                "features": model.feature_names,
            },
        )
        tracker.log_metrics({key: value for key, value in metrics.items() if value is not None})
        run = mlflow.active_run()
        run_id = None if run is None else run.info.run_id
        tracker.end_run()
        return run_id
    except Exception as exc:
        logger.warning("mlflow logging skipped: %s", exc)
        return None


if __name__ == "__main__":
    sys.exit(main())
