"""LightGBM quantile regression for day-ahead solar (q10 / q50 / q90)."""

from __future__ import annotations

import json
from typing import Any

# Import LightGBM before any MLflow import in this process. On Windows the
# reverse order crashes inside LGBM_DatasetSetField (two OpenMP runtimes).
import lightgbm as lgb
import numpy as np
import pandas as pd

from energy_forecasting.config import DEFAULT_QUANTILES


def _monotone_quantiles(columns: dict[float, np.ndarray]) -> dict[float, np.ndarray]:
    """Sort each row so quantile levels never cross."""
    levels = sorted(columns)
    stacked = np.vstack([np.asarray(columns[level], dtype=float) for level in levels])
    stacked = np.sort(stacked, axis=0)
    stacked = np.clip(stacked, 0.0, None)
    return {level: stacked[index] for index, level in enumerate(levels)}


class LGBMQuantileForecaster:
    """One booster per quantile. The serialized form is JSON of booster strings."""

    def __init__(
        self,
        *,
        quantiles: list[float] | None = None,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_data_in_leaf: int = 20,
        seed: int = 7,
    ) -> None:
        self.quantiles = list(quantiles or DEFAULT_QUANTILES)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.seed = seed
        self.feature_names: list[str] = []
        self.boosters: dict[float, Any] = {}

    def fit(self, frame: pd.DataFrame, feature_names: list[str], target: str = "y") -> LGBMQuantileForecaster:
        work = frame.dropna(subset=[target, *feature_names]).copy()
        if work.empty:
            raise ValueError("no training rows after dropping missing features")
        self.feature_names = list(feature_names)
        matrix = np.ascontiguousarray(work[self.feature_names].to_numpy(dtype=np.float64))
        label = np.ascontiguousarray(work[target].to_numpy(dtype=np.float64))
        self.boosters = {}
        for quantile in self.quantiles:
            dataset = lgb.Dataset(
                matrix,
                label=label,
                feature_name=self.feature_names,
                free_raw_data=False,
            )
            params = {
                "objective": "quantile",
                "alpha": float(quantile),
                "learning_rate": self.learning_rate,
                "num_leaves": self.num_leaves,
                "min_data_in_leaf": self.min_data_in_leaf,
                "verbosity": -1,
                "seed": self.seed,
                "deterministic": True,
                "force_col_wise": True,
            }
            self.boosters[float(quantile)] = lgb.train(
                params, dataset, num_boost_round=self.n_estimators
            )
        return self

    def predict(self, frame: pd.DataFrame) -> dict[float, np.ndarray]:
        if not self.boosters:
            raise RuntimeError("model is not fitted")
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        matrix = np.ascontiguousarray(frame[self.feature_names].to_numpy(dtype=np.float64))
        raw = {quantile: booster.predict(matrix) for quantile, booster in self.boosters.items()}
        return _monotone_quantiles(raw)

    def to_bytes(self) -> bytes:
        payload = {
            "quantiles": self.quantiles,
            "feature_names": self.feature_names,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "seed": self.seed,
            "models": {str(quantile): booster.model_to_string() for quantile, booster in self.boosters.items()},
        }
        return json.dumps(payload).encode("utf-8")

    @classmethod
    def from_bytes(cls, blob: bytes) -> LGBMQuantileForecaster:
        payload = json.loads(bytes(blob).decode("utf-8"))
        model = cls(
            quantiles=payload["quantiles"],
            n_estimators=payload["n_estimators"],
            learning_rate=payload["learning_rate"],
            num_leaves=payload["num_leaves"],
            min_data_in_leaf=payload["min_data_in_leaf"],
            seed=payload["seed"],
        )
        model.feature_names = list(payload["feature_names"])
        model.boosters = {
            float(quantile): lgb.Booster(model_str=text) for quantile, text in payload["models"].items()
        }
        return model
