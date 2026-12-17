"""MLflow pyfunc wrapper for LGBMQuantileForecaster (Databricks / UC registry)."""

from __future__ import annotations

import mlflow.pyfunc
import pandas as pd

from energy_forecasting.model.lgbm import LGBMQuantileForecaster


class LGBMQuantileModel(mlflow.pyfunc.PythonModel):
    """Load boosters from a ``model_blob`` artifact written by ``to_bytes()``."""

    def __init__(self, forecaster: LGBMQuantileForecaster | None = None) -> None:
        self._model = forecaster

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        if self._model is not None:
            return
        with open(context.artifacts["model_blob"], "rb") as handle:
            self._model = LGBMQuantileForecaster.from_bytes(handle.read())

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params=None,
    ) -> pd.DataFrame:
        _ = context
        if self._model is None:
            raise RuntimeError("model not loaded")
        preds = self._model.predict(model_input)
        return pd.DataFrame(
            {
                "pred_q10": preds[0.1],
                "pred_q50": preds[0.5],
                "pred_q90": preds[0.9],
            }
        )