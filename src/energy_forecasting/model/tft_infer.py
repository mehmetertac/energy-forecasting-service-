"""Optional TFT inference from a Lightning checkpoint.

The daily flow skips this step when torch or the checkpoint is missing and records
the run as degraded. CI does not install torch.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class TFTUnavailable(RuntimeError):
    """Torch or a checkpoint is not available for TFT inference."""


def tft_runtime_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def forecast_tft_checkpoint(
    checkpoint: Path | str,
    frame: pd.DataFrame,
    *,
    max_train_time_idx: int,
) -> pd.DataFrame:
    """Run ``TFTForecaster.predict_quantiles`` and return wide P10/P50/P90 rows.

    ``frame`` must already be a ``prepare_tft_frame`` table. This function does not
    build that table; the caller does, and only when torch imports.
    """
    if not tft_runtime_available():
        raise TFTUnavailable("torch is not installed")
    path = Path(checkpoint)
    if not path.exists():
        raise TFTUnavailable(f"checkpoint not found: {path}")

    from energy_forecasting.model.tft import TFTForecaster

    forecaster = TFTForecaster()
    forecaster.prepare_training_dataset(frame)
    forecaster.load_checkpoint(path)
    return forecaster.predict_quantiles(frame, max_train_time_idx=max_train_time_idx)
