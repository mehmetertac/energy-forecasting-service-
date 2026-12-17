"""TFT inference stays optional when torch is absent."""

from __future__ import annotations

import pytest

from energy_forecasting.model.tft_infer import TFTUnavailable, forecast_tft_checkpoint, tft_runtime_available


def test_tft_checkpoint_refuses_a_missing_runtime(tmp_path):
    checkpoint = tmp_path / "missing.ckpt"
    if tft_runtime_available() and checkpoint.exists():
        pytest.skip("checkpoint exists")
    with pytest.raises(TFTUnavailable):
        forecast_tft_checkpoint(checkpoint, None, max_train_time_idx=0)  # type: ignore[arg-type]
