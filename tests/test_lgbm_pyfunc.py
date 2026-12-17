"""MLflow pyfunc wrapper for LightGBM quantiles."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from energy_forecasting.model.lgbm import LGBMQuantileForecaster
from energy_forecasting.model.lgbm_pyfunc import LGBMQuantileModel


def test_lgbm_pyfunc_round_trip(synthetic_hourly, synthetic_metadata):
    from energy_forecasting.pipeline.features import build_issue_frame, usable_feature_columns

    issue = pd.Timestamp("2019-06-03 00:00", tz="UTC")
    frame = build_issue_frame(synthetic_hourly, synthetic_metadata, issue, include_solar=True)
    columns = usable_feature_columns(frame)
    train = frame.dropna(subset=["y", *columns])
    model = LGBMQuantileForecaster(n_estimators=5, min_data_in_leaf=1)
    model.fit(train, columns)

    wrapper = LGBMQuantileModel(model)
    out = wrapper.predict(None, train.head(5))
    assert list(out.columns) == ["pred_q10", "pred_q50", "pred_q90"]
    assert (out["pred_q10"] <= out["pred_q50"]).all()