"""GET /monitoring contract."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from energy_forecasting.api.app import create_app
from energy_forecasting.api.schema import DailyScorePoint, MonitoringResponse
from energy_forecasting.serving.store import publish_batch


def test_monitoring_503_when_database_url_is_unset(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("energy_forecasting.db.engine.DATABASE_URL", None)
    db_path = tmp_path / "forecasts.db"
    publish_batch(
        pytest.importorskip("pandas").DataFrame(
            {
                "timestamp": ["2020-06-01T00:00:00+00:00"],
                "plant_id": ["DE_PV_001"],
                "horizon": [1],
                "pred_q10": [1.0],
                "pred_q50": [2.0],
                "pred_q90": [3.0],
            }
        ),
        model_name="tft",
        model_version="1",
        model_stage="Production",
        run_id="run",
        db_path=db_path,
    )
    client = TestClient(create_app(db_path=db_path))
    response = client.get("/monitoring")
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "monitoring_unavailable"


def test_monitoring_200_with_injected_reader(tmp_path: Path):
    def _reader(days: int) -> MonitoringResponse:
        return MonitoringResponse(
            days=days,
            scores=[
                DailyScorePoint(
                    score_date="2020-06-01",
                    model_name="lgbm-solar-quantile",
                    model_version="1",
                    pinball_q50=0.2,
                    pi_coverage=0.7,
                    n_points=24,
                )
            ],
            feature_psi={"ghi_wm2": 0.3},
            prediction_psi=0.1,
            dataset_drift=True,
            retrain_triggered=True,
            retrain_reasons=["feature PSI ghi_wm2=0.300 above 0.20"],
        )

    client = TestClient(create_app(get_monitoring=_reader))
    response = client.get("/monitoring", params={"days": 14})
    assert response.status_code == 200
    body = response.json()
    assert body["retrain_triggered"] is True
    assert body["scores"][0]["pi_coverage"] == pytest.approx(0.7)
    assert body["feature_psi"]["ghi_wm2"] == pytest.approx(0.3)
