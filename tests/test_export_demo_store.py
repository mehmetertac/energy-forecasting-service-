"""Demo SQLite store export for cloud images."""

from __future__ import annotations

from pathlib import Path

from energy_forecasting.api.app import create_app
from energy_forecasting.serving.demo_export import export_demo_store
from energy_forecasting.serving.store import get_batch_metadata, list_plants


def test_export_demo_store_synthetic_round_trip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("energy_forecasting.serving.store.DEMO_FORECAST_SNAPSHOT", True)
    db_path = tmp_path / "forecasts.db"
    export_demo_store(out_path=db_path, force_synthetic=True)
    meta = get_batch_metadata(db_path=db_path, max_age_hours=float("inf"))
    assert meta.model_stage == "Production"
    plants = list_plants(db_path=db_path)
    assert len(plants) >= 2

    app = create_app(db_path=db_path)
    from fastapi.testclient import TestClient

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    forecast = client.post("/forecast", json={"plant_id": plants[0], "horizon": 24})
    assert forecast.status_code == 200
    body = forecast.json()
    assert len(body["forecasts"]) == 24
    assert {"pred_q10", "pred_q50", "pred_q90"} <= body["forecasts"][0].keys()