"""Bake a small SQLite forecast store for cloud / k8s demos."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from energy_forecasting.config import FORECAST_DB
from energy_forecasting.model.registry import REGISTERED_MODEL_NAME
from energy_forecasting.serving.store import BatchMetadata, get_batch_metadata, get_forecasts, init_db, publish_batch

DEMO_PLANTS = ("DE_PV_001", "DE_PV_002", "DE_PV_003")
MAX_BYTES = 1_000_000


def default_demo_store_path(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[3]
    return root / "docker" / "demo-store" / "forecasts.db"


def _synthetic_demo_frame() -> pd.DataFrame:
    ts = pd.date_range("2020-06-01", periods=24, freq="h", tz="UTC")
    rows: list[dict[str, object]] = []
    for plant_id in DEMO_PLANTS:
        base = hash(plant_id) % 7
        for horizon, stamp in enumerate(ts, start=1):
            scale = 0.4 + (base * 0.05)
            center = scale * (12 if 6 <= stamp.hour <= 18 else 1)
            rows.append(
                {
                    "timestamp": stamp,
                    "plant_id": plant_id,
                    "horizon": horizon,
                    "pred_q10": max(0.0, center * 0.85),
                    "pred_q50": max(0.0, center),
                    "pred_q90": max(0.0, center * 1.15),
                    "actual": max(0.0, center * 1.02),
                }
            )
    return pd.DataFrame(rows)


def _copy_from_existing_store(source: Path) -> tuple[pd.DataFrame, BatchMetadata] | None:
    if not source.exists():
        return None
    try:
        meta = get_batch_metadata(db_path=source, max_age_hours=float("inf"))
        frames: list[pd.DataFrame] = []
        for plant_id in DEMO_PLANTS:
            try:
                _, rows = get_forecasts(plant_id=plant_id, horizon=24, as_of=None, db_path=source)
            except Exception:
                continue
            if not rows.empty:
                frames.append(rows)
        if not frames:
            return None
        return pd.concat(frames, ignore_index=True), meta
    except Exception:
        return None


def export_demo_store(
    *,
    out_path: Path | None = None,
    source_db: Path | None = None,
    force_synthetic: bool = False,
) -> Path:
    target = out_path or default_demo_store_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    source = source_db or FORECAST_DB

    meta: BatchMetadata | None = None
    if not force_synthetic:
        copied = _copy_from_existing_store(source)
        if copied is not None:
            forecasts, meta = copied
        else:
            forecasts = _synthetic_demo_frame()
    else:
        forecasts = _synthetic_demo_frame()

    if target.exists():
        target.unlink()

    init_db(target)
    publish_batch(
        forecasts,
        model_name=meta.model_name if meta else REGISTERED_MODEL_NAME,
        model_version=meta.model_version if meta else "demo",
        model_stage=meta.model_stage if meta else "Production",
        run_id=meta.run_id if meta else "demo-store-export",
        generated_at=datetime(2020, 6, 1, 6, 0, tzinfo=UTC),
        db_path=target,
    )

    size = target.stat().st_size
    if size > MAX_BYTES:
        raise RuntimeError(f"demo store too large ({size} bytes > {MAX_BYTES})")

    return target