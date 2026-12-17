# Databricks Free Edition path

This repo keeps **local MLflow 2.x** (`mlflow<3` in `pyproject.toml`). The notebooks under [databricks/](../databricks/) run on **Databricks** with MLflow 3, Unity Catalog, and Delta.

## Checklist

1. Sign up for [Databricks Free Edition](https://www.databricks.com/learn/free-edition).
2. Create catalog `main` (or edit widgets) and schema `energy`.
3. Upload `data/processed/*.parquet` to a UC Volume (`/Volumes/main/energy/processed/...`).
4. Run notebooks in order: `01_load_data` → `02_train_lgbm` → `04_batch_inference_monitor`. Use `03_tft_smoke` only when torch installs on your cluster.

## What to capture (screenshots)

Save PNGs under `docs/databricks/` and link them here after you run the notebooks:

| File | Content |
|------|---------|
| `docs/databricks/mlflow-experiment.png` | Experiment with three feature-set runs |
| `docs/databricks/logged-model.png` | MLflow 3 **Logged Model** detail |
| `docs/databricks/uc-model-version.png` | Unity Catalog model `lgbm_solar_quantile` version |
| `docs/databricks/inference-table.png` | Delta table `solar_forecast_inference` |
| `docs/databricks/monitor.png` | Lakehouse Monitoring dashboard **or** PSI fallback output |

## Quotas and fallbacks

| Capability | Free Edition note |
|------------|-------------------|
| **Model Serving** | Often limited or absent — this project documents **batch** scoring to Delta instead. |
| **Lakehouse Monitoring** | `quality_monitors.create` may fail — notebook `04` catches the error and runs **PSI** via `energy_forecasting.monitoring.drift.psi` on `ghi_wm2`. |
| **TFT training** | Serverless may not install torch — skip `03_tft_smoke` and cite LightGBM + UC registry in interviews. |

## Batch production loop (same story as Postgres)

```mermaid
sequenceDiagram
  participant NB as Notebook04
  participant UC as UnityCatalogModel
  participant Delta as solar_forecast_inference
  participant Mon as MonitorOrPSI

  NB->>UC: load_model champion alias
  NB->>Delta: batch predict P10_P50_P90
  NB->>Mon: baseline training table
  Mon-->>NB: drift metrics
```