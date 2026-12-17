# Databricks notebooks (source format)

Import these `.py` files into **Databricks Free Edition** as notebooks (Workspace → Import → File).

| Notebook | Purpose |
|----------|---------|
| [01_load_data.py](01_load_data.py) | UC Volume → Delta `features_hourly`, `plants` |
| [02_train_lgbm.py](02_train_lgbm.py) | MLflow 3 Logged Models, register `lgbm_solar_quantile`, `champion` alias |
| [03_tft_smoke.py](03_tft_smoke.py) | Optional TFT smoke when torch is available |
| [04_batch_inference_monitor.py](04_batch_inference_monitor.py) | Delta inference table + monitor (or PSI fallback) |

Pin installs to a release tag (e.g. `v1.3.0`). MLflow 3 runs **only** on Databricks; the local package stays on `mlflow<3`.

Screenshots and quota notes: [docs/databricks.md](../docs/databricks.md).