# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — TFT smoke (optional)
# MAGIC Free Edition serverless may not install `torch` / `pytorch-forecasting`. If `%pip install` fails, skip this notebook and keep the LightGBM + batch path in `04_batch_inference_monitor.py`.

# COMMAND ----------

dbutils.widgets.dropdown("run_tft", "false", ["true", "false"])
if dbutils.widgets.get("run_tft") != "true":
    dbutils.notebook.exit("TFT smoke skipped — set run_tft=true on a cluster with GPU/CPU torch wheels.")

# COMMAND ----------

# MAGIC %pip install --quiet "git+https://github.com/mehmetertac/energy-forecasting-service-.git@v1.3.0#egg=energy-forecasting-service[train]"

# COMMAND ----------

import mlflow

mlflow.set_registry_uri("databricks-uc")

# Smoke flags mirror scripts/train.py — adjust paths to Delta-exported panels.
print("Run scripts/train.py equivalent with --max-plants 2 --max-epochs 1 --hidden-size 16")
print("Then mlflow.pyfunc.log_model(..., name='tft-smoke') and register under catalog.schema.tft_solar_quantile")