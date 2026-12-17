# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Batch inference → Delta inference table → Lakehouse Monitoring
# MAGIC Loads `models:/<catalog>.<schema>.lgbm_solar_quantile@champion`, scores holdout rows, writes `solar_forecast_inference`, then creates a data-profiling monitor with the training slice as baseline.

# COMMAND ----------

# MAGIC %pip install --quiet "git+https://github.com/mehmetertac/energy-forecasting-service-.git@v1.3.0#egg=energy-forecasting-service[db,pipeline]"

# COMMAND ----------

import mlflow

mlflow.set_registry_uri("databricks-uc")

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "energy")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
model_uri = f"models:/{catalog}.{schema}.lgbm_solar_quantile@champion"
inference_table = f"{catalog}.{schema}.solar_forecast_inference"
baseline_table = f"{catalog}.{schema}.lgbm_supervised"

# COMMAND ----------

model = mlflow.pyfunc.load_model(model_uri)

# COMMAND ----------

import pandas as pd

holdout = spark.table(baseline_table).filter("issue_day >= date_sub(current_date(), 14)").toPandas()
# Adapt columns to the pyfunc wrapper used in 02_train_lgbm.py
predictions = model.predict(holdout)

out = holdout.assign(
    pred_q10=predictions.get(0.1, predictions["pred_q10"]),
    pred_q50=predictions.get(0.5, predictions["pred_q50"]),
    pred_q90=predictions.get(0.9, predictions["pred_q90"]),
).rename(columns={"y": "actual"})

spark.createDataFrame(out).write.format("delta").mode("overwrite").saveAsTable(inference_table)
display(spark.table(inference_table).limit(10))

# COMMAND ----------

# Lakehouse Monitoring (data profiling) — may require a paid capability; see docs/databricks.md
try:
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.catalog import MonitorInferenceLog, MonitorInfoStatus

    w = WorkspaceClient()
    w.quality_monitors.create(
        table_name=inference_table,
        inference_log=MonitorInferenceLog(
            problem_type="PROBLEM_TYPE_REGRESSION",
            prediction_col="pred_q50",
            label_col="actual",
            timestamp_col="issue_time",
            granularities=["1 day"],
        ),
        baseline_table_name=baseline_table,
    )
    print("monitor created")
except Exception as exc:
    print(f"monitor API unavailable in Free Edition: {exc}")
    print("Falling back to PSI via energy_forecasting.monitoring.drift")

# COMMAND ----------

# PSI fallback (same logic as Prefect daily flow)
from energy_forecasting.monitoring.drift import psi as feature_psi

baseline = spark.table(baseline_table).sample(fraction=0.2, seed=7).toPandas()
scored = spark.table(inference_table).toPandas()
if "ghi_wm2" in baseline.columns and "ghi_wm2" in scored.columns:
    print({"feature": "ghi_wm2", "psi": feature_psi(baseline["ghi_wm2"].to_numpy(), scored["ghi_wm2"].to_numpy())})