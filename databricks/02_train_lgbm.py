# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — LightGBM quantiles with MLflow 3 Logged Models + Unity Catalog
# MAGIC Requires **Databricks Runtime** with MLflow 3.x. Local repo stays on `mlflow<3`; this notebook is the registry path for interviews.

# COMMAND ----------

# MAGIC %pip install --quiet "git+https://github.com/mehmetertac/energy-forecasting-service-.git@v1.3.0#egg=energy-forecasting-service[db,pipeline]"

# COMMAND ----------

import tempfile
from pathlib import Path

import mlflow
from mlflow.models import infer_signature

mlflow.set_registry_uri("databricks-uc")

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "energy")
dbutils.widgets.text("model_name", "lgbm_solar_quantile")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
uc_model = f"{catalog}.{schema}.{dbutils.widgets.get('model_name')}"

# COMMAND ----------

import pandas as pd

from energy_forecasting.model.lgbm_pyfunc import LGBMQuantileModel
from energy_forecasting.pipeline.ablation import run_ablation
from energy_forecasting.pipeline.features import feature_columns_for_set
from energy_forecasting.pipeline.steps import train_lightgbm_frame

# Build a supervised frame from Delta (simplified: use pre-materialized issue rows table if present).
issue_table = f"{catalog}.{schema}.lgbm_supervised"
if spark.catalog.tableExists(issue_table):
    frame = spark.table(issue_table).toPandas()
else:
    raise RuntimeError(f"create {issue_table} first (ingest + issue-frame job) or run local ingest → export")

frame["issue_day"] = pd.to_datetime(frame["issue_time"], utc=True).dt.date

# COMMAND ----------

mlflow.set_experiment("/Shared/energy-forecasting-lgbm")

feature_sets = ("calendar", "solar", "weather")
for name in feature_sets:
    columns = feature_columns_for_set(name)
    train = frame[frame["issue_day"] < frame["issue_day"].max()]
    model, used = train_lightgbm_frame(train, n_estimators=120, feature_columns=columns)
    sample = train[used].head(20)
    raw = model.predict(sample)
    preds = pd.DataFrame({"pred_q10": raw[0.1], "pred_q50": raw[0.5], "pred_q90": raw[0.9]})
    signature = infer_signature(sample[used], preds)

    blob = Path(tempfile.mkstemp(suffix=".bin")[1])
    blob.write_bytes(model.to_bytes())

    with mlflow.start_run(run_name=f"lgbm-{name}") as run:
        mlflow.log_params({"feature_set": name, "n_features": len(used)})
        model_info = mlflow.pyfunc.log_model(
            python_model=LGBMQuantileModel(),
            artifact_path="model",
            artifacts={"model_blob": str(blob)},
            registered_model_name=uc_model if name == "weather" else None,
            signature=signature,
            name=f"lgbm-{name}",
        )
        mlflow.log_metrics({"holdout_placeholder": 0.0})
        print(run.info.run_id, getattr(model_info, "model_id", model_info))

# COMMAND ----------

# Optional ablation table (same holdout logic as scripts/ablation_weather.py)
ablation = run_ablation(frame, holdout_days=14, n_estimators=120, min_data_in_leaf=20)
display(spark.createDataFrame(ablation))

# COMMAND ----------

from mlflow import MlflowClient

client = MlflowClient(registry_uri="databricks-uc")
versions = client.search_model_versions(f"name='{uc_model}'")
if versions:
    version = versions[0].version
    client.set_registered_model_alias(uc_model, "champion", version)
    print(f"alias champion → version {version}")