# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Load OPSD features into Unity Catalog
# MAGIC Copy `data/processed/*.parquet` into a UC Volume, then materialize Delta tables for training.

# COMMAND ----------

# MAGIC %pip install --quiet "git+https://github.com/mehmetertac/energy-forecasting-service-.git@v1.3.0#egg=energy-forecasting-service[db,pipeline]"

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "energy")
dbutils.widgets.text("volume_rel_path", "raw/processed")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume_path = f"/Volumes/{catalog}/{schema}/processed/{dbutils.widgets.get('volume_rel_path')}"

# COMMAND ----------

import pandas as pd
from pyspark.sql import functions as F

features_path = f"{volume_path}/features.parquet"
plants_path = f"{volume_path}/plants.parquet"

features = spark.read.parquet(features_path)
plants = spark.read.parquet(plants_path)

features.write.format("delta").mode("overwrite").saveAsTable(f"{catalog}.{schema}.features_hourly")
plants.write.format("delta").mode("overwrite").saveAsTable(f"{catalog}.{schema}.plants")

display(spark.table(f"{catalog}.{schema}.features_hourly").limit(5))