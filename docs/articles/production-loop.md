# The production loop: schema → flow → drift → cloud

**Short post draft** for LinkedIn or a blog. Pairs with v1.2–v1.3 of [energy-forecasting-service](https://github.com/mehmetertac/energy-forecasting-service-).

## Why batch inference

Day-ahead solar needs a long encoder and known-future covariates. That work belongs on a **schedule**, not inside `POST /forecast`. The API serves **cached quantiles** with model version in every payload; freshness is a product choice (`FORECAST_MAX_AGE_HOURS`), not an accident.

## Sequence (one replay day)

```mermaid
sequenceDiagram
  participant GH as GitHubActions
  participant PF as PrefectDailyFlow
  participant PG as Postgres
  participant REG as ModelRegistry
  participant JOB as BatchPublish
  participant SQL as SQLiteStore
  participant API as FastAPI
  participant MON as DriftRules

  GH->>PF: cron 05:00 UTC
  PF->>PG: ingest observations and forecasts vintages
  PF->>REG: resolve LGBM or TFT Production
  PF->>PG: write quantile rows issue_time x target_time
  JOB->>REG: load Production pyfunc
  JOB->>SQL: atomic publish P10_P50_P90
  API->>SQL: POST forecast read by plant_id
  PF->>MON: PSI coverage pinball
  MON-->>GH: retrain-trigger issue when rule fires
```

## Drift without drama

Coverage below 80% for seven scored days, or feature/prediction **PSI** above 0.20, opens a `retrain-trigger` issue. Locally the same rule logs a dry run. Retrain is still `train.py` / `train_lgbm.py` → registry → `daily_forecast.py`.

## Cloud slice (v1.3)

- **Azure Container Apps** runs the same Docker image; `/forecast` reads a **demo SQLite** snapshot baked at build time.
- **Neon Postgres** backs `/monitoring` when `DATABASE_URL` is set.
- **Databricks** mirrors training/registry/monitoring on Delta for the “Databricks + MLflow + Unity Catalog” interview story.

Public URL: set repository variable `PUBLIC_APP_URL` after `infra/terraform` apply (or link a screen recording if scale-to-zero sleeps).