# PostgreSQL time-series schema

The production loop stores actuals, forecasts, model versions, and monitoring in Postgres (Neon in the scheduled job, TimescaleDB in compose and CI). The DDL is plain PostgreSQL 15+. [`002_timescale.sql`](002_timescale.sql) turns `observations` and `forecasts` into hypertables only when the extension is installed, and a failure there does not block the migration.

Apply with `python -c "from energy_forecasting.db import apply_migrations, get_engine; apply_migrations(get_engine())"` or via `scripts/ingest.py`, which migrates before writing.

## Tables

| Table | Grain |
|-------|--------|
| `series` | One row per `(plant_id, variable)`. Variables: `power_mw`, `ghi_wm2`, `temp_c`, `cloud_cover_pct`. |
| `observations` | One measurement per `(series_id, obs_time)`. |
| `model_versions` | One registered model. LightGBM keeps its booster text in `artifact` so a backtest needs only the database. TFT keeps a checkpoint path in `artifact_uri`. |
| `forecasts` | One predicted quantile. Live rows have `backtest_run_id IS NULL`. |
| `backtest_runs` | One replay of a registered version over a window. |
| `pipeline_runs` | Replay cursor: one row per as-of date. |
| `daily_scores` | Pinball and P10–P90 coverage for the forecasts issued that day. |
| `drift_reports` | Feature PSI, prediction PSI, and the Evidently HTML path. |

## Why `issue_time` × `target_time`

A forecast is two timestamps, not one. `issue_time` is when the forecast was made (the replay morning, 00:00 UTC). `target_time` is the hour it refers to. The same target hour is forecast again the next day at a shorter horizon, so a single `timestamp` column cannot hold both vintages.

That pair is what backtesting and horizon analysis need:

- Horizon is derived, `horizon_h = target_time - issue_time`, so it cannot drift from the two clocks.
- "What did we believe about Tuesday 14:00 as of Monday morning?" is a filter on `issue_time`, not a guess about which batch was current.
- Scoring joins `forecasts.target_time = observations.obs_time`. The join never sees an actual that was used as a feature, because features are built with `obs_time <= issue_time` (weather at the target hour is the documented perfect-forecast covariate; power lags are not).

`horizon` alone, as in the SQLite serving store, is enough for "the latest batch". It is not enough once more than one vintage exists.

## Why quantiles are rows, not columns

`pred_q10 / pred_q50 / pred_q90` columns match the API, and the serving store keeps them that way. The analytical store does not, for three reasons:

1. A model can register a different set of levels (0.05, 0.5, 0.95) without an `ALTER TABLE`.
2. Pinball is one expression, `CASE WHEN y >= v THEN q * (y - v) ELSE (1 - q) * (v - y) END`, grouped by the `quantile` column. Adding a level does not add a query.
3. Coverage, which needs two levels at once, pivots with `MAX(value) FILTER (WHERE quantile = 0.1)`. That pivot is local to [`queries/coverage_by_horizon.sql`](queries/coverage_by_horizon.sql).

The cost is three rows per point instead of one, and a pivot whenever a consumer wants the band as columns. The API and the SQLite store still speak P10/P50/P90 columns; only this store is long.

## Queries

| File | Question |
|------|----------|
| [`queries/coverage_by_horizon.sql`](queries/coverage_by_horizon.sql) | Is the 80% band calibrated at each horizon? |
| [`queries/pinball_by_month.sql`](queries/pinball_by_month.sql) | Where in the year is the pinball loss concentrated? |
| [`queries/latest_forecast_per_series.sql`](queries/latest_forecast_per_series.sql) | What is the newest vintage for each series and target hour? |

## Replay clock

OPSD actuals end on 2020-09-30, so the daily job does not call a live feed. Each run has an as-of date inside 2018-01-09 .. 2020-09-30. `pipeline_runs` remembers the last successful date; `scripts/run_pipeline.py --advance` takes the next one. `--date` re-runs any day. Writes are upserts or delete-then-insert on `(model_version, issue_time)`, so a re-run replaces that vintage and leaves every other vintage in place.
