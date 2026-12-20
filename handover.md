# Handover

**Last updated:** 2026-12-20

Week 9 project: **energy-forecasting-service** — v1.3.0 adds cloud deploy (Azure Container Apps + GHCR), k8s manifests, Databricks notebooks, and weather ablation on top of the v1.2 production loop.

Remote: https://github.com/mehmetertac/energy-forecasting-service-.git

## What is done

| Area | Status |
|------|--------|
| Production layout (`src/`, `tests/`, `scripts/`, `docker/`, `dashboard/`, CI) | Done |
| Port Week 5 TFT + feature pipeline into `energy_forecasting` | Done — no MinT / N-HiTS |
| MLflow tracking (`params`, per-fold pinball/CRPS/coverage, artifacts) | Done — 3 local smoke runs (`tft-h16/32/64-smoke`) in `./mlruns` |
| MLflow Model Registry + production loader | Done — `tft-solar-quantile` Staging → Production via `scripts/register_model.py` |
| Batch publish job | Done — `scripts/daily_forecast.py` slices day-ahead rows from Production pyfunc → SQLite (`FORECAST_DB`) |
| FastAPI batch inference | Done — `GET /health`, `GET /plants`, `GET /metrics`, `GET /monitoring`, `POST /forecast` |
| Postgres time-series store | Done — `sql/001_schema.sql` (quantile rows, `issue_time` × `target_time`); Timescale optional |
| Ingest + LightGBM quantile model | Done — `scripts/ingest.py`, `scripts/train_lgbm.py` registers `lgbm-solar-quantile` in `model_versions` |
| Daily replay flow | Done — Prefect `daily_flow`; `scripts/run_pipeline.py --date` / `--advance`; GitHub Actions 05:00 UTC |
| Drift + retrain issue | Done — PSI, Evidently HTML, coverage < 80% for 7 days or PSI > 0.20 opens `retrain-trigger` |
| Backtest harness | Done — `scripts/backtest.py` replays a registered version; refuses in-sample windows |
| Monitoring panel | Done — Streamlit Monitoring tab via `GET /monitoring` |
| Failure modes | Done — empty store / stale batch → 503; unknown plant → 404; monitoring without `DATABASE_URL` → 503 |
| W&B optional `--wandb` mirror | Wired; not executed (no `WANDB_API_KEY` on this machine) |
| Unit tests + pre-commit + GitHub Actions CI (no torch) | Done — plus Postgres service for `db`/`pipeline` tests; `repro` job stays on the lockfile and skips those |
| Reproducible host install | Done — `requirements-dev.lock` (`[dev,serve]`), wheels-only docs, `repro` CI matrix |
| Docker image + compose | Done — serve image unchanged; `pipeline` profile adds TimescaleDB + the daily image |
| Streamlit dashboard | Done — site selector, horizon slider, P50 + P10–P90 band, monitoring tab |
| README API reference table + `CHANGELOG.md` | Done — v1.3.0 |
| Demo SQLite baked in serve image (`docker/demo-store/`, `scripts/export_demo_store.py`) | Done — cloud/k8s use `FORECAST_DB=/app/demo/forecasts.db`, `DEMO_FORECAST_SNAPSHOT=1` |
| Azure Container Apps Terraform + tag deploy workflow | Done — `infra/terraform/`, `.github/workflows/deploy.yml` |
| Kubernetes manifests + kind CI job | Done — `k8s/`, dry-run + rollout in CI |
| Databricks UC / MLflow 3 notebooks | Done — `databricks/*.py`, `docs/databricks.md` (screenshots after your run) |
| Weather ablation (calendar / solar / weather) | Done — `scripts/ablation_weather.py`, `pipeline/ablation.py` |
| Publish drafts + Month 4 reflection | Done — `docs/articles/`, `MONTH_4_REFLECTION.md` |
| Git tag `v1.2.0` on production-loop commit | Done locally |
| Public Azure URL + Databricks screenshots | **You** — Terraform apply, notebook run, `PUBLIC_APP_URL` var |
| Interval methods `raw` / `cqr` / `aci` on the daily pipeline and backtest | Done — default `raw`; ACI γ=0.05 |

## Goal

Take the Week 5 global TFT (`QuantileLoss` at 0.1 / 0.5 / 0.9, 168h encoder, 24h horizon) through a recruiter-facing service repo, then close the loop the job ads ask for: a time-series schema, a scheduled pipeline, stored forecast vintages, drift, and a backtest harness.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: --require-hashes -r requirements-dev.lock
python -m pip install --no-deps -e .
pytest tests/ -q
python -m pip install -e ".[train]"
python scripts/fetch_data.py
python scripts/train.py --n-splits 2 --max-epochs 2 --max-plants 2 --hidden-size 16 --limit-train-batches 20 --limit-val-batches 5
python scripts/register_model.py
python scripts/daily_forecast.py
uvicorn energy_forecasting.api.app:app --host 127.0.0.1 --port 8000
mlflow ui --backend-store-uri ./mlruns
```

**Docker (fresh clone):**

```powershell
docker compose up --build
# batch service seeds Production (if missing) and publishes forecasts before API starts
```

Nightly rerun on host:

```powershell
docker compose run --rm batch
# cron example: 0 6 * * * cd /path/to/repo && docker compose run --rm batch
```

Copy Week 5 raw cache instead of re-downloading:

```powershell
Copy-Item -Recurse ..\multi-site-solar-hierarchy\data\raw data\raw
python scripts/fetch_data.py
```

## Repo layout

| Path | Purpose |
|------|---------|
| `src/energy_forecasting/config.py` | Horizon, quantiles, TFT hparams, paths, `FORECAST_DB` |
| `src/energy_forecasting/data/` | OPSD/Open-Meteo fetch, disaggregation, features |
| `src/energy_forecasting/model/tft.py` | `TFTForecaster` |
| `src/energy_forecasting/model/registry.py` | Model Registry, `get_production_model()`, honors `MLFLOW_TRACKING_URI` |
| `src/energy_forecasting/model/tracking.py` | MLflow + optional W&B |
| `src/energy_forecasting/serving/store.py` | SQLite forecast store (atomic publish) |
| `src/energy_forecasting/db/` | Postgres engine, migrations, ingest, repository |
| `src/energy_forecasting/pipeline/` | Issue-time features, daily steps, Prefect `daily_flow` |
| `src/energy_forecasting/monitoring/` | PSI, Evidently report, retrain rule, GitHub issue |
| `src/energy_forecasting/backtest.py` | Replay a `model_versions` row over a window |
| `sql/` | DDL, optional hypertables, coverage / pinball / latest-vintage queries |
| `scripts/ingest.py` | Parquet → `series` + `observations` |
| `scripts/train_lgbm.py` | Fit LightGBM quantiles, register in `model_versions` |
| `scripts/run_pipeline.py` | One replay day (`--date` or `--advance`, `--dry-run-issue`) |
| `scripts/backtest.py` | `--model name:version --start --end` (`--allow-in-sample`, `--write-forecasts`) |
| `dashboard/app.py` | Streamlit dashboard (forecast tab + monitoring tab) |
| `src/energy_forecasting/serving/batch.py` | Day-ahead slice + validate + publish from Production pyfunc |
| `src/energy_forecasting/api/app.py` | FastAPI — serves SQLite store, structured errors + request logging |
| `src/energy_forecasting/api/schema.py` | Pydantic request/response (P10/P50/P90 + optional actual) |
| `dashboard/app.py` | Streamlit dashboard (reads API on :8501) |
| `dashboard/client.py` | HTTP client + latest-origin filter |
| `scripts/daily_forecast.py` | Batch CLI — registry → SQLite |
| `scripts/train.py` | Rolling-origin CV CLI |
| `scripts/register_model.py` | Register best run → Production |
| `scripts/seed_docker_mlruns.py` | Seed `tft-solar-quantile` Production for Docker smoke |
| `requirements-dev.lock` | Universal hashed pin for `[dev,serve]` (wheels-only host/CI install) |
| `docker-compose.yml` | MLflow + one-shot batch + API + dashboard |
| `Dockerfile` | Multi-stage serve image (uvicorn, non-root, `/data` volume) |
| `docs/dashboard.png` | README hero screenshot (Streamlit, not matplotlib) |
| `docs/dashboard.gif` | Short dashboard demo (horizon scrub) |
| `docker/demo-store/forecasts.db` | Baked batch store for cloud/k8s demos |
| `infra/terraform/` | Azure Container Apps module |
| `k8s/` | Deployment, Service, HPA |
| `databricks/` | Free Edition notebook sources |
| `src/energy_forecasting/serving/demo_export.py` | Export helper for demo SQLite |
| `src/energy_forecasting/model/lgbm_pyfunc.py` | UC / MLflow pyfunc wrapper |
| `src/energy_forecasting/pipeline/supervised.py` | Postgres → supervised issue frames |
| `src/energy_forecasting/pipeline/ablation.py` | Feature-set ablation metrics |

## Core module API

```python
from energy_forecasting.data import build_dataset, load_plants_hourly, load_plants_metadata
from energy_forecasting.model.tft_features import prepare_tft_frame
from energy_forecasting.model.tft import TFTForecaster
from energy_forecasting.model.tracking import ExperimentTracker
from energy_forecasting.model.registry import get_production_model, register_best_model
from energy_forecasting.serving import publish_day_ahead_forecasts
from energy_forecasting.api.schema import ForecastRequest, ForecastResponse, QuantileForecast

# Batch job (not the API request path):
meta = publish_day_ahead_forecasts()  # Production pyfunc → FORECAST_DB

# Docker / compose: MLFLOW_TRACKING_URI=http://mlflow:5000, FORECAST_DB=/data/forecasts.db
```

CLI flags on `scripts/run_pipeline.py`: `--date`, `--advance`, `--dry-run-issue`, `--database-url`, `--interval-method {raw,cqr,aci}`, `--aci-gamma`.

CLI flags on `scripts/train_lgbm.py`: `--train-until`, `--holdout-days` (default 14), `--n-estimators`, `--min-data-in-leaf`, `--stage`, `--no-solar`.

CLI flags on `scripts/backtest.py`: `--model` (`name` or `name:version`), `--start`, `--end`, `--plants`, `--write-forecasts`, `--allow-in-sample`, `--no-solar`, `--interval-method {raw,cqr,aci}`, `--aci-gamma`.

CLI flags on `scripts/ingest.py`: `--start`, `--end`, `--database-url`.

`GET /monitoring?days=30` returns rolling pinball, coverage, feature PSI, prediction PSI, and whether the retrain rule fired. 503 `monitoring_unavailable` when `DATABASE_URL` is unset.

CLI flags on `scripts/daily_forecast.py`: `--db`, `--features`, `--horizon`, `--model-max-age-hours`, `--seed-if-missing`.

CLI flags on `scripts/train.py`: `--n-splits`, `--max-epochs`, `--hidden-size`, `--max-plants`, `--limit-train-batches`, `--limit-val-batches`, `--wandb`, `--run-name`.

`scripts/register_model.py`: `--run-id`, `--metric` (default `mean_crps`), `--model-name`, `--no-promote`.

## Inference mode

**Batch (default).** `scripts/daily_forecast.py` runs on a schedule (compose one-shot on startup; cron/`docker compose run --rm batch` nightly). It loads Production pyfunc, slices latest day-ahead origins, validates covariates (optional `--features` parquet), and atomically publishes to SQLite. `POST /forecast` reads the store by `plant_id` + `horizon`. On-demand TFT at request time and streaming sub-hourly updates are documented in README as future paths.

## Retrain signal

The daily flow opens a `retrain-trigger` GitHub issue when P10–P90 coverage is below 80% for 7 scored days, or when the largest feature PSI or the prediction PSI is above 0.20. Locally, with no `GITHUB_TOKEN`, the same rule logs a dry-run. TFT retrain remains `scripts/train.py` → `scripts/register_model.py` → `scripts/daily_forecast.py`. LightGBM retrain is `scripts/train_lgbm.py`.

## Tracking contract

Logged **params:** `horizon`, `hidden_size`, `quantiles`, `encoder_length`, `learning_rate`, `dropout`, `batch_size`, `max_epochs`, `n_splits`.

Logged **metrics (per fold + mean):** `pinball_q10`, `pinball_q50`, `pinball_q90`, `crps`, `pi_coverage`.

## Smoke tracking (2026-09-19)

Three 2-fold / 2-epoch / 2-plant runs, `hidden_size` ∈ {16, 32, 64}. Best by `mean_crps`: `tft-h16-smoke` → registered as `tft-solar-quantile` v1 Production.

## v1.3.0 release (2026-12-16)

- Cloud: GHCR image on `v*` tags, Azure Container Apps Terraform, demo SQLite in Dockerfile.
- k8s manifests with CI kind smoke; Databricks notebook sources; weather ablation CLI.
- Tag `v1.3.0` after CI green, then set `PUBLIC_APP_URL` when Azure is live.

## v1.2.0 release (2026-12-03)

- Postgres schema and analytical queries; ingest; LightGBM quantile registration.
- Prefect daily replay over the OPSD archive, GitHub Actions schedule, Evidently/PSI retrain issues.
- `GET /monitoring`, Streamlit monitoring tab, `scripts/backtest.py`.
- Tag `v1.2.0` after CI is green. Not tagged in this working tree yet.

## v1.0.1 release (2026-11-05)

- README **API reference** table (`/health`, `/plants`, `/metrics`, `/forecast`, `/schema`).
- `CHANGELOG.md` (Keep a Changelog); refreshed `docs/dashboard.png` from running Streamlit (:8501).
- Clean-volume `docker compose up --build` smoke: batch seed → API health → `POST /forecast` 24 rows.

## v1.0.0 release (2026-09-25)

- README rewritten as product page: architecture diagram, dashboard GIF, 3-command quickstart, API example, dispatch narrative, design decisions.
- Public write-up: [docs/linkedin.md](docs/linkedin.md).
- Tagged `v1.0.0` on default branch after CI green + clean-clone compose smoke.

## Suggested next step

1. `terraform apply` in `infra/terraform/` with `TF_VAR_image` and `TF_VAR_database_url`; set GitHub vars/secrets for deploy workflow; push tag `v1.3.0`.
2. Run Databricks notebooks; add screenshots under `docs/databricks/` per `docs/databricks.md`.
3. `python scripts/ablation_weather.py --train-until 2019-12-31` on Neon; paste metrics into `docs/articles/weather-share.md`.
4. Fill interview gaps in `MONTH_4_REFLECTION.md`.

## Key commit

**0a18228** — interval methods `raw` / `cqr` / `aci` on the daily pipeline and backtest.

Previously: **15b6dfd** — v1.3.0 on branch `release/v1.3.0`, PR [#7](https://github.com/mehmetertac/energy-forecasting-service-/pull/7).

Previously: reproducibility sweep — Python 3.11–3.12 pin, `requirements-dev.lock`, wheels-only docs, CI `repro` matrix.
