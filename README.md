# energy-forecasting-service

[![ci](https://github.com/mehmetertac/energy-forecasting-service-/actions/workflows/ci.yml/badge.svg)](https://github.com/mehmetertac/energy-forecasting-service-/actions/workflows/ci.yml)

Probabilistic day-ahead solar forecasts (**P10 / P50 / P90**) shipped end to end: training → MLflow → registry → batch job → FastAPI → Streamlit.

![Solar forecast dashboard — P50 with P10–P90 band over actuals](docs/dashboard.png)

![Dashboard demo — site selector and horizon scrub](docs/dashboard.gif)

Ported from [`multi-site-solar-hierarchy`](https://github.com/mehmetertac/multi-site-solar-hierarchy) (TFT + feature pipeline). MinT reconciliation stays in that repo; this service ships the global plant-level TFT.

## Quick start (3 commands)

Requires **Docker Desktop** (or Docker Engine + Compose).

```powershell
git clone https://github.com/mehmetertac/energy-forecasting-service-.git
cd energy-forecasting-service-
docker compose up --build
```

| Service | URL |
|---------|-----|
| **Dashboard** | http://localhost:8501 |
| **API** | http://localhost:8000 |
| **MLflow** | http://localhost:5000 |

Compose starts MLflow, runs a one-shot **batch** job (`--seed-if-missing`), then brings up the API and dashboard. Open the dashboard to inspect P50 with the P10–P90 band, or hit the API directly:

```powershell
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/forecast `
  -H "Content-Type: application/json" `
  -d '{"plant_id":"DE_PV_001","horizon":24}'
```

## Architecture

```mermaid
flowchart LR
  data[OPSD_and_OpenMeteo] --> train[train.py_TFT]
  train --> mlflow[MLflow_tracking]
  mlflow --> registry[Registry_Production]
  registry --> batch[daily_forecast.py]
  batch --> sqlite[SQLite_FORECAST_DB]
  sqlite --> api[FastAPI]
  api --> dash[Streamlit]
```

**Data** — OPSD plant generation + Open-Meteo weather, disaggregated to hourly plant rows.

**Training** — Week 5 Temporal Fusion Transformer with `QuantileLoss` at 0.1 / 0.5 / 0.9 (168h encoder, 24h horizon). Rolling-origin CV logs pinball, CRPS, and PI coverage per fold.

**Registry** — Best run promoted to `models:/tft-solar-quantile/Production`.

**Batch job** — `scripts/daily_forecast.py` loads Production pyfunc, slices latest day-ahead origins, validates covariates, and atomically publishes to SQLite.

**API** — `POST /forecast` reads the store by `plant_id` + `horizon`. Sub-second lookups; no torch at request time.

**Dashboard** — Streamlit reads the same API contract: site selector, horizon slider, P50 line with P10–P90 band over actuals, pinball/coverage panel. A second tab reads `GET /monitoring` (rolling coverage, pinball, feature PSI, retrain badge) when Postgres is configured.

## Production loop

The SQLite batch store above serves the API. A second store, Postgres, keeps every forecast vintage so the same service can be backtested and monitored.

```mermaid
flowchart LR
  parquet[OPSD_parquet] --> flow[daily_flow]
  flow --> pg[Postgres]
  pg --> backtest[backtest.py]
  pg --> mon["GET /monitoring"]
  mon --> dash[Streamlit_Monitoring]
  flow --> issue[GitHub_issue]
```

| Piece | Where |
|-------|--------|
| Schema | [sql/001_schema.sql](sql/001_schema.sql), optional Timescale in [sql/002_timescale.sql](sql/002_timescale.sql). Design notes in [sql/README.md](sql/README.md). |
| Ingest | `python scripts/ingest.py --end 2019-12-31` |
| LightGBM quantiles | `python scripts/train_lgbm.py --train-until 2019-12-31` writes `model_versions` |
| Daily replay | `python scripts/run_pipeline.py --date 2020-01-02` or `--advance`. Prefect flow: `daily_flow` |
| Schedule | [.github/workflows/daily-pipeline.yml](.github/workflows/daily-pipeline.yml) at 05:00 UTC, against a `DATABASE_URL` secret (Neon) |
| Drift | Evidently HTML under `artifacts/reports/`, plus PSI. Coverage below 80% for 7 scored days, or PSI above 0.20, opens a `retrain-trigger` issue |
| Backtest | `python scripts/backtest.py --model lgbm-solar-quantile:1 --start 2020-01-01 --end 2020-01-14` |
| Interval method | `--interval-method {raw,cqr,aci}` on `scripts/run_pipeline.py` and `scripts/backtest.py`. Default `raw`. `aci` uses γ=0.05 and a night mask. Decision rule: sibling repo `energy-causal-conformal` README. |

The clock is a **replay** over 2018-01-09 .. 2020-09-30. Weather at the target hour is the archive value (a perfect forecast). Power lags never read past `issue_time`. TFT runs only when torch and a checkpoint path are registered; otherwise that step is skipped and the run is `degraded`. LightGBM runs every day.

Compose profile (TimescaleDB, not the default stack):

```powershell
docker compose --profile pipeline up --build db pipeline
```

## Cloud, Kubernetes, and Databricks (v1.3)

| Surface | Docs |
|---------|------|
| **Azure Container Apps** | [infra/terraform/README.md](infra/terraform/README.md) — GHCR image, scale to zero, demo SQLite in the container |
| **Deploy on tag** | [.github/workflows/deploy.yml](.github/workflows/deploy.yml) — set vars `AZURE_RESOURCE_GROUP`, `AZURE_CONTAINER_APP_NAME`, optional `PUBLIC_APP_URL` |
| **Kubernetes (kind)** | [k8s/README.md](k8s/README.md) — Deployment, Service, HPA; `kubectl apply --dry-run=client -k k8s/` in CI |
| **Databricks Free Edition** | [docs/databricks.md](docs/databricks.md), notebooks in [databricks/](databricks/) |

Cloud demo env (also in Terraform):

- `FORECAST_DB=/app/demo/forecasts.db` — baked at build via `python scripts/export_demo_store.py`
- `DEMO_FORECAST_SNAPSHOT=1` — skip staleness checks for the fixed 2020 vintage
- `DATABASE_URL` — Neon free tier for `GET /monitoring`

Publish drafts: [docs/articles/weather-share.md](docs/articles/weather-share.md), [docs/articles/production-loop.md](docs/articles/production-loop.md).

## API example

**Request** (`POST /forecast`):

```json
{
  "plant_id": "DE_PV_001",
  "horizon": 24,
  "as_of": null,
  "known_future": null
}
```

**Response** (excerpt):

```json
{
  "quantiles": [0.1, 0.5, 0.9],
  "inference_mode": "batch",
  "model_name": "tft-solar-quantile",
  "model_version": "1",
  "model_stage": "Production",
  "forecasts": [
    {
      "timestamp": "2020-01-30T10:00:00Z",
      "plant_id": "DE_PV_001",
      "horizon": 1,
      "pred_q10": 37.1,
      "pred_q50": 212.0,
      "pred_q90": 462.9,
      "actual": 205.0
    }
  ]
}
```

Quantiles are clipped to enforce P10 ≤ P50 ≤ P90. Structured JSON logs include `request_id` and `model_version`; error payloads use `{code, message, request_id, model_version}`.

## API reference

All JSON error bodies use `{code, message, request_id, model_version?}`. Successful responses and errors echo **`X-Request-ID`** (client may send `X-Request-ID` on the request).

| Method | Path | Success | Error codes |
|--------|------|---------|-------------|
| `GET` | `/health` | `200` — `status`, production `model_name` / `model_version` / `model_stage`, `inference_mode: batch` | `503` — `empty_forecasts`, `stale_forecast`; or `200` with `status: unhealthy` and `detail` on unexpected failures |
| `GET` | `/plants` | `200` — `{ "plants": ["DE_PV_001", …] }` | `503` — `empty_forecasts`, `stale_forecast` |
| `GET` | `/metrics` | `200` — `pinball_q10/q50/q90`, `pi_coverage`, `run_id`, model identity | `503` — `empty_forecasts`, `metrics_unavailable` |
| `GET` | `/monitoring` | `200` — rolling `scores`, `feature_psi`, `prediction_psi`, `retrain_triggered` | `503` — `monitoring_unavailable` (no `DATABASE_URL`) |
| `POST` | `/forecast` | `200` — `ForecastResponse` with P10/P50/P90 per horizon step | `404` — `unknown_plant`; `422` — validation (bad `plant_id`, `horizon` ∉ 1–24); `503` — `empty_forecasts`, `stale_forecast` |
| `GET` | `/schema` | `200` — example forecast envelope (empty `forecasts` list) | — |

**`POST /forecast` body:** `plant_id` (string), `horizon` (int, default 24, max 24), optional `as_of` (UTC anchor; batch mode uses latest cached origin when omitted), optional `known_future` (ignored in batch mode; reserved for on-demand inference).

OpenAPI: `http://localhost:8000/docs` when the API is running.

## Who consumes these quantiles?

| Role | Surface | Decision |
|------|---------|----------|
| **Dispatch / forecast analyst** | Streamlit dashboard (:8501) | Visual check before the day-ahead gate: band width, recent pinball/coverage, which model version is live |
| **Nomination / EMS / reserve systems** | `POST /forecast` API (:8000) | Machine-readable P10/P50/P90 + `model_version` for schedules, reserve need, and audit trails |
| **Modeling / MLOps** | MLflow UI (:5000), `scripts/train.py`, `scripts/register_model.py` | Train, compare runs, promote Production — the desk reads the result; it does not run promotion |

| Quantile | Operational reading |
|----------|---------------------|
| **P50** | Central schedule: the MW you would bid or nominate as expected plant output |
| **P10** | Downside / firm capacity: output you can count on ~90% of hours — reserve **need** if solar under-delivers |
| **P90** | Upside / curtailment risk: output on high-resource hours — ramp and export constraints |

The P10–P90 band is an 80% prediction interval. If empirical coverage on rolling-origin folds drifts below ~80%, a dispatcher using the band as a reserve envelope is **under-hedged**; far above 80% means over-procuring reserve. CRPS and pinball (not MAE) decide whether a training run is better for this use.

Serving exposes the same three quantiles throughout — never a single MW point without the band.

## Design decisions

### Batch vs on-demand vs streaming

Day-ahead TFT needs a **168h encoder**, known-future calendar/solar rows for all **24 decoder steps**, and a rebuilt `TimeSeriesDataSet`. That work belongs on a **schedule**, not inside a request handler.

| Mode | When it fits | This repo |
|------|----------------|-----------|
| **Batch** | Day-ahead dispatch: forecasts fixed until the next scheduled run | **Default** — nightly `scripts/daily_forecast.py` → SQLite; API serves from `FORECAST_DB` |
| **On-demand** | Intra-day reforecasts when new NWP or meter data arrives | Not implemented; `known_future` on the request schema is reserved |
| **Streaming** | Sub-hourly updates pushed to subscribers | Out of scope |

### Model registry

Production resolves `models:/tft-solar-quantile/Production`. The batch job loads the pyfunc; the API reads SQLite — **not** a checkpoint path and **not** MLflow at request time. Promotion updates forecasts on the next batch run without rebuilding the Docker image.

### Docker image trade-offs

Multi-stage **serve-only** image (~**1.39 GB** — no torch). Model artifacts are **pulled at runtime** from MLflow, not baked in.

| Approach | Pros | Cons |
|----------|------|------|
| **Bake into image** | Works offline | Every promotion requires rebuild; `mlruns/` bloats layers |
| **Pull at runtime (chosen)** | Image stays code-only; registry updates without rebuild | Needs MLflow URI; empty store → 503 |

If on-demand TFT inference is added later, use the CPU torch index (~200 MB) — default CUDA torch (~2 GB) dominates image size. Details in [docker/README.md](docker/README.md).

### When to retrain

Retrain when empirical **P10–P90 coverage** stays under **80% for 7 scored days**, or when feature or prediction **PSI exceeds 0.20**. The daily flow evaluates that rule and opens a GitHub issue labelled `retrain-trigger` (dry-run locally, when no `GITHUB_TOKEN` is set).

1. Check `GET /monitoring` or `GET /metrics`.
2. `python scripts/train_lgbm.py --train-until <date>` (or `scripts/train.py` for the TFT).
3. Promote the TFT with `python scripts/register_model.py` when that model changed.
4. Publish the API batch: `python scripts/daily_forecast.py`. The Postgres loop picks up the new LightGBM row on the next `scripts/run_pipeline.py`.

## Train locally

Requires **Python 3.11 or 3.12** (`requires-python = ">=3.11,<3.13"`).

**Reproducible install (CI-parity, no torch):** third-party deps install from wheels only using the hashed lock; the editable install adds this repo without re-resolving deps.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: --require-hashes -r requirements-dev.lock
python -m pip install --no-deps -e .
pytest tests/ -q
```

Regenerate the lock after dependency changes:

```powershell
uv pip compile pyproject.toml --universal --extra dev --extra serve --generate-hashes --no-emit-package energy-forecasting-service -o requirements-dev.lock
```

Optional **training** stack (torch, not in the lock):

```powershell
python -m pip install -e ".[train]"
python scripts/fetch_data.py

# Smoke train (logs to ./mlruns)
python scripts/train.py --n-splits 2 --max-epochs 2 --max-plants 2 --hidden-size 16 --limit-train-batches 20 --limit-val-batches 5 --run-name tft-h16-smoke

python scripts/register_model.py
python scripts/daily_forecast.py
uvicorn energy_forecasting.api.app:app --host 127.0.0.1 --port 8000
mlflow ui --backend-store-uri ./mlruns
```

Install git hooks once: `pre-commit install`

## Experiment tracking

**MLflow is the backbone** (self-managed, `./mlruns`). Each training run logs params, per-fold pinball/CRPS/coverage, OOF parquet, quantile-band plot, and checkpoint.

**W&B is optional** — mirror one run with `--wandb` on `scripts/train.py` (requires `WANDB_API_KEY`).

## Layout

```
src/energy_forecasting/data/    # OPSD + Open-Meteo, features
src/energy_forecasting/model/   # TFT, metrics, CV, MLflow tracking
src/energy_forecasting/api/     # P10/P50/P90 schema + FastAPI batch inference
src/energy_forecasting/serving/ # SQLite forecast store + day-ahead publish pipeline
src/energy_forecasting/db/      # Postgres engine, migrations, ingest
src/energy_forecasting/pipeline/# issue-time features, daily steps, Prefect flow
src/energy_forecasting/monitoring/ # PSI, Evidently report, retrain rule
scripts/train.py                # rolling-origin CV + tracking
scripts/train_lgbm.py           # LightGBM quantiles → model_versions
scripts/register_model.py       # register best run → Production
scripts/daily_forecast.py       # nightly batch: registry → SQLite
scripts/run_pipeline.py         # one replay day: actuals → forecasts → drift
scripts/backtest.py             # replay a registered version over a window
src/energy_forecasting/model/conformal.py  # raw / CQR / ACI interval post-processor
sql/                            # Postgres DDL, Timescale option, analytical queries
dashboard/                      # Streamlit dashboard (:8501 in compose)
docker-compose.yml              # MLflow + batch + API + dashboard
.github/workflows/ci.yml
```

## Docs

| Doc | Purpose |
|-----|---------|
| [handover.md](handover.md) | Live status and API |
| [docs/linkedin.md](docs/linkedin.md) | Paste-ready public write-up |
| [docker/README.md](docker/README.md) | Image size, bake-vs-pull, compose notes |
| [dashboard/README.md](dashboard/README.md) | Dashboard setup |
| [sql/README.md](sql/README.md) | Postgres schema and why issue_time × target_time |

## License

Apache-2.0. See [LICENSE](LICENSE).
