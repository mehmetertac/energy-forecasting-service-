# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.4.0] - 2026-12-20

### Added

- Interval post-processor (`raw`, `cqr`, `aci`) applied after LightGBM predict in the daily pipeline and backtest.
- CLI flags `--interval-method` and `--aci-gamma`. Default method remains `raw`. ACI default γ is 0.05 from the OPSD solar walk.
- Raw vintages stay on `lgbm-solar-quantile`; adjusted bands are stored on `lgbm-solar-quantile+cqr` or `+aci`.

## [1.3.0] - 2026-12-16

### Added

- Baked demo SQLite store (`docker/demo-store/`, `scripts/export_demo_store.py`, `energy_forecasting.serving.demo_export`) for cloud and k8s; `DEMO_FORECAST_SNAPSHOT=1` disables staleness on the fixed vintage.
- Azure Container Apps Terraform module (`infra/terraform/`) and tag-triggered deploy workflow (GHCR + OIDC `az containerapp update`).
- `k8s/` manifests (Deployment, Service, HPA) with CI kind dry-run and rollout.
- Databricks source notebooks (`databricks/`), `LGBMQuantileModel` pyfunc wrapper, and [docs/databricks.md](docs/databricks.md).
- Weather ablation (`feature_columns_for_set`, `scripts/ablation_weather.py`, `pipeline/ablation.py`, `pipeline/supervised.py`).
- Articles and [MONTH_4_REFLECTION.md](MONTH_4_REFLECTION.md).

### Fixed

- Duplicate `_default_get_monitoring` definition in the FastAPI app.

## [1.2.0] - 2026-12-03

### Added

- Postgres time-series schema (`series`, `observations`, `forecasts` with `issue_time` × `target_time` and quantile rows, `model_versions`, `backtest_runs`) plus an optional TimescaleDB hypertable step.
- Analytical queries for coverage by horizon, pinball by month, and the latest forecast per series.
- Ingest script, LightGBM quantile model registered in the database, and a Prefect daily replay flow (`fetch_actuals` → `build_features` → forecast → `write_forecasts` → `score_yesterday` → `drift_report`).
- GitHub Actions schedule (05:00 UTC) that advances a replay cursor against `DATABASE_URL`.
- Evidently drift report, PSI, and a retrain rule (coverage below 80% for 7 days, or PSI above 0.20) that opens a `retrain-trigger` issue.
- `GET /monitoring` and a Monitoring tab on the Streamlit dashboard.
- `scripts/backtest.py`: replay any window with any registered model version.
- Universal hashed `requirements-dev.lock` for `[dev,serve]` and a CI `repro` job (Python 3.11 and 3.12, Windows and Ubuntu).

### Changed

- `requires-python` widened to `>=3.11,<3.13`.

## [1.0.1] - 2026-11-05

### Added

- Portfolio polish: API reference, changelog, release notes, dashboard media refresh.

### Fixed

- Documented Docker compose startup fix from v1.0.0 tag (merge #4 on `main`).

## [1.0.0] - 2026-09-25

### Added

- Recruiter-facing README: architecture diagram, dashboard GIF, three-command Docker quickstart, dispatch narrative.
- Streamlit dashboard with P50 and P10–P90 band, pinball/coverage panel.
- FastAPI batch inference: `GET /health`, `GET /plants`, `GET /metrics`, `POST /forecast`, structured errors and `X-Request-ID`.
- SQLite forecast store and scheduled `daily_forecast.py` publish from MLflow Production pyfunc.
- Multi-stage Docker serve image and compose stack (MLflow → batch → API → dashboard).
- GitHub Actions CI: ruff, pytest (no torch), Docker build.

### Changed

- README rewritten as product page; public write-up in `docs/linkedin.md`.

## [0.3.0] - 2026-09-24

### Added

- Batch publish pipeline, SQLite serving store, plants/metrics API endpoints.
- Streamlit dashboard (initial).

## [0.2.0] - 2026-09-23

### Added

- CI workflow, expanded API test contract, Dockerized serve stack with runtime MLflow model loading.

## [0.1.0] - 2026-09-19

### Added

- Service repo scaffold: Week 5 TFT port, MLflow tracking, registry-backed serving, FastAPI batch API.

[Unreleased]: https://github.com/mehmetertac/energy-forecasting-service-/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/mehmetertac/energy-forecasting-service-/compare/v1.0.1...v1.2.0
[1.0.1]: https://github.com/mehmetertac/energy-forecasting-service-/releases/tag/v1.0.1
[1.0.0]: https://github.com/mehmetertac/energy-forecasting-service-/releases/tag/v1.0.0
[0.3.0]: https://github.com/mehmetertac/energy-forecasting-service-/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mehmetertac/energy-forecasting-service-/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mehmetertac/energy-forecasting-service-/releases/tag/v0.1.0
