# Month 4 reflection — Cloud and Databricks

## What became real

- **Container image** unchanged in spirit: multi-stage FastAPI serve build, now with `docker/demo-store/forecasts.db` for offline cloud/k8s demos.
- **Azure path**: GHCR push on `v*` tags, Terraform module for Container Apps, deploy workflow with optional smoke against `PUBLIC_APP_URL`.
- **Kubernetes**: `k8s/` Deployment, Service, HPA; CI dry-run and kind rollout.
- **Databricks notebooks**: UC Delta load, LightGBM pyfunc + UC registry, batch inference table, monitor API with PSI fallback.
- **Weather ablation**: `feature_columns_for_set` + `scripts/ablation_weather.py` for the publish article.

## What is still demo

- Cloud `/forecast` serves a **fixed 2020 snapshot**, not live MLflow batch refresh (`FORECAST_MAX_AGE_HOURS=8760`).
- Postgres pipeline still replays **historical OPSD**; Neon is monitoring-only unless you wire nightly ingest.
- Databricks screenshots and monitor UI depend on **your** Free Edition run; TFT smoke is optional when torch is unavailable.
- Scale-to-zero cold starts may require a **recorded demo** instead of a always-on URL.

## Interview questions I could not answer yet

*(Update after Azure / Neon / Databricks are live — blocked locally on 2026-12-17.)*

- Exact **Container Apps free grant** remaining on my subscription after load tests — **not run** (`az` CLI not installed on dev machine; Terraform 1.15.7 present).
- Whether **Lakehouse Monitoring** activated on Free Edition or only PSI fallback — **not run** (Databricks notebooks committed; no workspace screenshots yet).
- SLO for **cold start** vs **min_replicas=1** on a personal subscription — need one week of `PUBLIC_APP_URL` smoke logs from deploy workflow.
- **Private GHCR** pull on Container Apps — would use ACR + managed identity; demo uses public GHCR to avoid pull secrets.
- **Batch Delta** vs **Model Serving** for sub-hourly solar — would default to Delta batch until latency SLO under 15 minutes and serving quota exists.

## Repo follow-ups completed in git

- v1.3.0 commit: cloud deploy workflow, Terraform, k8s, Databricks sources, ablation, articles.
- Push `main` + tags `v1.2.0` (production loop) and `v1.3.0` (cloud month).
- See [infra/GITHUB_SETUP.md](infra/GITHUB_SETUP.md) for secrets/variables still required on GitHub and Azure.