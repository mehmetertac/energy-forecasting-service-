# GitHub + Azure follow-up checklist

Run after pushing tag `v1.3.0`.

## Repository secrets

| Secret | Purpose |
|--------|---------|
| `DATABASE_URL` | Neon Postgres for `daily-pipeline.yml` and cloud `/monitoring` |
| `AZURE_CLIENT_ID` | OIDC app registration client id |
| `AZURE_TENANT_ID` | Entra tenant |
| `AZURE_SUBSCRIPTION_ID` | Azure subscription |

## Repository variables

| Variable | Example |
|----------|---------|
| `AZURE_RESOURCE_GROUP` | `energy-forecast-rg` |
| `AZURE_CONTAINER_APP_NAME` | `energy-forecast-api` |
| `PUBLIC_APP_URL` | `https://energy-forecast-api.<region>.azurecontainerapps.io` |

## Entra federated credential

Subject: `repo:mehmetertac/energy-forecasting-service-:ref:refs/tags/v*`

## First deploy

```bash
cd infra/terraform
export TF_VAR_image="ghcr.io/mehmetertac/energy-forecasting-service:v1.3.0"
export TF_VAR_database_url="postgresql://..."
terraform init && terraform apply
terraform output container_app_url
```

Set `PUBLIC_APP_URL` to that output, then push tag or re-run the **deploy** workflow.

## Neon bootstrap (monitoring + ablation)

```powershell
python scripts/ingest.py --end 2019-12-31
python scripts/train_lgbm.py --train-until 2019-12-31
python scripts/ablation_weather.py --train-until 2019-12-31
python scripts/run_pipeline.py --date 2020-01-01
```