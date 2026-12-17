# Azure Container Apps (Terraform)

~40-line module: resource group, Log Analytics workspace, Container Apps environment, and one external HTTP app on port **8000**.

## Free tier notes (check Azure pricing on apply day)

- **Container Apps** consumption plan includes a monthly vCPU‑GiB grant on many subscriptions; this stack requests **0.25 vCPU** and **0.5 Gi** with `min_replicas = 0` (scale to zero).
- **Cold start**: first request after idle can take 30–60s; the GitHub deploy workflow retries `/health`.
- **Neon** Postgres (free) backs `GET /monitoring`; `/forecast` uses the baked SQLite file in the image.

## Apply

```bash
cd infra/terraform
export TF_VAR_image="ghcr.io/mehmetertac/energy-forecasting-service:v1.3.0"
export TF_VAR_database_url="postgresql://..."
terraform init
terraform plan
terraform apply
terraform output container_app_url
```

## GitHub Actions deploy

After `terraform apply`, set repository **variables**: `AZURE_RESOURCE_GROUP`, `AZURE_CONTAINER_APP_NAME`, optional `PUBLIC_APP_URL` for smoke tests.

Set **secrets** for OIDC: `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` (federated credential on the Entra app for `repo:OWNER/NAME:ref:refs/tags/v*`).

Pushing a `v*` tag builds the image to GHCR and runs `az containerapp update`.