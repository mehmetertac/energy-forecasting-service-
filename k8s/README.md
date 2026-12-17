# Kubernetes manifests (kind / interview prep)

Minimal **Deployment**, **Service**, and **HPA** for the FastAPI serve image. The container reads a baked SQLite store at `/app/demo/forecasts.db` (same as Azure Container Apps).

## Local kind smoke

```bash
kind create cluster --name energy-forecast
docker build -t energy-forecasting-service:local .
kind load docker-image energy-forecasting-service:local --name energy-forecast
kubectl apply -k k8s/ --dry-run=client
kubectl kustomize k8s/ | sed 's|ghcr.io/mehmetertac/energy-forecasting-service:latest|energy-forecasting-service:local|' | kubectl apply -f -
kubectl rollout status deployment/energy-forecasting-api
kubectl port-forward svc/energy-forecasting-api 8000:8000
curl -s localhost:8000/health
```

Install [metrics-server](https://github.com/kubernetes-sigs/metrics-server) before the HPA will show targets.

## Interview talking points

- **Readiness** hits `/health`, which returns 503 when the forecast batch is stale (production default). Cloud demos set `DEMO_FORECAST_SNAPSHOT=1` for the fixed 2020 SQLite vintage.
- **Liveness** uses `/schema` so a stale-data 503 does not restart the pod—only removes it from Service endpoints.
- **HPA** scales on CPU; inference is I/O-bound on SQLite, so this is a teaching manifest, not a capacity plan.
- Optional `DATABASE_URL` secret enables `/monitoring`; without it the API still serves `/forecast`.