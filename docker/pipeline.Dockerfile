# Daily replay image: Postgres client, LightGBM, Prefect. No torch.
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ src/
COPY sql/ sql/
COPY scripts/ scripts/

RUN pip install --no-cache-dir ".[db,pipeline]"

CMD ["python", "scripts/run_pipeline.py", "--help"]
