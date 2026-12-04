-- Time-series store for the production loop.
-- Plain PostgreSQL 15+ (UNIQUE NULLS NOT DISTINCT). TimescaleDB is optional:
-- see 002_timescale.sql. Design notes: sql/README.md.

CREATE TABLE IF NOT EXISTS series (
    series_id BIGSERIAL PRIMARY KEY,
    plant_id TEXT NOT NULL,
    variable TEXT NOT NULL,
    unit TEXT NOT NULL,
    capacity_mw DOUBLE PRECISION,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    UNIQUE (plant_id, variable)
);

-- One row per measurement. Hypertable candidate on obs_time.
CREATE TABLE IF NOT EXISTS observations (
    series_id BIGINT NOT NULL REFERENCES series (series_id),
    obs_time TIMESTAMPTZ NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (series_id, obs_time)
);

CREATE INDEX IF NOT EXISTS idx_observations_time ON observations (obs_time);

-- Registered forecasters. LightGBM stores the booster text in artifact so a
-- backtest does not need the MLflow artifact store. TFT stores a checkpoint path.
CREATE TABLE IF NOT EXISTS model_versions (
    model_version_id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    family TEXT NOT NULL CHECK (family IN ('lightgbm', 'tft')),
    stage TEXT NOT NULL,
    trained_from TIMESTAMPTZ,
    trained_until TIMESTAMPTZ,
    params JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    artifact BYTEA,
    artifact_uri TEXT,
    mlflow_run_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (name, version)
);

CREATE TABLE IF NOT EXISTS backtest_runs (
    backtest_run_id BIGSERIAL PRIMARY KEY,
    model_version_id BIGINT NOT NULL REFERENCES model_versions (model_version_id),
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL,
    metrics JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Quantiles are rows, not columns. issue_time x target_time is the bitemporal key.
-- backtest_run_id IS NULL marks a live pipeline forecast; a backtest tags its rows.
-- horizon_h is derived so callers cannot store a horizon that disagrees with the times.
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id BIGSERIAL,
    model_version_id BIGINT NOT NULL REFERENCES model_versions (model_version_id),
    series_id BIGINT NOT NULL REFERENCES series (series_id),
    issue_time TIMESTAMPTZ NOT NULL,
    target_time TIMESTAMPTZ NOT NULL,
    quantile NUMERIC(4, 3) NOT NULL CHECK (quantile > 0 AND quantile < 1),
    value DOUBLE PRECISION NOT NULL,
    horizon_h INTEGER GENERATED ALWAYS AS (
        (EXTRACT(EPOCH FROM (target_time - issue_time)) / 3600)::integer
    ) STORED,
    backtest_run_id BIGINT REFERENCES backtest_runs (backtest_run_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE NULLS NOT DISTINCT (
        model_version_id, series_id, issue_time, target_time, quantile, backtest_run_id
    )
);

CREATE INDEX IF NOT EXISTS idx_forecasts_series_target
    ON forecasts (series_id, target_time);
CREATE INDEX IF NOT EXISTS idx_forecasts_issue
    ON forecasts (model_version_id, issue_time);

-- Replay cursor. One row per as-of date; re-runs overwrite the same key.
CREATE TABLE IF NOT EXISTS pipeline_runs (
    as_of DATE PRIMARY KEY,
    status TEXT NOT NULL,
    steps JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
);

-- Realised score of the forecasts issued on score_date, once actuals exist.
CREATE TABLE IF NOT EXISTS daily_scores (
    score_date DATE NOT NULL,
    model_version_id BIGINT NOT NULL REFERENCES model_versions (model_version_id),
    pinball_q10 DOUBLE PRECISION,
    pinball_q50 DOUBLE PRECISION,
    pinball_q90 DOUBLE PRECISION,
    pi_coverage DOUBLE PRECISION,
    n_points INTEGER NOT NULL,
    PRIMARY KEY (score_date, model_version_id)
);

CREATE TABLE IF NOT EXISTS drift_reports (
    report_date DATE PRIMARY KEY,
    feature_psi JSONB NOT NULL,
    prediction_psi DOUBLE PRECISION,
    dataset_drift BOOLEAN NOT NULL,
    report_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
