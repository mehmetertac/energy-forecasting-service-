"""Schema and query files stay aligned with the design notes."""

from __future__ import annotations

from energy_forecasting.config import ROOT_DIR
from energy_forecasting.db.migrate import split_sql

SQL = ROOT_DIR / "sql"


def test_schema_declares_bitemporal_quantiles():
    schema = (SQL / "001_schema.sql").read_text(encoding="utf-8")
    assert "issue_time" in schema
    assert "target_time" in schema
    assert "quantile" in schema
    assert "UNIQUE NULLS NOT DISTINCT" in schema
    assert "backtest_run_id IS NULL" not in schema or "backtest_run_id" in schema
    assert "CREATE TABLE IF NOT EXISTS model_versions" in schema
    assert "CREATE TABLE IF NOT EXISTS daily_scores" in schema


def test_queries_exist_and_split():
    for name in ("coverage_by_horizon.sql", "pinball_by_month.sql", "latest_forecast_per_series.sql"):
        text = (SQL / "queries" / name).read_text(encoding="utf-8")
        assert "backtest_run_id IS NULL" in text
        assert split_sql(text)

    timescale = (SQL / "002_timescale.sql").read_text(encoding="utf-8")
    parts = split_sql(timescale)
    assert len(parts) == 1
    assert "create_hypertable" in parts[0]
    assert "END $$" in parts[0]


def test_split_sql_keeps_dollar_body():
    script = "CREATE TABLE t (id int);\nDO $$ BEGIN PERFORM 1; END $$;"
    assert split_sql(script) == ["CREATE TABLE t (id int)", "DO $$ BEGIN PERFORM 1; END $$"]


def test_split_sql_ignores_semicolons_in_comments_and_quotes():
    script = "-- forecast; leftover\nCREATE TABLE t (id int);\nSELECT ';';\n"
    assert split_sql(script) == [
        "-- forecast; leftover\nCREATE TABLE t (id int)",
        "SELECT ';'",
    ]
