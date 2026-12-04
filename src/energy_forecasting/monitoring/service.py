"""Monitoring payload for GET /monitoring."""

from __future__ import annotations

from energy_forecasting.api.schema import DailyScorePoint, MonitoringResponse


class MonitoringUnavailable(RuntimeError):
    """Postgres is not configured or not reachable."""


def load_monitoring(days: int = 30) -> MonitoringResponse:
    """Read daily scores and the latest drift report. Raises when the database is absent."""
    try:
        from energy_forecasting.db.engine import get_engine, resolve_database_url

        url = resolve_database_url()
        engine = get_engine(url)
    except Exception as exc:
        raise MonitoringUnavailable("DATABASE_URL is not set or the driver is missing") from exc

    try:
        from energy_forecasting.pipeline.steps import load_monitoring_payload

        payload = load_monitoring_payload(engine, days=days)
    except Exception as exc:
        raise MonitoringUnavailable(str(exc)) from exc
    finally:
        engine.dispose()

    scores = payload["scores"]
    points: list[DailyScorePoint] = []
    if scores is not None and not scores.empty:
        ordered = scores.sort_values("score_date")
        for row in ordered.itertuples(index=False):
            points.append(
                DailyScorePoint(
                    score_date=str(row.score_date)[:10],
                    model_name=str(row.model_name),
                    model_version=str(row.model_version),
                    pinball_q10=None if row.pinball_q10 is None else float(row.pinball_q10),
                    pinball_q50=None if row.pinball_q50 is None else float(row.pinball_q50),
                    pinball_q90=None if row.pinball_q90 is None else float(row.pinball_q90),
                    pi_coverage=None if row.pi_coverage is None else float(row.pi_coverage),
                    n_points=int(row.n_points),
                )
            )

    feature_psi = {
        str(key): float(value)
        for key, value in dict(payload["feature_psi"]).items()
        if value is not None
    }
    prediction = payload["prediction_psi"]
    return MonitoringResponse(
        days=days,
        scores=points,
        feature_psi=feature_psi,
        prediction_psi=None if prediction is None else float(prediction),
        dataset_drift=bool(payload["dataset_drift"]),
        retrain_triggered=bool(payload["retrain_triggered"]),
        retrain_reasons=list(payload["retrain_reasons"]),
        report_path=None if payload["report_path"] is None else str(payload["report_path"]),
    )
