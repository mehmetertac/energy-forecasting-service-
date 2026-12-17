"""Streamlit dashboard — P50 line with P10–P90 band, plus the monitoring panel."""

from __future__ import annotations

import altair as alt
import httpx
import pandas as pd
import streamlit as st
from client import (
    api_url,
    fetch_forecast,
    fetch_health,
    fetch_metrics,
    fetch_monitoring,
    fetch_plants,
    filter_latest_origin,
)


def _fmt(value: float | None, *, pct: bool = False) -> str:
    if value is None:
        return "—"
    if pct:
        return f"{value:.1%}"
    return f"{value:.3f}"


def _api_error_message(exc: httpx.HTTPStatusError) -> str:
    try:
        body = exc.response.json()
        detail = body.get("detail")
        if isinstance(detail, dict) and detail.get("message"):
            return str(detail["message"])
        if isinstance(detail, str):
            return detail
    except Exception:
        pass
    return exc.response.text


def _render_forecast() -> None:
    with st.sidebar:
        st.subheader("Controls")
        try:
            plants = fetch_plants()
        except httpx.HTTPError as exc:
            st.error(f"Failed to load plants: {exc}")
            return

        if not plants:
            st.warning("No plants in the production forecast cache.")
            return

        plant_id = st.selectbox("Site", plants)
        horizon = st.slider("Forecast horizon (hours)", min_value=1, max_value=24, value=24)

    try:
        payload = fetch_forecast(plant_id=plant_id, horizon=horizon)
    except httpx.HTTPStatusError as exc:
        message = _api_error_message(exc)
        if exc.response.status_code == 404:
            st.error(f"No cached forecasts for {plant_id!r}: {message}")
        elif exc.response.status_code == 503:
            st.error(f"Forecast store unavailable: {message}")
        else:
            st.error(f"Forecast request failed: {message}")
        return
    except httpx.HTTPError as exc:
        st.error(f"Forecast request failed: {exc}")
        return

    chart_df = filter_latest_origin(payload["forecasts"], horizon=horizon)
    if chart_df.empty:
        st.warning("No forecast rows for the selected horizon.")
        return

    metrics_cols = st.columns(5)
    metrics_cols[0].metric("Model", payload.get("model_name", "—"))
    metrics_cols[1].metric("Version", payload.get("model_version", "—"))
    metrics_cols[2].metric("Stage", payload.get("model_stage", "—"))

    try:
        run_metrics = fetch_metrics()
        metrics_cols[3].metric("Pinball q50", _fmt(run_metrics.get("pinball_q50")))
        metrics_cols[4].metric("PI coverage", _fmt(run_metrics.get("pi_coverage"), pct=True))
    except httpx.HTTPError:
        metrics_cols[3].metric("Pinball q50", "—")
        metrics_cols[4].metric("PI coverage", "—")

    st.subheader(f"{plant_id} — latest origin, h=1…{horizon}")

    base = alt.Chart(chart_df).encode(x=alt.X("timestamp:T", title="Target hour (UTC)"))
    band = base.mark_area(opacity=0.25, color="#4C78A8").encode(
        y=alt.Y("pred_q10:Q", title="MW"),
        y2="pred_q90:Q",
    )
    p50 = base.mark_line(color="#4C78A8", strokeWidth=2).encode(y="pred_q50:Q")
    layers: list[alt.Chart] = [band, p50]
    if "actual" in chart_df.columns and chart_df["actual"].notna().any():
        layers.append(base.mark_line(color="black", strokeWidth=1.5).encode(y="actual:Q"))

    chart = alt.layer(*layers).resolve_scale(y="shared").properties(height=400)
    st.altair_chart(chart, use_container_width=True)
    with st.expander("Raw forecast rows"):
        st.dataframe(chart_df, use_container_width=True)


def _render_monitoring() -> None:
    """Rolling coverage, pinball, feature PSI, and the retrain-rule badge."""
    try:
        report = fetch_monitoring(days=30)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 503:
            st.info("Monitoring database is not configured. Set DATABASE_URL and install the db extra.")
            return
        st.error(f"Monitoring request failed: {exc}")
        return
    except httpx.HTTPError as exc:
        st.error(f"Monitoring request failed: {exc}")
        return

    if report.get("retrain_triggered"):
        st.error("Retrain triggered: " + "; ".join(report.get("retrain_reasons") or []))
    else:
        st.success("Retrain rule is quiet.")

    scores = pd.DataFrame(report.get("scores") or [])
    if scores.empty:
        st.info("No daily scores yet. The pipeline writes one row per scored issue day.")
    else:
        scores["score_date"] = pd.to_datetime(scores["score_date"])
        coverage = (
            alt.Chart(scores)
            .mark_line(point=True)
            .encode(
                x=alt.X("score_date:T", title="Issue date"),
                y=alt.Y("pi_coverage:Q", title="P10–P90 coverage"),
            )
        )
        threshold = (
            alt.Chart(pd.DataFrame({"y": [0.8]}))
            .mark_rule(strokeDash=[6, 4], color="#E45756")
            .encode(y="y:Q")
        )
        st.subheader("Rolling coverage")
        st.altair_chart((coverage + threshold).properties(height=240), use_container_width=True)

        pinball = scores.melt(
            id_vars=["score_date"],
            value_vars=["pinball_q10", "pinball_q50", "pinball_q90"],
            var_name="quantile",
            value_name="pinball",
        )
        st.subheader("Rolling pinball")
        st.altair_chart(
            alt.Chart(pinball)
            .mark_line(point=True)
            .encode(x="score_date:T", y=alt.Y("pinball:Q", title="Pinball"), color="quantile:N")
            .properties(height=240),
            use_container_width=True,
        )

    feature_psi = report.get("feature_psi") or {}
    if feature_psi:
        psi_frame = pd.DataFrame({"feature": list(feature_psi), "psi": list(feature_psi.values())})
        bars = alt.Chart(psi_frame).mark_bar().encode(
            x=alt.X("psi:Q", title="PSI"),
            y=alt.Y("feature:N", sort="-x"),
        )
        psi_line = (
            alt.Chart(pd.DataFrame({"x": [0.2]}))
            .mark_rule(strokeDash=[6, 4], color="#E45756")
            .encode(x="x:Q")
        )
        st.subheader("Feature drift")
        st.altair_chart((bars + psi_line).properties(height=280), use_container_width=True)

    prediction_psi = report.get("prediction_psi")
    st.caption(
        f"Prediction PSI: {prediction_psi if prediction_psi is not None else '—'}"
        f" · dataset drift: {report.get('dataset_drift')}"
        f" · report: {report.get('report_path') or '—'}"
    )


st.set_page_config(page_title="Solar forecast dashboard", layout="wide")
st.title("Solar forecast dashboard")
st.caption(f"API: `{api_url()}`")

try:
    health = fetch_health()
except httpx.HTTPError as exc:
    st.error(f"Cannot reach API at {api_url()}: {exc}")
    st.stop()

if health.get("status") != "ok":
    st.warning(f"API unhealthy: {health.get('detail', 'unknown error')}")
    st.stop()

tab_forecast, tab_monitoring = st.tabs(["Forecast", "Monitoring"])
with tab_forecast:
    _render_forecast()
with tab_monitoring:
    _render_monitoring()
