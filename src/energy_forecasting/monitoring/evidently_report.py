"""Evidently HTML report, with a plain HTML fallback when the library cannot run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    path: Path,
    summary: dict[str, object],
) -> None:
    """Write an Evidently data-drift report, or a short HTML summary if that fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        report.save_html(str(path))
    except Exception as exc:
        body = f"{summary}\n\nEvidently fallback: {exc}"
        path.write_text(f"<html><body><pre>{body}</pre></body></html>", encoding="utf-8")
