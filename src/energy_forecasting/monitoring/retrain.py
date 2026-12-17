"""Retrain trigger: coverage streak or PSI, and the GitHub issue it opens."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from energy_forecasting.config import (
    COVERAGE_RETRAIN_DAYS,
    COVERAGE_RETRAIN_THRESHOLD,
    PSI_RETRAIN_THRESHOLD,
)

logger = logging.getLogger(__name__)

RequestFn = Callable[[str, str, str, dict[str, Any] | None], Any]


def evaluate_retrain_rule(
    coverages: Sequence[float | None],
    feature_psi: Mapping[str, float],
    prediction_psi: float | None,
    *,
    coverage_threshold: float = COVERAGE_RETRAIN_THRESHOLD,
    coverage_days: int = COVERAGE_RETRAIN_DAYS,
    psi_threshold: float = PSI_RETRAIN_THRESHOLD,
) -> tuple[bool, list[str]]:
    """Return whether to retrain, and the reasons that fired.

    Coverage uses the last ``coverage_days`` finite scores, in order. A breach is
    every one of those days strictly below ``coverage_threshold``. PSI breaches
    when the largest finite feature PSI, or the prediction PSI, is strictly above
    ``psi_threshold``.
    """
    reasons: list[str] = []
    finite = [float(value) for value in coverages if value is not None and np.isfinite(value)]
    tail = finite[-coverage_days:]
    if len(tail) >= coverage_days and all(value < coverage_threshold for value in tail):
        reasons.append(
            f"P10-P90 coverage below {coverage_threshold:.0%} for {coverage_days} consecutive days "
            f"(latest {tail[-1]:.1%})"
        )

    feature_values = [float(value) for value in feature_psi.values() if np.isfinite(value)]
    if feature_values and max(feature_values) > psi_threshold:
        worst = max(feature_psi, key=lambda key: feature_psi[key] if np.isfinite(feature_psi[key]) else -1.0)
        reasons.append(f"feature PSI {worst}={feature_psi[worst]:.3f} above {psi_threshold:.2f}")

    if prediction_psi is not None and np.isfinite(prediction_psi) and float(prediction_psi) > psi_threshold:
        reasons.append(f"prediction PSI {float(prediction_psi):.3f} above {psi_threshold:.2f}")

    return bool(reasons), reasons


def _default_request(method: str, url: str, token: str, payload: dict[str, Any] | None) -> Any:
    import urllib.request

    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def open_retrain_issue(
    reasons: Sequence[str],
    *,
    dry_run: bool | None = None,
    repo: str | None = None,
    token: str | None = None,
    request_fn: RequestFn | None = None,
) -> str | None:
    """Open a ``retrain-trigger`` issue, or return the existing open issue's URL.

    Without a token and repository this logs the reasons and returns None, which
    is the local and CI-without-secret behaviour.
    """
    token = token if token is not None else os.environ.get("GITHUB_TOKEN")
    repo = repo if repo is not None else os.environ.get("GITHUB_REPOSITORY")
    if dry_run is None:
        dry_run = not token or not repo
    body = (
        "Automatic retrain trigger from the daily forecast loop.\n\n"
        + "\n".join(f"- {reason}" for reason in reasons)
        + "\n\nRetrain and register:\n\n```\npython scripts/train_lgbm.py --train-until <date>\n```\n"
    )
    if dry_run:
        logger.info("retrain issue (dry-run) repo=%s reasons=%s", repo, list(reasons))
        return None

    assert token is not None and repo is not None
    call = request_fn or _default_request
    label_url = f"https://api.github.com/repos/{repo}/labels"
    try:
        call("POST", label_url, token, {"name": "retrain-trigger", "color": "b60205"})
    except Exception:
        logger.info("retrain-trigger label already exists or could not be created")

    issues_url = f"https://api.github.com/repos/{repo}/issues?state=open&labels=retrain-trigger"
    existing = call("GET", issues_url, token, None)
    if existing:
        return str(existing[0].get("html_url") or existing[0].get("url"))

    created = call(
        "POST",
        f"https://api.github.com/repos/{repo}/issues",
        token,
        {"title": "Retrain trigger: coverage or drift breach", "body": body, "labels": ["retrain-trigger"]},
    )
    return str(created.get("html_url") or created.get("url"))
