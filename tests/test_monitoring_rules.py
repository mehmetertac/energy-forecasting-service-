"""PSI on known samples, and the coverage / PSI retrain rule."""

from __future__ import annotations

import numpy as np

from energy_forecasting.monitoring.drift import psi
from energy_forecasting.monitoring.retrain import evaluate_retrain_rule, open_retrain_issue


def test_psi_is_near_zero_for_the_same_sample_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    reference = rng.normal(0.0, 1.0, size=2000)
    same = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(3.0, 1.0, size=2000)
    assert psi(reference, same) < 0.1
    assert psi(reference, shifted) > 0.2


def test_psi_is_nan_when_the_sample_is_short():
    assert np.isnan(psi(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0, 4.0])))


def test_retrain_rule_needs_seven_low_coverage_days():
    low = [0.5] * 6
    fired, _reasons = evaluate_retrain_rule(low, {}, None)
    assert fired is False

    fired, reasons = evaluate_retrain_rule([0.5] * 7, {}, None)
    assert fired is True
    assert reasons

    fired, _reasons = evaluate_retrain_rule([0.5] * 6 + [0.85], {}, None)
    assert fired is False


def test_retrain_rule_psi_is_strictly_above_the_threshold():
    fired, _reasons = evaluate_retrain_rule([], {"ghi_wm2": 0.2}, 0.2)
    assert fired is False
    fired, reasons = evaluate_retrain_rule([], {"ghi_wm2": 0.21}, None)
    assert fired is True
    assert "ghi_wm2" in reasons[0]
    fired, reasons = evaluate_retrain_rule([], {}, 0.21)
    assert fired is True
    assert "prediction PSI" in reasons[0]


def test_open_retrain_issue_reuses_an_open_issue():
    calls: list[tuple[str, str]] = []

    def request_fn(method: str, url: str, token: str, payload):
        calls.append((method, url))
        if method == "POST" and url.endswith("/labels"):
            return {"name": "retrain-trigger"}
        if method == "GET":
            return [{"html_url": "https://github.com/example/repo/issues/7"}]
        raise AssertionError("should not create a second issue")

    url = open_retrain_issue(
        ["coverage below 80%"],
        dry_run=False,
        repo="example/repo",
        token="token",
        request_fn=request_fn,
    )
    assert url.endswith("/issues/7")
    assert [method for method, _url in calls].count("POST") == 1
    assert not any(url.endswith("/issues") and method == "POST" for method, url in calls)


def test_open_retrain_issue_dry_run_without_a_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    assert open_retrain_issue(["coverage"]) is None
