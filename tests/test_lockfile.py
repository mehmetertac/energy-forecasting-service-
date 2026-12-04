"""Contract checks for reproducible dependency pins (no network)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
LOCK = ROOT / "requirements-dev.lock"


def _pyproject_text() -> str:
    return PYPROJECT.read_text(encoding="utf-8")


def test_requires_python_pin() -> None:
    text = _pyproject_text()
    assert 'requires-python = ">=3.11,<3.13"' in text


def test_requirements_dev_lock_has_hashes() -> None:
    body = LOCK.read_text(encoding="utf-8")
    assert "--hash=sha256:" in body
    assert not re.search(r"^energy-forecasting-service==", body, flags=re.MULTILINE)


def test_gunicorn_excluded_on_windows() -> None:
    body = LOCK.read_text(encoding="utf-8")
    assert re.search(r"^gunicorn==.*;\s*sys_platform != 'win32'", body, flags=re.MULTILINE)