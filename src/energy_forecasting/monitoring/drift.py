"""Population stability index on quantile bins of a reference sample."""

from __future__ import annotations

import numpy as np


def psi(expected: np.ndarray, actual: np.ndarray, *, n_bins: int = 10) -> float:
    """PSI of ``actual`` against bins taken from ``expected``. NaN when either sample is short."""
    reference = np.asarray(expected, dtype=float)
    current = np.asarray(actual, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size < n_bins or current.size < 5:
        return float("nan")

    breaks = np.quantile(reference, np.linspace(0.0, 1.0, n_bins + 1))
    breaks = np.unique(breaks)
    if breaks.size < 3:
        return float("nan")
    breaks[0] = -np.inf
    breaks[-1] = np.inf

    reference_counts = np.histogram(reference, bins=breaks)[0].astype(float)
    current_counts = np.histogram(current, bins=breaks)[0].astype(float)
    reference_share = np.clip(reference_counts / reference_counts.sum(), 1e-6, None)
    current_share = np.clip(current_counts / current_counts.sum(), 1e-6, None)
    return float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))
