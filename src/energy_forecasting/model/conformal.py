"""Stateless day-ahead interval post-processing: raw, CQR, or ACI.

Calibration scores always come from raw LightGBM vintages. ACI alpha is replayed
from the last ``cal_days`` realised days so a re-run of the same date is
idempotent. Night / zero rows (``pred_q90 == 0``) pass through unchanged.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

VALID_METHODS = ("raw", "cqr", "aci")
ALPHA_80 = 0.20


def cqr_scores(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(lo, dtype=float) - y, np.asarray(y, dtype=float) - np.asarray(hi, dtype=float))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return 0.0
    alpha_c = float(np.clip(alpha, 1e-6, 1.0 - 1e-6))
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha_c)) / n)
    return float(np.quantile(s, level, method="higher"))


def _night_mask(frame: pd.DataFrame) -> np.ndarray:
    return frame["pred_q90"].to_numpy(dtype=float) <= 0.0


def _clip_order(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["pred_q10"] = np.clip(out["pred_q10"].to_numpy(dtype=float), 0.0, None)
    out["pred_q50"] = np.clip(out["pred_q50"].to_numpy(dtype=float), 0.0, None)
    out["pred_q90"] = np.clip(out["pred_q90"].to_numpy(dtype=float), 0.0, None)
    stacked = np.vstack(
        [
            out["pred_q10"].to_numpy(dtype=float),
            out["pred_q50"].to_numpy(dtype=float),
            out["pred_q90"].to_numpy(dtype=float),
        ]
    )
    stacked = np.sort(stacked, axis=0)
    out["pred_q10"] = stacked[0]
    out["pred_q50"] = stacked[1]
    out["pred_q90"] = stacked[2]
    return out


def _join_history(history_wide: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    if history_wide.empty or actuals.empty:
        return pd.DataFrame()
    hist = history_wide.copy()
    act = actuals.copy()
    hist["target_time"] = pd.to_datetime(hist["target_time"], utc=True)
    if "timestamp" in act.columns:
        act = act.rename(columns={"timestamp": "target_time"})
    act["target_time"] = pd.to_datetime(act["target_time"], utc=True)
    merged = hist.merge(
        act[["plant_id", "target_time", "power_mw"]],
        on=["plant_id", "target_time"],
        how="inner",
    )
    return merged.dropna(subset=["power_mw", "pred_q10", "pred_q90"])


def _active_scores(joined: pd.DataFrame) -> np.ndarray:
    night = _night_mask(joined)
    scores = cqr_scores(
        joined["pred_q10"].to_numpy(dtype=float),
        joined["pred_q90"].to_numpy(dtype=float),
        joined["power_mw"].to_numpy(dtype=float),
    )
    return scores[~night]


def _widen(frame: pd.DataFrame, q: float) -> pd.DataFrame:
    out = frame.copy()
    night = _night_mask(out)
    lo = out["pred_q10"].to_numpy(dtype=float) - q
    hi = out["pred_q90"].to_numpy(dtype=float) + q
    out["pred_q10"] = np.where(night, out["pred_q10"], lo)
    out["pred_q90"] = np.where(night, out["pred_q90"], hi)
    return _clip_order(out)


def _replay_aci_alpha(
    history_wide: pd.DataFrame,
    actuals: pd.DataFrame,
    *,
    gamma: float,
    window: int,
) -> tuple[float, np.ndarray]:
    """Replay ACI across realised days. Returns (alpha_today, rolling scores)."""
    joined = _join_history(history_wide, actuals)
    scores: deque[float] = deque(maxlen=window)
    alpha_t = ALPHA_80
    if joined.empty:
        return alpha_t, np.asarray([], dtype=float)

    joined = joined.sort_values(["target_time", "plant_id"])
    joined["issue_day"] = pd.to_datetime(joined["target_time"], utc=True).dt.floor("D")
    for _, day in joined.groupby("issue_day", sort=True):
        active = day.loc[~_night_mask(day)]
        if active.empty:
            continue
        q = conformal_quantile(np.asarray(scores, dtype=float), alpha_t)
        lo = active["pred_q10"].to_numpy(dtype=float) - q
        hi = active["pred_q90"].to_numpy(dtype=float) + q
        y = active["power_mw"].to_numpy(dtype=float)
        err = 1.0 - float(np.mean((y >= lo) & (y <= hi)))
        for score in _active_scores(day):
            if np.isfinite(score):
                scores.append(float(score))
        alpha_t = float(np.clip(alpha_t + gamma * (ALPHA_80 - err), 1e-4, 1.0 - 1e-4))
    return alpha_t, np.asarray(scores, dtype=float)


def apply_interval_method(
    wide: pd.DataFrame,
    history_wide: pd.DataFrame,
    actuals: pd.DataFrame,
    *,
    method: str = "raw",
    gamma: float = 0.005,
    cal_days: int = 21,
) -> pd.DataFrame:
    """Return a copy of ``wide`` with P10/P90 adjusted by ``method``.

    ``history_wide`` must contain raw (unadjusted) vintages. ``actuals`` needs
    ``plant_id``, ``timestamp`` or ``target_time``, and ``power_mw``.
    """
    key = method.strip().lower()
    if key not in VALID_METHODS:
        msg = f"interval method must be one of {VALID_METHODS}, got {method!r}"
        raise ValueError(msg)
    if key == "raw" or wide.empty:
        return wide.copy()

    hist = history_wide.copy()
    if not hist.empty and "target_time" in hist.columns:
        cutoff = pd.to_datetime(hist["target_time"], utc=True).max() - pd.Timedelta(days=cal_days)
        hist = hist[pd.to_datetime(hist["target_time"], utc=True) >= cutoff]

    joined = _join_history(hist, actuals)
    window = max(cal_days, 1) * 24 * max(int(wide["plant_id"].nunique()), 1)

    if key == "cqr":
        scores = _active_scores(joined) if not joined.empty else np.asarray([], dtype=float)
        q = conformal_quantile(scores, ALPHA_80)
        return _widen(wide, q)

    alpha_today, scores = _replay_aci_alpha(hist, actuals, gamma=gamma, window=window)
    q = conformal_quantile(scores, alpha_today)
    return _widen(wide, q)


def published_model_name(base_name: str, method: str) -> str:
    """Sibling registry name for adjusted bands. Raw keeps ``base_name``."""
    key = method.strip().lower()
    if key == "raw":
        return base_name
    return f"{base_name}+{key}"
