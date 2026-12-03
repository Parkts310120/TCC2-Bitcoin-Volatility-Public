from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import norm


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    h: int = 1,
) -> dict[str, float]:
    """Two-sided asymptotic Diebold-Mariano test from paired loss series."""
    a = np.asarray(loss_a, dtype=float).reshape(-1)
    b = np.asarray(loss_b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("loss_a and loss_b must have the same shape")
    if len(a) < 3:
        raise ValueError("Diebold-Mariano requires at least 3 paired losses")
    if h < 1 or h >= len(a):
        raise ValueError("h must be >=1 and smaller than the sample size")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("loss series must be finite")

    diff = a - b
    mean_diff = float(np.mean(diff))
    centered = diff - mean_diff
    n = len(diff)
    gamma0 = float(np.dot(centered, centered) / n)
    long_run_var = gamma0
    for lag in range(1, h):
        gamma = float(np.dot(centered[:-lag], centered[lag:]) / n)
        long_run_var += 2.0 * gamma

    if long_run_var <= np.finfo(float).eps:
        if np.isclose(mean_diff, 0.0):
            statistic = 0.0
            p_value = 1.0
        else:
            statistic = float(np.sign(mean_diff) * np.inf)
            p_value = 0.0
    else:
        statistic = float(mean_diff / np.sqrt(long_run_var / n))
        p_value = float(2.0 * norm.sf(abs(statistic)))

    return {
        "statistic": statistic,
        "p_value": p_value,
        "mean_loss_diff": mean_diff,
        "n": float(n),
        "h": float(h),
    }


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down family-wise-error correction, returned in original order."""
    p = np.asarray(list(p_values), dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p_values must be finite and in [0, 1]")
    if len(p) == 0:
        return np.array([], dtype=float)

    order = np.argsort(p)
    sorted_p = p[order]
    m = len(p)
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for i, value in enumerate(sorted_p):
        candidate = min(1.0, (m - i) * float(value))
        running_max = max(running_max, candidate)
        adjusted_sorted[i] = running_max

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted
