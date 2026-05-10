"""Tail-index estimators for return series."""

from __future__ import annotations

import numpy as np
from scipy import stats


def hill_estimator(data: np.ndarray, tail_fraction: float = 0.05) -> float:
    x = np.sort(data)[::-1]
    k = max(int(len(x) * tail_fraction), 10)
    k = min(k, len(x) - 1)
    if k < 5:
        return float("nan")
    x_tail = x[:k]
    x_threshold = x[k]
    if x_threshold <= 0:
        return float("nan")
    log_ratios = np.log(x_tail / x_threshold)
    log_ratios = log_ratios[log_ratios > 0]
    if len(log_ratios) < 5:
        return float("nan")
    return float(len(log_ratios) / np.sum(log_ratios))


def fat_tail_exponent(returns: np.ndarray, tail_fraction: float = 0.05) -> dict[str, float]:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    out: dict[str, float] = {
        "kurtosis": float(stats.kurtosis(r, fisher=True)) if len(r) > 3 else float("nan"),
        "skewness": float(stats.skew(r)) if len(r) > 3 else float("nan"),
    }
    r_pos = r[r > 0]
    out["alpha_pos"] = hill_estimator(r_pos, tail_fraction) if len(r_pos) > 20 else float("nan")
    r_neg = -r[r < 0]
    out["alpha_neg"] = hill_estimator(r_neg, tail_fraction) if len(r_neg) > 20 else float("nan")
    r_abs = np.abs(r)
    out["alpha_abs"] = hill_estimator(r_abs, tail_fraction) if len(r_abs) > 20 else float("nan")
    return out
