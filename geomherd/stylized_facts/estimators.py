
import numpy as np


def tail_index_hill(x, tail_frac: float = 0.05) -> float:
    """Hill estimator of the tail index on absolute returns."""
    a = np.sort(np.abs(np.asarray(x, dtype=float)))
    a = a[np.isfinite(a) & (a > 0)]
    k = max(int(tail_frac * a.size), 10)
    if a.size <= k:
        return float("nan")
    top = a[-k:]
    return float(1.0 / np.mean(np.log(top / top[0] + 1e-300)))


def volatility_acf_slope(x, max_lag: int = 50) -> float:
    """Log-log slope of the absolute-return autocorrelation (long memory)."""
    v = np.abs(np.asarray(x, dtype=float))
    v = v[np.isfinite(v)]
    v = v - v.mean()
    if v.size < max_lag * 3:
        return float("nan")
    d = float(v @ v)
    if d <= 0:
        return float("nan")
    lags = np.arange(1, max_lag + 1)
    ac = np.array([float(v[:-L] @ v[L:]) / d for L in lags])
    m = ac > 0
    if m.sum() < 5:
        return float("nan")
    return float(np.polyfit(np.log(lags[m]), np.log(ac[m]), 1)[0])


def kurtosis_excess(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 4:
        return float("nan")
    s = a.std()
    return float(np.mean(((a - a.mean()) / (s if s > 0 else 1)) ** 4) - 3.0)


__all__ = ["tail_index_hill", "volatility_acf_slope", "kurtosis_excess"]



