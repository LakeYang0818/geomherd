"""Volatility-clustering ACF and power-law fit."""

from __future__ import annotations

import numpy as np
from scipy import stats


def volatility_clustering(
    returns: np.ndarray,
    max_lag: int = 100,
    measure: str = "abs",
) -> dict[str, np.ndarray | float]:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    vol = np.abs(r) if measure == "abs" else r ** 2
    vol_c = vol - np.mean(vol)
    var = float(np.var(vol))
    if var < 1e-20:
        return {
            "lags": np.arange(max_lag),
            "acf": np.zeros(max_lag),
            "beta": float("nan"),
            "r_squared": 0.0,
        }
    n = len(vol)
    acf = np.array([
        float(np.mean(vol_c[: n - lag] * vol_c[lag:]) / var) if lag < n - 1 else 0.0
        for lag in range(max_lag)
    ])
    lags = np.arange(max_lag)
    valid = (lags > 0) & (acf > 0)
    if int(valid.sum()) < 5:
        return {"lags": lags, "acf": acf, "beta": float("nan"), "r_squared": 0.0}
    slope, _, r_val, _, _ = stats.linregress(np.log(lags[valid]), np.log(acf[valid]))
    return {"lags": lags, "acf": acf, "beta": float(-slope),
            "r_squared": float(r_val ** 2)}
