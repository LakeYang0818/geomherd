"""Kurtosis estimators for return series."""

from __future__ import annotations

import numpy as np
from scipy import stats


def excess_kurtosis(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 4:
        return float("nan")
    return float(stats.kurtosis(r, fisher=True))
