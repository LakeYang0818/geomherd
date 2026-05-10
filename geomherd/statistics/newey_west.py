"""Newey-West heteroskedasticity-and-autocorrelation-consistent standard errors."""

from __future__ import annotations

import numpy as np


def newey_west_se(
    X: np.ndarray,
    residuals: np.ndarray,
    lag: int = 4,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    S = np.zeros((k, k))
    for j in range(lag + 1):
        weight = 1.0 - j / (lag + 1)
        for t in range(j, n):
            u_t = residuals[t]
            u_tj = residuals[t - j]
            outer = (X[t : t + 1].T @ X[t - j : t - j + 1]) * (u_t * u_tj)
            if j == 0:
                S += outer
            else:
                S += weight * (outer + outer.T)
    cov = XtX_inv @ S @ XtX_inv
    return np.sqrt(np.diag(cov))
