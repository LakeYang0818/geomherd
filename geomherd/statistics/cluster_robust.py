"""Liang-Zeger cluster-robust standard errors and pooled OLS."""

from __future__ import annotations

import numpy as np


def cluster_robust_se(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_id: np.ndarray,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    cluster_id = np.asarray(cluster_id)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((k, k), dtype=np.float64)
    for g in np.unique(cluster_id):
        m = cluster_id == g
        Xg = X[m]
        ug = residuals[m]
        score = Xg.T @ ug
        meat += np.outer(score, score)
    cov = XtX_inv @ meat @ XtX_inv
    return np.sqrt(np.diag(cov))


def fit_pooled_ols_clustered(
    y: np.ndarray,
    X: np.ndarray,
    cluster_id: np.ndarray,
) -> dict[str, np.ndarray | float]:
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    cluster_id = np.asarray(cluster_id)
    if y.ndim != 1 or X.ndim != 2 or len(y) != X.shape[0]:
        raise ValueError("shape mismatch between y and X")

    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    residuals = y - X @ beta
    se = cluster_robust_se(X, residuals, cluster_id)

    z = beta / np.where(se > 0, se, np.nan)
    from scipy.stats import norm
    p = 2.0 * (1.0 - norm.cdf(np.abs(z)))

    return {
        "beta": beta,
        "se": se,
        "z": z,
        "p": p,
        "n_obs": int(len(y)),
        "n_clusters": int(len(np.unique(cluster_id))),
    }
