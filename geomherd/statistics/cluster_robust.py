
"""Liang-Zeger cluster-robust OLS.

Pooling all trajectories and clustering the standard errors on seed uses every
observation while still respecting within-seed dependence -- far more power
than running one regression per seed and eyeballing the median.
"""

from __future__ import annotations

import numpy as np


def cluster_robust_ols(y, X, clusters, add_const: bool = True):
    y = np.asarray(y, dtype=float).ravel()
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != y.size:
        X = X.T
    c = np.asarray(clusters).ravel()
    if add_const:
        X = np.column_stack([np.ones(y.size), X])
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, c = y[m], X[m], c[m]
    n, k = X.shape
    if n <= k:
        return {"beta": np.full(k, np.nan), "se": np.full(k, np.nan),
                "t": np.full(k, np.nan), "p": np.full(k, np.nan),
                "n": int(n), "n_clusters": 0}
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((k, k))
    uniq = np.unique(c)
    for g in uniq:
        idx = c == g
        u = X[idx].T @ resid[idx]
        meat += np.outer(u, u)
    G = uniq.size
    adj = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = adj * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    from scipy.stats import t as tdist
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = beta / se
    p = 2 * (1 - tdist.cdf(np.abs(tv), df=max(G - 1, 1)))
    return {"beta": beta, "se": se, "t": tv, "p": p, "n": int(n), "n_clusters": int(G)}



