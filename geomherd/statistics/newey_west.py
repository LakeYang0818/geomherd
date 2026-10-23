
"""OLS with Newey-West HAC standard errors."""

from __future__ import annotations

import numpy as np


def newey_west_ols(y, X, lags: int | None = None, add_const: bool = True):
    y = np.asarray(y, dtype=float).ravel()
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != y.size:
        X = X.T
    if add_const:
        X = np.column_stack([np.ones(y.size), X])
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[m], X[m]
    n, k = X.shape
    if n <= k:
        return {"beta": np.full(k, np.nan), "se": np.full(k, np.nan),
                "t": np.full(k, np.nan), "p": np.full(k, np.nan), "n": int(n)}
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    S = (resid[:, None] * X).T @ (resid[:, None] * X)
    for L in range(1, lags + 1):
        w = 1.0 - L / (lags + 1)
        u = resid[L:, None] * X[L:]
        v = resid[:-L, None] * X[:-L]
        G = u.T @ v
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    from scipy.stats import t as tdist
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = beta / se
    p = 2 * (1 - tdist.cdf(np.abs(tv), df=max(n - k, 1)))
    return {"beta": beta, "se": se, "t": tv, "p": p, "n": int(n), "lags": int(lags)}



