"""Multiple-testing corrections for p-value vectors."""

from __future__ import annotations

import numpy as np


def bonferroni_holm(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    adj = np.empty_like(p)
    cummax = 0.0
    for rank, idx in enumerate(order):
        candidate = (n - rank) * p[idx]
        cummax = max(cummax, candidate)
        adj[idx] = min(1.0, cummax)
    return adj


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    sorted_p = p[order]
    ranks = np.arange(1, n + 1)
    raw_adj = sorted_p * n / ranks
    cummin = np.minimum.accumulate(raw_adj[::-1])[::-1]
    adj = np.empty_like(p)
    adj[order] = np.clip(cummin, 0.0, 1.0)
    return adj
