
"""Discrimination metrics.

[INVARIANT] AUROC is computed on a CONTINUOUS score, never on a binarised
alarm indicator. A binary "did it fire" collapses the ROC to a single operating
point and reports ~0.5 no matter how good the underlying signal is -- which is
exactly the contradiction the current manuscript contains.
"""

from __future__ import annotations

import numpy as np


def auroc(scores, labels) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(int)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort") + 1.0
    # average ranks over ties so the statistic is the Mann-Whitney U
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    i = 0
    while i < ss.size:
        j = i
        while j + 1 < ss.size and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = np.mean(r[order[i:j + 1]])
        i = j + 1
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auroc_with_bootstrap_ci(scores, labels, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(int)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    point = auroc(s, y)
    if not np.isfinite(point):
        return {"auroc": point, "ci": (float("nan"), float("nan")), "n": int(s.size)}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, s.size, size=s.size)
        vals[b] = auroc(s[idx], y[idx])
    vals = vals[np.isfinite(vals)]
    lo, hi = (np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if vals.size
              else (float("nan"), float("nan")))
    return {"auroc": float(point), "ci": (float(lo), float(hi)), "n": int(s.size),
            "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}


def auprc(scores, labels) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(int)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, y.size + 1)
    rec = tp / y.sum()
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))



