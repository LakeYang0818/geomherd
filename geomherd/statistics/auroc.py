"""AUROC via Mann-Whitney U with bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def auroc_mwu(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, all_s.size + 1)
    sorted_s = all_s[order]
    i = 0
    while i < sorted_s.size:
        j = i
        while j + 1 < sorted_s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            avg = float(np.mean(ranks[order[i : j + 1]]))
            ranks[order[i : j + 1]] = avg
        i = j + 1
    pos_ranks = ranks[: pos.size]
    U = float(pos_ranks.sum() - pos.size * (pos.size + 1) / 2.0)
    return U / (pos.size * neg.size)


def auroc_with_bootstrap_ci(
    y: np.ndarray,
    s: np.ndarray,
    n_boot: int = 5_000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    rng = rng or np.random.default_rng(0)
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    n = y.size
    auroc = auroc_mwu(y, s)
    if not np.isfinite(auroc):
        return {
            "auroc": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"),
            "n": int(n), "n_pos": int(y.sum()), "n_neg": int(n - int(y.sum())),
        }
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        sb = s[idx]
        if yb.min() == yb.max():
            continue
        v = auroc_mwu(yb, sb)
        if np.isfinite(v):
            boots.append(float(v))
    arr = np.asarray(boots, dtype=np.float64) if boots else np.array([])
    alpha = (1 - ci) / 2
    return {
        "auroc": float(auroc),
        "ci_lower": float(np.quantile(arr, alpha)) if arr.size else float("nan"),
        "ci_upper": float(np.quantile(arr, 1 - alpha)) if arr.size else float("nan"),
        "n": int(n),
        "n_pos": int(y.sum()),
        "n_neg": int(n - int(y.sum())),
    }
