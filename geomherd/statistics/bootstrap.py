
"""Resampling inference.

Two things here are load-bearing for the paper:
  * cluster bootstrap resamples *seeds*, not trajectories, because trajectories
    sharing a seed are not independent;
  * the paired test is an exact sign-flip permutation test, enumerated
    exhaustively when n <= 20. A bootstrap percentile interval is not a
    hypothesis test and must not be reported as a p-value.
"""

from __future__ import annotations

from itertools import product

import numpy as np


def median_with_bootstrap_ci(x, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    if x.size == 1:
        return float(x[0]), (float(x[0]), float(x[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    meds = np.median(x[idx], axis=1)
    lo, hi = np.quantile(meds, [alpha / 2, 1 - alpha / 2])
    return float(np.median(x)), (float(lo), float(hi))


def cluster_bootstrap_lead(leads, clusters, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    """Bootstrap the median lead by resampling clusters (seeds) with replacement."""
    leads = np.asarray(leads, dtype=float)
    clusters = np.asarray(clusters)
    m = np.isfinite(leads)
    leads, clusters = leads[m], clusters[m]
    if leads.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    uniq = np.unique(clusters)
    groups = [leads[clusters == c] for c in uniq]
    rng = np.random.default_rng(seed)
    meds = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        meds[b] = np.median(np.concatenate([groups[i] for i in pick]))
    lo, hi = np.quantile(meds, [alpha / 2, 1 - alpha / 2])
    return float(np.median(leads)), (float(lo), float(hi))


def _stat(a, kind):
    return np.median(a, axis=-1) if kind == "median" else np.mean(a, axis=-1)


def sign_flip_resolution_floor(n: int, statistic: str = "mean") -> float:
    """Smallest two-sided p an exact sign-flip test can return at this n.

    Load-bearing: with the *median* statistic and n = 6 the floor is 0.125, so a
    reported p of 0.03 cannot have come from that test. Reporting a p that
    equals the floor means "resolution-limited", not "significant".
    """
    if n <= 0:
        return float("nan")
    if n > 20:
        return 0.0
    d = np.arange(1.0, n + 1)
    signs = np.array(list(product([1.0, -1.0], repeat=n)))
    stats = _stat(signs * d[None, :], statistic)
    return float((np.abs(stats) >= abs(float(_stat(d, statistic))) - 1e-15).mean())


def exact_sign_flip_p(diffs, statistic: str = "mean", n_exhaustive: int = 20,
                      n_mc: int = 100000, seed: int = 0) -> float:
    """Two-sided exact sign-flip permutation p-value.

    Exhaustive over all 2^n sign assignments when n <= n_exhaustive; otherwise a
    Monte-Carlo permutation p with the +1/(B+1) correction that keeps it valid.
    The mean statistic is the default because the median statistic has a coarse
    resolution floor at the small paired-n this study produces.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return float("nan")
    obs = float(_stat(d, statistic))
    if n <= n_exhaustive:
        signs = np.array(list(product([1.0, -1.0], repeat=n)))
        stats = _stat(signs * d[None, :], statistic)
        return float((np.abs(stats) >= abs(obs) - 1e-15).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    stats = _stat(signs * d[None, :], statistic)
    return float((np.sum(np.abs(stats) >= abs(obs) - 1e-15) + 1) / (n_mc + 1))


def paired_bootstrap_median_diff(a, b, n_boot: int = 10000, alpha: float = 0.05,
                                 seed: int = 0, statistic: str = "mean"):
    """Paired median difference with a bootstrap CI *and* an exact permutation p.

    Effect size is the median difference (what the paper quotes); the test
    statistic defaults to the mean because of the median's resolution floor.
    Both p-values and the floor are returned so nothing is hidden.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = a.size
    if n == 0:
        return {"median_diff": float("nan"), "ci": (float("nan"), float("nan")),
                "p_value": float("nan"), "p_median_stat": float("nan"),
                "p_floor": float("nan"), "n_paired": 0, "statistic": statistic}
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(d[idx], axis=1)
    lo, hi = np.quantile(meds, [alpha / 2, 1 - alpha / 2])
    p_main = exact_sign_flip_p(d, statistic=statistic, seed=seed)
    floor = sign_flip_resolution_floor(n, statistic)
    return {"median_diff": float(np.median(d)), "mean_diff": float(np.mean(d)),
            "ci": (float(lo), float(hi)), "p_value": p_main,
            "p_median_stat": exact_sign_flip_p(d, statistic="median", seed=seed),
            "p_floor": floor,
            "resolution_limited": bool(np.isfinite(floor) and abs(p_main - floor) < 1e-12),
            "n_paired": int(n), "statistic": statistic}


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    """Wilson score interval -- correct at the tiny recall values this paper reports."""
    if n == 0:
        return (float("nan"), float("nan"))
    from scipy.stats import norm
    z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    den = 1 + z ** 2 / n
    ctr = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (float(max(0.0, ctr - half)), float(min(1.0, ctr + half)))



