
"""Effective action vocabulary from a fixed, non-learned FSQ codebook.

The codebook is not trained, so there is no fitting step and no leakage:
V_eff is a measurement, not a model. K = 4^3 = 64 cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FSQCodebook:
    levels: tuple[int, ...] = (4, 4, 4)

    @property
    def size(self) -> int:
        return int(np.prod(self.levels))

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Quantise rows of X (n, 3) to integer codes in [0, size)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != len(self.levels):
            raise ValueError(f"expected {len(self.levels)} channels, got {X.shape[1]}")
        codes = np.zeros(X.shape[0], dtype=int)
        mult = 1
        for c, L in enumerate(self.levels):
            z = np.tanh(X[:, c])
            q = np.clip(((z + 1.0) / 2.0 * L).astype(int), 0, L - 1)
            codes += q * mult
            mult *= L
        return codes


def _entropy(codes: np.ndarray, size: int) -> float:
    if codes.size == 0:
        return 0.0
    counts = np.bincount(codes, minlength=size).astype(float)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _causal_zscore(X: np.ndarray, min_count: int = 2) -> np.ndarray:
    """Z-score each row with the mean and sd of rows 0..t only (expanding).

    The legacy normalisation used the whole trajectory, so the codes at time t
    depended on the variance of returns AFTER the herding event. That is
    look-ahead, and it matters most exactly where the signal is claimed.
    """
    X = np.asarray(X, dtype=float)
    n = np.arange(1, X.shape[0] + 1, dtype=float)[:, None]
    c1 = np.cumsum(X, axis=0)
    c2 = np.cumsum(X * X, axis=0)
    mu = c1 / n
    var = np.maximum(c2 / n - mu * mu, 0.0)
    sd = np.sqrt(var)
    sd[(sd == 0) | (n < min_count).repeat(X.shape[1], axis=1)] = 1.0
    return (X - mu) / sd


def veff_trajectory(channels: np.ndarray, window: int = 100, step: int = 50,
                    codebook: FSQCodebook | None = None,
                    causal: bool = False) -> dict:
    """V_eff = exp(H(p)) of the token distribution in a sliding window.

    [REBUTTAL FIX] ``causal=True`` normalises with expanding statistics so the
    value at t uses nothing after t. ``causal=False`` reproduces the submitted
    (look-ahead) number and must not be used for a lead or anticipation claim.
    Note what this measures: the channels passed in by the pipeline are ASSET
    RETURNS, so this is a price-side statistic, not the agents' action vocabulary.
    The action-side statistic is ``veff_actions_trajectory``.
    """
    cb = codebook or FSQCodebook()
    X = np.asarray(channels, dtype=float)
    if X.ndim == 1:
        X = np.column_stack([X, np.gradient(X), np.abs(X)])
    if X.shape[1] > len(cb.levels):
        X = X[:, :len(cb.levels)]
    if causal:
        Z = _causal_zscore(X)
    else:
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        Z = (X - X.mean(axis=0)) / sd
    codes = cb.encode(Z)
    times, veff = [], []
    t = window
    while t <= codes.size:
        veff.append(float(np.exp(_entropy(codes[t - window:t], cb.size))))
        times.append(t)
        t += step
    return {"snap_times": np.asarray(times, dtype=int),
            "veff": np.asarray(veff, dtype=float),
            "codebook_size": cb.size}





def veff_actions_trajectory(actions: np.ndarray, window: int = 100, step: int = 50,
                            null_action: int = 0) -> dict:
    """Effective ACTION vocabulary: exp(H) of the pooled action histogram.

    For each window the distribution p is the share of (agent, step) pairs that
    took each non-null action. This is the quantity the manuscript describes as
    "the effective diversity of agents' action language"; the returns-based
    ``veff_trajectory`` is not. Causal by construction (trailing window).
    """
    A = np.asarray(actions)
    T = A.shape[0]
    times, veff = [], []
    t = window
    while t <= T:
        w = A[t - window:t]
        v = w[w != null_action]
        if v.size:
            _, c = np.unique(v, return_counts=True)
            p = c / c.sum()
            veff.append(float(np.exp(-(p * np.log(p)).sum())))
        else:
            veff.append(float("nan"))
        times.append(t)
        t += step
    return {"snap_times": np.asarray(times, dtype=int),
            "veff": np.asarray(veff, dtype=float)}
