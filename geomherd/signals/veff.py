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


def veff_trajectory(channels: np.ndarray, window: int = 100, step: int = 50,
                    codebook: FSQCodebook | None = None) -> dict:
    """V_eff = exp(H(p)) of the token distribution in a sliding window."""
    cb = codebook or FSQCodebook()
    X = np.asarray(channels, dtype=float)
    if X.ndim == 1:
        X = np.column_stack([X, np.gradient(X), np.abs(X)])
    if X.shape[1] > len(cb.levels):
        X = X[:, :len(cb.levels)]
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

