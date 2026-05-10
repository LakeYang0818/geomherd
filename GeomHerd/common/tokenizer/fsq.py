"""Finite Scalar Quantization (FSQ) — Mentzer et al. ICLR 2024."""

from __future__ import annotations

from typing import Sequence

import numpy as np


DEFAULT_LEVELS: Sequence[int] = (4, 4, 4)


class FSQ:
    """Bounded multi-dimensional scalar quantizer (Mentzer 2024).

    Each input dimension d is mapped to a fixed grid of `levels[d]` evenly
    spaced points on [-1, 1]. The integer indices across dimensions are
    flattened to a single token in [0, K) via cartesian-product strides.
    """

    def __init__(self, levels: Sequence[int] = DEFAULT_LEVELS):
        levels_arr = np.asarray(levels, dtype=int)
        if levels_arr.ndim != 1 or levels_arr.size == 0:
            raise ValueError(f"`levels` must be a 1-D sequence of ints; got {levels}")
        if (levels_arr < 2).any():
            raise ValueError(f"all levels must be >= 2; got {levels_arr.tolist()}")
        self.levels = levels_arr
        self.D: int = int(levels_arr.size)
        self.codebook_size: int = int(np.prod(levels_arr))
        self._strides = np.concatenate(
            [[1], np.cumprod(levels_arr[:-1])]
        ).astype(int)


    def quantize_per_dim(self, z: np.ndarray) -> np.ndarray:
        """z: (..., D) → integer indices (..., D) in {0, ..., levels[d]-1}.

        Pipeline:
          ẑ = tanh(z)               # bound to [-1, 1]
          s = (ẑ + 1)·(L_d-1)/2     # scale to [0, L_d-1]
          idx = round(s)             # nearest grid point
        """
        z = np.asarray(z, dtype=float)
        if z.shape[-1] != self.D:
            raise ValueError(
                f"expected last dim == D = {self.D}; got input shape {z.shape}"
            )
        zb = np.tanh(z)
        scaled = (zb + 1.0) * (self.levels - 1.0) / 2.0
        indices = np.rint(scaled).astype(int)
        return np.clip(indices, 0, self.levels - 1)

    def encode(self, z: np.ndarray) -> np.ndarray:
        """z: (..., D) → flat token indices (..., ) int64 in [0, K)."""
        per_dim = self.quantize_per_dim(z)
        flat = np.sum(per_dim * self._strides, axis=-1)
        return flat.astype(np.int64)

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        """Inverse of encode: token → grid point in [-1, 1]^D. (For sanity tests.)"""
        tokens = np.asarray(tokens, dtype=int)
        out = np.empty(tokens.shape + (self.D,), dtype=float)
        rem = tokens.copy()
        for d in range(self.D):
            idx_d = rem % self.levels[d]
            rem = rem // self.levels[d]
            out[..., d] = idx_d * 2.0 / (self.levels[d] - 1.0) - 1.0
        return out


    def v_eff(self, tokens: np.ndarray) -> float:
        """V_eff = exp(H(p)) over the empirical token distribution.

        Bounds: V_eff ∈ [1, K]
          K when tokens uniformly distributed (max diversity)
          1 when one token dominates (full collapse)

        Uses self.codebook_size as canonical K — required so an unused
        token doesn't artificially shrink V_eff's upper bound.
        """
        return v_eff_of_tokens(tokens, self.codebook_size)


    def __repr__(self) -> str:
        return f"FSQ(levels={self.levels.tolist()}, K={self.codebook_size})"


def v_eff_of_tokens(tokens: np.ndarray, n_tokens: int) -> float:
    """V_eff = exp(H(p)) given an explicit codebook size.

    Parameters
    ----------
    tokens : array-like of int (any shape; flattened internally)
    n_tokens : int
        The CANONICAL codebook size. Must be passed explicitly. Inferring
        it from `tokens.max() + 1` is a footgun: an unused token shrinks
        the upper bound of V_eff and contaminates downstream comparisons.

    Returns
    -------
    float in [1, n_tokens]
    """
    flat = np.asarray(tokens, dtype=int).ravel()
    if flat.size == 0:
        return 1.0
    if int(flat.min()) < 0 or int(flat.max()) >= int(n_tokens):
        raise ValueError(
            f"tokens out of range [0, {n_tokens}); got "
            f"min={int(flat.min())}, max={int(flat.max())}"
        )
    counts = np.bincount(flat, minlength=int(n_tokens))[:int(n_tokens)].astype(float)
    p = counts / counts.sum()
    p_pos = p[p > 0]
    H = -float(np.sum(p_pos * np.log(p_pos)))
    return float(np.exp(H))


def make_default_fsq() -> FSQ:
    """K=64 FSQ matching the paper's stated codebook size (4×4×4)."""
    return FSQ(DEFAULT_LEVELS)


