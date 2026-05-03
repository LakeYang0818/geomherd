"""
Finite Scalar Quantization (FSQ) — Mentzer et al. ICLR 2024.

This module implements the canonical V_eff = exp(H(p_t)) signal as defined
in MASTERPLAN §8 and used in paper §4.2 / §4.4. Earlier drafts pointed at
`hierarchical_vq.py` for V_eff, but that module implements a learned VQ-VAE
codebook with EMA updates (van den Oord et al. 2017) — a structurally
different scheme from Mentzer's FSQ. FSQ replaces the learned codebook
with a fixed bounded grid:

    z ∈ R^D  --tanh-->  ẑ ∈ [-1, 1]^D  --round-->  ⌊z̃⌋_levels  ∈ {0, 1, ..., L_d-1}^D

The codebook size is K = ∏_d levels[d] (e.g. levels=[4, 4, 4] → K = 64,
matching the paper's stated codebook size).

Why FSQ
-------
* No learned codebook → no "codebook collapse", which is — ironically —
  exactly the phenomenon V_eff is supposed to *measure* downstream of
  herding. A learned codebook can fight the V_eff signal.
* Deterministic: K is set by hyperparameters, not by training dynamics.
* Trivially fast: tanh + scale + round.

API
---
    fsq = FSQ(levels=[4, 4, 4])         # K = 64
    tokens = fsq.encode(z)              # z: (..., D), tokens: (...,) int64
    v = fsq.v_eff(tokens)               # exp(H(p)) of empirical token dist
    K = fsq.codebook_size

The free function `v_eff_of_tokens(tokens, K)` is provided for callers
that already have token sequences from elsewhere (e.g., the agent action
histogram path used in `common/geometry/curvature_features.py`). Always
pass the canonical codebook size K explicitly — never infer from
`tokens.max() + 1`, which silently underestimates V_eff when a token is
unused.

References
----------
Mentzer, Minnen, Agustsson, Tschannen.
    "Finite Scalar Quantization: VQ-VAE Made Simple." ICLR 2024.
    https://arxiv.org/abs/2309.15505
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


# Default codebook for paper §4.2: K = 64 = 4 × 4 × 4.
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
        # Cartesian-product flatten strides: tok = sum_d idx_d * stride_d
        self._strides = np.concatenate(
            [[1], np.cumprod(levels_arr[:-1])]
        ).astype(int)

    # -- Encoding / decoding -------------------------------------------------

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
        zb = np.tanh(z)  # (..., D)
        scaled = (zb + 1.0) * (self.levels - 1.0) / 2.0
        indices = np.rint(scaled).astype(int)
        return np.clip(indices, 0, self.levels - 1)

    def encode(self, z: np.ndarray) -> np.ndarray:
        """z: (..., D) → flat token indices (..., ) int64 in [0, K)."""
        per_dim = self.quantize_per_dim(z)  # (..., D)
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

    # -- V_eff --------------------------------------------------------------

    def v_eff(self, tokens: np.ndarray) -> float:
        """V_eff = exp(H(p)) over the empirical token distribution.

        Bounds: V_eff ∈ [1, K]
          K when tokens uniformly distributed (max diversity)
          1 when one token dominates (full collapse)

        Uses self.codebook_size as canonical K — required so an unused
        token doesn't artificially shrink V_eff's upper bound.
        """
        return v_eff_of_tokens(tokens, self.codebook_size)

    # -- Compatibility shims for legacy callers ------------------------------

    @property
    def n_codes(self) -> int:
        """Alias for codebook_size — matches some legacy call sites."""
        return self.codebook_size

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


# =============================================================================
# Sliding-window V_eff for trajectory analysis
# =============================================================================

def sliding_v_eff(
    z_seq: np.ndarray,
    fsq: FSQ,
    window: int = 100,
    step: int = 1,
) -> np.ndarray:
    """V_eff(t) computed on a rolling window of latents.

    Parameters
    ----------
    z_seq : (T, D) latent vectors per timestep
    fsq : an FSQ instance
    window : window length T_w
    step : stride between window centres

    Returns
    -------
    v : (n_windows,) array of V_eff values
    centres : (n_windows,) array of window-end timesteps
    """
    z_seq = np.asarray(z_seq, dtype=float)
    if z_seq.ndim != 2:
        raise ValueError(f"z_seq must be 2-D (T, D); got {z_seq.shape}")
    T, D = z_seq.shape
    if D != fsq.D:
        raise ValueError(f"latent D = {D} does not match FSQ D = {fsq.D}")
    if window <= 0 or window > T:
        raise ValueError(f"window must be in (0, T={T}]; got {window}")
    tokens = fsq.encode(z_seq)  # (T,)
    n_win = max(0, (T - window) // step + 1)
    out = np.empty(n_win, dtype=float)
    centres = np.empty(n_win, dtype=int)
    for i in range(n_win):
        a = i * step
        b = a + window
        out[i] = v_eff_of_tokens(tokens[a:b], fsq.codebook_size)
        centres[i] = b - 1
    return out, centres
