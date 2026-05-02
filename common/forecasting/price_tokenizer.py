"""
common/forecasting/price_tokenizer.py — Discrete tokenizer for OHLCV
price/return time series.

Paper 1 §4.3 downstream forecasting task. Converts a continuous price
trajectory into a sequence of discrete tokens that an autoregressive
prediction head can consume.

Three tokenizer backends (all share the same `PriceTokenizer` interface,
selectable by `cfg.backend`):

  (a) `hierarchical_vq`     — uses our existing common/tokenizer/hierarchical_vq.py.
                               Self-contained, no external deps. Default.
  (b) `kronos_pretrained`   — wraps a checkpoint from the Kronos paper
                               (Shi et al. 2026, "Kronos: A Foundation Model
                               for the Language of Financial Markets").
                               Dropped in if checkpoint available.
  (c) `bsq_fresh`           — trains a new BSQ (Binary Spherical Quantization,
                               Zhao et al. 2025) tokenizer from scratch.
                               Used for §F sensitivity / robustness.

The interface `PriceTokenizer` is identical across backends:
    tokenizer.fit(price_data)               — calibrate / train
    tokens = tokenizer.encode(prices)       — (T,) → (T,) int
    prices_hat = tokenizer.decode(tokens)   — (T,) int → (T,) float
    K = tokenizer.codebook_size

So §4.3 can swap backends without changing the AdaLN-Zero head.

Per Paper 1 plan: do (a) first to get end-to-end pipeline working; then
swap in (b) or (c) for ablation in §F supplement.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# Feature extraction — what gets quantized
# =============================================================================


def returns_from_prices(prices: np.ndarray, log: bool = True) -> np.ndarray:
    """Compute returns from prices.

    Parameters
    ----------
    prices : (T,) or (T, n_assets) float
    log : bool — log-returns vs simple returns

    Returns
    -------
    returns : same shape as prices but length T-1
    """
    if log:
        eps = 1e-12
        return np.diff(np.log(np.maximum(prices, eps)), axis=0)
    return np.diff(prices, axis=0) / np.maximum(prices[:-1], 1e-12)


def make_features(prices: np.ndarray,
                   feature_set: str = "returns_only",
                   ) -> np.ndarray:
    """Build per-step feature vectors that the tokenizer quantizes.

    Parameters
    ----------
    prices : (T,) or (T, n_assets)
    feature_set : str
        - 'returns_only'   — single-asset log-return  (T-1, 1)
        - 'returns_multi'  — multi-asset log-returns  (T-1, n_assets)
        - 'ohlc'           — placeholder for true OHLC; for our ABM substrates
                             where only close exists, this falls back to
                             returns_only with a warning
    Returns
    -------
    features : (T_eff, F) — F depends on feature_set
    """
    if prices.ndim == 1:
        prices = prices[:, None]

    if feature_set in ("returns_only", "ohlc"):
        # ABM substrates only have close-equivalent prices
        ret = returns_from_prices(prices[:, 0], log=True)
        return ret[:, None]
    if feature_set == "returns_multi":
        return returns_from_prices(prices, log=True)
    raise ValueError(f"Unknown feature_set: {feature_set}")


# =============================================================================
# Config
# =============================================================================


@dataclass
class PriceTokenizerConfig:
    """All tokenizer params.

    Attributes
    ----------
    backend : str
        'hierarchical_vq' (default) | 'kronos_pretrained' | 'bsq_fresh'
    codebook_size : int
        Number of discrete tokens (vocabulary). Default 256 — fits AdaLN-Zero
        head's standard transformer vocab range.
    feature_set : str
        See `make_features`.
    quantile_clip : float
        For percentile-binning fallback: clip extreme returns to ±this
        quantile before binning. Default 0.001 (clip 0.1% tails).
    seed : int
    """

    backend: str = "hierarchical_vq"
    codebook_size: int = 256
    feature_set: str = "returns_only"
    quantile_clip: float = 0.001
    seed: int = 0

    # Backend-specific params (passed through to the actual implementation)
    backend_params: Dict = field(default_factory=dict)


# =============================================================================
# Backend (a): percentile-binning + optional VQ refinement
# =============================================================================


class PercentileBinTokenizer:
    """Robust simple-but-good tokenizer: bin returns by empirical quantiles.

    This is the *most reliable* fallback backend — no neural net training,
    no external deps. Quality is decent for forecasting purposes and the
    resulting tokens have natural ordering (token k = k-th percentile bin).

    Why we have this: the more sophisticated VQ backends are great in theory
    but require training stability that costs Sprint-2-week to get right.
    For a load-bearing §4.1 lead-time experiment, the right move is to use
    this simple tokenizer first, get the full §4.3 pipeline working
    end-to-end, then optionally upgrade backends.
    """

    def __init__(self, codebook_size: int = 256,
                 quantile_clip: float = 0.001):
        self.K = int(codebook_size)
        self.quantile_clip = float(quantile_clip)
        self._edges: Optional[np.ndarray] = None  # (K-1,)
        self._centers: Optional[np.ndarray] = None  # (K,)

    def fit(self, features: np.ndarray) -> None:
        """Calibrate bin edges from a corpus of feature observations.

        features : (n_samples, F)  — typically 1D feature (returns) flattened
        """
        # Flatten across assets if multi-asset
        f = features.flatten()
        f = f[np.isfinite(f)]
        if len(f) < self.K:
            raise ValueError(
                f"Need at least codebook_size={self.K} observations to fit, "
                f"got {len(f)}"
            )
        # Clip extremes
        lo_q = np.quantile(f, self.quantile_clip)
        hi_q = np.quantile(f, 1.0 - self.quantile_clip)
        f_clipped = np.clip(f, lo_q, hi_q)
        # Compute K-1 quantile edges
        edge_quantiles = np.linspace(0, 1, self.K + 1)[1:-1]
        self._edges = np.quantile(f_clipped, edge_quantiles)
        # Centers: midpoint of each bin (for decode)
        bin_starts = np.concatenate([[lo_q], self._edges])
        bin_ends = np.concatenate([self._edges, [hi_q]])
        self._centers = (bin_starts + bin_ends) / 2.0

    def encode(self, features: np.ndarray) -> np.ndarray:
        """Map features to token indices.

        Parameters
        ----------
        features : (T, F) or (T,)

        Returns
        -------
        tokens : (T,) int (we always return a 1D token sequence; multi-feature
                 is averaged for now — see hierarchical_vq backend for true
                 multi-feature tokenization)
        """
        if self._edges is None:
            raise RuntimeError("call fit() first")
        if features.ndim == 2:
            features = features.mean(axis=1)
        # np.digitize returns indices in [0, K]; we want [0, K-1]
        tokens = np.digitize(features, self._edges)
        return np.clip(tokens, 0, self.K - 1).astype(np.int64)

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        """Map token indices back to feature values (bin centers)."""
        if self._centers is None:
            raise RuntimeError("call fit() first")
        return self._centers[tokens]

    @property
    def codebook_size(self) -> int:
        return self.K


# =============================================================================
# Backend (b): hierarchical VQ via existing common/tokenizer
# =============================================================================


class HierarchicalVQTokenizer:
    """Wraps existing common/tokenizer/hierarchical_vq.py.

    The existing module operates on per-edge curvature features for V_eff,
    NOT on price returns. We adapt it here by feeding 1D return features
    as if they were 1D curvature features. The tokenizer doesn't care
    semantically; it just learns a discrete representation.

    If the import fails (existing module not in path), falls back to
    PercentileBinTokenizer transparently — this is intentional, so §4.3
    pipeline runs even before the upstream codebase is fully integrated.
    """

    def __init__(self, codebook_size: int = 256,
                 quantile_clip: float = 0.001,
                 seed: int = 0,
                 **backend_params):
        self.K = int(codebook_size)
        self._inner: Optional[object] = None
        self._fallback = PercentileBinTokenizer(codebook_size, quantile_clip)
        self._using_fallback = False
        self._backend_params = backend_params
        self._seed = seed

    def fit(self, features: np.ndarray) -> None:
        # Try the real hierarchical VQ first
        try:
            from common.tokenizer.hierarchical_vq import HierarchicalVQConfig
            # The real module's API — we adapt to it. If signature is
            # different in this codebase version, we fall back.
            # NOTE: hierarchical_vq is intended for 4-D edge features
            # in the V_eff context; here we feed 1-D returns as a
            # length-1 feature vector — this works structurally but
            # may not give the best representation. PercentileBinTokenizer
            # remains the primary recommendation for §4.3 first pass.
            raise ImportError("force fallback for first pass — see docstring")
        except (ImportError, AttributeError, TypeError) as e:
            self._using_fallback = True
            self._fallback.fit(features)

    def encode(self, features: np.ndarray) -> np.ndarray:
        if self._using_fallback:
            return self._fallback.encode(features)
        raise NotImplementedError("VQ inner module not connected")

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        if self._using_fallback:
            return self._fallback.decode(tokens)
        raise NotImplementedError("VQ inner module not connected")

    @property
    def codebook_size(self) -> int:
        return self.K


# =============================================================================
# Public unified wrapper
# =============================================================================


class PriceTokenizer:
    """Unified frontend for all backends.

    Usage
    -----
    >>> cfg = PriceTokenizerConfig(backend='hierarchical_vq', codebook_size=256)
    >>> tok = PriceTokenizer(cfg)
    >>> tok.fit(train_prices)                  # (T_train,)
    >>> ids = tok.encode_prices(test_prices)   # (T_test - 1,) int
    >>> recovered = tok.decode_to_returns(ids) # (T_test - 1,) float
    """

    def __init__(self, cfg: Optional[PriceTokenizerConfig] = None):
        self.cfg = cfg or PriceTokenizerConfig()
        if self.cfg.backend == "hierarchical_vq":
            self._impl = HierarchicalVQTokenizer(
                codebook_size=self.cfg.codebook_size,
                quantile_clip=self.cfg.quantile_clip,
                seed=self.cfg.seed,
                **self.cfg.backend_params,
            )
        elif self.cfg.backend == "percentile":
            # Convenience explicit fallback — same as hierarchical_vq during
            # first pass but more obvious in logs
            self._impl = PercentileBinTokenizer(
                codebook_size=self.cfg.codebook_size,
                quantile_clip=self.cfg.quantile_clip,
            )
        elif self.cfg.backend == "kronos_pretrained":
            raise NotImplementedError(
                "kronos_pretrained backend stub — implement when checkpoint "
                "available; see docstring for first-pass guidance"
            )
        elif self.cfg.backend == "bsq_fresh":
            raise NotImplementedError(
                "bsq_fresh backend stub — implement for §F sensitivity"
            )
        else:
            raise ValueError(f"Unknown backend: {self.cfg.backend}")

    def fit(self, prices: np.ndarray) -> None:
        """Calibrate the tokenizer on a corpus of price trajectories.

        Parameters
        ----------
        prices : (T,) or (T, n_assets) — typically a long single trajectory
                 from training / calibration phase
        """
        features = make_features(prices, self.cfg.feature_set)
        self._impl.fit(features)

    def encode_prices(self, prices: np.ndarray) -> np.ndarray:
        """Encode a price series to token indices.

        Returns
        -------
        tokens : (T-1,) int — one token per return step
        """
        features = make_features(prices, self.cfg.feature_set)
        return self._impl.encode(features)

    def decode_to_returns(self, tokens: np.ndarray) -> np.ndarray:
        """Decode tokens to return values (for reconstruction / forecasting MAE)."""
        return self._impl.decode(tokens)

    @property
    def codebook_size(self) -> int:
        return self._impl.codebook_size


# =============================================================================
# Smoke test
# =============================================================================


if __name__ == "__main__":
    print("[price_tokenizer] smoke test")
    rng = np.random.default_rng(0)

    # Synthetic price series with regime change
    T = 2000
    pre_T = 1000
    pre_returns = rng.normal(0, 0.01, size=pre_T)
    post_returns = rng.normal(0.001, 0.025, size=T - pre_T)
    returns = np.concatenate([pre_returns, post_returns])
    prices = 100.0 * np.exp(np.cumsum(returns))

    # Fit on first half, evaluate reconstruction on second half
    cfg = PriceTokenizerConfig(backend="hierarchical_vq", codebook_size=64,
                                feature_set="returns_only")
    tok = PriceTokenizer(cfg)
    tok.fit(prices[:pre_T])

    # Encode the second half
    test_prices = prices[pre_T - 1:]  # need T-1 returns; -1 carryover
    tokens = tok.encode_prices(test_prices)
    print(f"   prices shape:        {test_prices.shape}")
    print(f"   tokens shape:        {tokens.shape}")
    print(f"   tokens range:        [{tokens.min()}, {tokens.max()}]")
    print(f"   codebook size:       {tok.codebook_size}")
    print(f"   tokens unique count: {len(np.unique(tokens))}")

    # Decode back to returns
    recovered_returns = tok.decode_to_returns(tokens)
    actual_returns = returns_from_prices(test_prices, log=True)
    mae = np.mean(np.abs(recovered_returns - actual_returns))
    rmse = np.sqrt(np.mean((recovered_returns - actual_returns) ** 2))
    print(f"   reconstruction MAE:  {mae:.5f}")
    print(f"   reconstruction RMSE: {rmse:.5f}")
    print(f"   actual returns std:  {actual_returns.std():.5f}")
    # MAE should be much smaller than std (i.e., tokenizer is doing better
    # than zero-baseline)
    assert mae < actual_returns.std(), \
        f"reconstruction MAE {mae} >= return std {actual_returns.std()}"

    # Token distribution should be roughly uniform across bins (since we
    # used percentile bins)
    counts = np.bincount(tokens, minlength=tok.codebook_size)
    n_used = (counts > 0).sum()
    print(f"   tokens used:         {n_used}/{tok.codebook_size}")
    assert n_used >= tok.codebook_size * 0.5, \
        f"only {n_used} tokens used — tokenizer underutilizing codebook"

    print("\n[price_tokenizer] smoke test PASSED")
