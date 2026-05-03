"""
Joint Price + Action tokenization scaffolding for the forecasting head (§4.4).

NOTE on V_eff (2026-05-03 patch)
--------------------------------
Earlier drafts of this module advertised V_eff = exp(H(p)) as an
"FSQ-based VQ" signal, citing Mentzer et al. ICLR 2024. The implementation
in this file is in fact a learned VQ-VAE codebook with EMA updates
(van den Oord et al. NeurIPS 2017), which is a structurally different
quantizer. The canonical FSQ now lives in `common/tokenizer/fsq.py`, and
all V_eff computations route through it.

This module is retained because the forecasting head (§4.4 / `common/forecasting/`)
uses learned codebooks for *price + action token sequences* fed to the
AdaLN transformer — there, learning is appropriate. V_eff itself, however,
is a *measurement* and must be computed against a fixed grid; using a
learned codebook for V_eff biases the metric toward looking constant in
time as the codebook adapts.

Public surface
--------------
* `effective_vocabulary(tokens, n_tokens)` — re-exported from `fsq.v_eff_of_tokens`
  for backward compatibility. **Always pass an explicit n_tokens.**
* `tokenize_abm_output(...)` — convenience for the forecasting head; the
  V_eff fields it returns are now computed via FSQ on the raw price/action
  features (not on the learned VQ codes), with a deprecation note in the
  docstring.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# Canonical V_eff lives in fsq.py
from common.tokenizer.fsq import (
    DEFAULT_LEVELS,
    FSQ,
    make_default_fsq,
    v_eff_of_tokens,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# =============================================================================
# Backward-compatible V_eff entry point
# =============================================================================

def effective_vocabulary(
    token_sequence: np.ndarray, n_tokens: Optional[int] = None
) -> float:
    """V_eff = exp(H(p)) — re-export of `fsq.v_eff_of_tokens`.

    DEPRECATION
    -----------
    The legacy form `effective_vocabulary(tokens)` (no `n_tokens`) inferred
    the codebook size from the data. This is unsound because an unused
    token silently lowers the upper bound on V_eff. Pass `n_tokens` explicitly.
    """
    if n_tokens is None:
        warnings.warn(
            "effective_vocabulary called without explicit n_tokens; "
            "inferring from tokens.max()+1 is unsound. Pass the canonical "
            "codebook size (e.g. fsq.codebook_size).",
            DeprecationWarning,
            stacklevel=2,
        )
        flat = np.asarray(token_sequence, dtype=int).ravel()
        n_tokens = int(flat.max()) + 1 if flat.size else 1
    return v_eff_of_tokens(token_sequence, n_tokens)


# =============================================================================
# Hierarchical VQ — used by the forecasting head, NOT by V_eff
# =============================================================================

@dataclass
class TokenizerConfig:
    """Configuration for the hierarchical VQ tokenizer.

    Used by the forecasting head (§4.4) to build a token vocabulary over
    (price, action) feature pairs. **NOT** used for V_eff — see fsq.py.
    """
    n_coarse_tokens: int = 64
    n_fine_tokens: int = 256
    n_action_tokens: int = 32
    latent_dim: int = 16
    input_dim_price: int = 5
    input_dim_action: int = 5
    ema_decay: float = 0.99
    commitment_cost: float = 0.25


class NumpyVectorQuantizer:
    """Standard VQ with EMA codebook updates (van den Oord et al. 2017).

    Used by HierarchicalTokenizer for the forecasting-head input vocabulary.
    Do NOT use this for V_eff — see fsq.py for the FSQ-based V_eff.
    """

    def __init__(self, n_embeddings: int, embedding_dim: int, ema_decay: float = 0.99):
        self.K = n_embeddings
        self.D = embedding_dim
        self.decay = ema_decay
        self.embeddings = np.random.randn(n_embeddings, embedding_dim)
        self.embeddings /= np.linalg.norm(
            self.embeddings, axis=1, keepdims=True
        ).clip(min=1e-8)
        self.ema_count = np.ones(n_embeddings)
        self.ema_weight = self.embeddings.copy()

    def quantize(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        flat_z = z.reshape(-1, self.D)
        z_sq = np.sum(flat_z**2, axis=1, keepdims=True)
        e_sq = np.sum(self.embeddings**2, axis=1, keepdims=True).T
        dots = flat_z @ self.embeddings.T
        distances = z_sq + e_sq - 2 * dots
        indices = np.argmin(distances, axis=1)
        z_q = self.embeddings[indices]
        min_distances = distances[np.arange(len(indices)), indices]
        z_q = z_q.reshape(z.shape)
        indices = indices.reshape(z.shape[:-1])
        min_distances = min_distances.reshape(z.shape[:-1])
        return z_q, indices, min_distances

    def update_codebook(self, z: np.ndarray, indices: np.ndarray) -> None:
        flat_z = z.reshape(-1, self.D)
        flat_idx = indices.reshape(-1)
        counts = np.bincount(flat_idx, minlength=self.K).astype(float)
        sums = np.zeros((self.K, self.D))
        for k in range(self.K):
            mask = flat_idx == k
            if np.any(mask):
                sums[k] = flat_z[mask].sum(axis=0)
        self.ema_count = self.decay * self.ema_count + (1 - self.decay) * counts
        self.ema_weight = self.decay * self.ema_weight + (1 - self.decay) * sums
        n = self.ema_count.clip(min=1e-5)
        self.embeddings = self.ema_weight / n[:, np.newaxis]


class SimpleEncoder:
    """Linear + tanh encoder used by HierarchicalTokenizer."""

    def __init__(self, input_dim: int, latent_dim: int):
        self.W = np.random.randn(input_dim, latent_dim) * 0.1
        self.b = np.zeros(latent_dim)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.W + self.b)


class HierarchicalTokenizer:
    """Coarse + fine + action tokens for the forecasting head input.

    See §4.4 of the paper / common/forecasting/. This is for *learned*
    representations fed into the AdaLN transformer; it is NOT the V_eff
    quantizer — V_eff lives in fsq.py.
    """

    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
        c = self.config
        self.price_encoder = SimpleEncoder(c.input_dim_price, c.latent_dim)
        self.action_encoder = SimpleEncoder(c.input_dim_action, c.latent_dim)
        self.coarse_vq = NumpyVectorQuantizer(c.n_coarse_tokens, c.latent_dim // 2, c.ema_decay)
        self.fine_vq = NumpyVectorQuantizer(c.n_fine_tokens, c.latent_dim // 2, c.ema_decay)
        self.action_vq = NumpyVectorQuantizer(c.n_action_tokens, c.latent_dim, c.ema_decay)

    def normalize_price(self, ohlcv: np.ndarray) -> np.ndarray:
        T = ohlcv.shape[0]
        c = ohlcv[:, 3].clip(min=1e-8)
        v_mean = float(np.mean(ohlcv[:, 4])) or 1e-8
        return np.column_stack(
            [
                (ohlcv[:, 0] - c) / c,
                (ohlcv[:, 1] - c) / c,
                (ohlcv[:, 2] - c) / c,
                np.zeros(T),
                ohlcv[:, 4] / v_mean,
            ]
        )

    def tokenize(
        self,
        price_features: np.ndarray,
        action_features: Optional[np.ndarray] = None,
        update_codebook: bool = True,
    ) -> Dict:
        z_price = self.price_encoder.encode(price_features)
        D = z_price.shape[1]
        z_coarse = z_price[:, : D // 2]
        z_fine = z_price[:, D // 2 :]
        zq_c, idx_c, dist_c = self.coarse_vq.quantize(z_coarse)
        zq_f, idx_f, dist_f = self.fine_vq.quantize(z_fine)
        if update_codebook:
            self.coarse_vq.update_codebook(z_coarse, idx_c)
            self.fine_vq.update_codebook(z_fine, idx_f)
        result = {
            "coarse_tokens": idx_c,
            "fine_tokens": idx_f,
            "recon_loss": float(np.mean(dist_c) + np.mean(dist_f)),
        }
        if action_features is not None:
            z_action = self.action_encoder.encode(action_features)
            zq_a, idx_a, dist_a = self.action_vq.quantize(z_action)
            if update_codebook:
                self.action_vq.update_codebook(z_action, idx_a)
            result["action_tokens"] = idx_a
            result["recon_loss"] += float(np.mean(dist_a))
        return result


# =============================================================================
# tokenize_abm_output — V_eff now via FSQ, NOT learned codebook
# =============================================================================

def tokenize_abm_output(
    prices: np.ndarray,
    returns: np.ndarray,
    demands: Optional[np.ndarray] = None,
    curvature_ts: Optional[np.ndarray] = None,
    config: Optional[TokenizerConfig] = None,
    fsq: Optional[FSQ] = None,
) -> Dict:
    """Convenience: tokenize ABM output AND compute V_eff.

    BREAKING CHANGE (2026-05-03)
    ----------------------------
    `v_eff_*` fields are now computed against an FSQ codebook (canonical,
    fixed). The previous implementation used the learned VQ codebook,
    which biases V_eff because the codebook adapts as the data shifts.

    The learned VQ tokens (`coarse_tokens`, `fine_tokens`, `action_tokens`)
    are still returned — they remain valid inputs for the forecasting head.
    """
    if prices.ndim == 1:
        prices = prices.reshape(-1, 1)
    if returns.ndim == 1:
        returns = returns.reshape(-1, 1)
    T, _ = returns.shape
    fsq = fsq or make_default_fsq()  # K=64 by default

    price_features = np.column_stack(
        [
            returns[:, 0],
            np.maximum(returns[:, 0], 0),
            np.minimum(returns[:, 0], 0),
            np.zeros(T),
            np.abs(returns[:, 0]),
        ]
    )
    action_features = None
    if demands is not None and curvature_ts is not None:
        if demands.ndim == 1:
            demands = demands.reshape(-1, 1)
        T_min = min(T, len(curvature_ts), demands.shape[0])
        frac_buy = np.mean(demands[:T_min] > 0, axis=1)
        frac_sell = np.mean(demands[:T_min] < 0, axis=1)
        action_features = np.column_stack(
            [
                frac_buy,
                frac_sell,
                np.abs(demands[:T_min]).mean(axis=1),
                curvature_ts[:T_min],
                np.abs(returns[:T_min, 0]),
            ]
        )
        price_features = price_features[:T_min]

    tokenizer = HierarchicalTokenizer(config or TokenizerConfig())
    result = tokenizer.tokenize(price_features, action_features)

    # V_eff via FSQ on the *raw* features. Project price features onto first
    # `fsq.D` dims; pad with zeros if shorter.
    def _vfeat(x: np.ndarray) -> float:
        if x.shape[1] >= fsq.D:
            z = x[:, : fsq.D]
        else:
            pad = np.zeros((x.shape[0], fsq.D - x.shape[1]))
            z = np.concatenate([x, pad], axis=1)
        toks = fsq.encode(z)
        return v_eff_of_tokens(toks, fsq.codebook_size)

    result["v_eff_price"] = _vfeat(price_features)
    result["v_eff_codebook_size"] = fsq.codebook_size
    if action_features is not None:
        result["v_eff_action"] = _vfeat(action_features)

    # Legacy fields retained for backward compatibility, now also via FSQ
    result["v_eff_coarse"] = result["v_eff_price"]
    if "action_tokens" in result:
        result["v_eff_fine"] = result["v_eff_action"]

    return result


# =============================================================================
# PyTorch VQ-VAE (used by forecasting head training; unchanged)
# =============================================================================

if HAS_TORCH:

    class TorchVectorQuantizer(nn.Module):
        """VQ-VAE quantizer with straight-through estimator (training-time)."""

        def __init__(self, n_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25):
            super().__init__()
            self.K = n_embeddings
            self.D = embedding_dim
            self.commitment_cost = commitment_cost
            self.embedding = nn.Embedding(n_embeddings, embedding_dim)
            nn.init.uniform_(self.embedding.weight, -1 / n_embeddings, 1 / n_embeddings)

        def forward(self, z: torch.Tensor):
            distances = (
                z.pow(2).sum(1, keepdim=True)
                + self.embedding.weight.pow(2).sum(1)
                - 2 * z @ self.embedding.weight.T
            )
            indices = distances.argmin(dim=1)
            z_q = self.embedding(indices)
            codebook_loss = F.mse_loss(z_q.detach(), z)
            commitment_loss = F.mse_loss(z_q, z.detach())
            loss = codebook_loss + self.commitment_cost * commitment_loss
            z_q_st = z + (z_q - z).detach()
            return z_q_st, indices, loss

    class VQVAETokenizer(nn.Module):
        """Full VQ-VAE tokenizer used in the §4.4 forecasting head."""

        def __init__(
            self,
            input_dim: int = 5,
            latent_dim: int = 16,
            n_tokens: int = 128,
            hidden_dim: int = 64,
        ):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, latent_dim),
            )
            self.vq = TorchVectorQuantizer(n_tokens, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
            )

        def forward(self, x):
            z = self.encoder(x)
            z_q, indices, vq_loss = self.vq(z)
            x_recon = self.decoder(z_q)
            recon_loss = F.mse_loss(x_recon, x)
            return x_recon, indices, recon_loss + vq_loss

        def tokenize(self, x):
            with torch.no_grad():
                z = self.encoder(x)
                _, indices, _ = self.vq(z)
            return indices


def vocabulary_collapse_curve(
    token_sequences_by_kappa: Dict[float, np.ndarray], n_tokens: Optional[int] = None
) -> Dict[str, np.ndarray]:
    """V_eff at each κ value (legacy D3 helper; uses FSQ-backed ``effective_vocabulary``)."""
    kappas = sorted(token_sequences_by_kappa.keys())
    v_effs: list[float] = []
    for kappa in kappas:
        tokens = token_sequences_by_kappa[kappa]
        v_effs.append(float(effective_vocabulary(tokens, n_tokens)))
    v_eff_arr = np.asarray(v_effs, dtype=float)
    collapse_kappa: Optional[float] = None
    if len(v_eff_arr) > 2:
        dv = np.diff(v_eff_arr)
        collapse_idx = int(np.argmin(dv))
        collapse_kappa = float(kappas[collapse_idx + 1])
    return {
        "kappa": np.asarray(kappas, dtype=float),
        "v_eff": v_eff_arr,
        "collapse_kappa": collapse_kappa,
        "max_v_eff": float(v_eff_arr.max()) if v_eff_arr.size else float("nan"),
        "min_v_eff": float(v_eff_arr.min()) if v_eff_arr.size else float("nan"),
    }
