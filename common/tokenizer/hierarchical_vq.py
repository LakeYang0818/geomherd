"""
Joint Price + Action + Curvature Tokenization (Contribution C3)
================================================================
Extends Kronos-style hierarchical VQ tokenization to ABM multi-channel data.

Key innovation: V_eff = exp(H(p)) collapses at phase transition — an
information-theoretic signature of herding.

Components:
  - VectorQuantizer: standard VQ with EMA codebook updates
  - HierarchicalTokenizer: coarse + fine price tokens + action tokens
  - VocabularyCollapse: V_eff metric as herding index
"""

import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ============================================================
# NUMPY-ONLY IMPLEMENTATION (works without PyTorch)
# ============================================================


@dataclass
class TokenizerConfig:
    """Configuration for the hierarchical tokenizer."""

    n_coarse_tokens: int = 64  # Coarse codebook size
    n_fine_tokens: int = 256  # Fine codebook size
    n_action_tokens: int = 32  # Action codebook size
    latent_dim: int = 16  # Latent embedding dimension
    input_dim_price: int = 5  # OHLCV
    input_dim_action: int = 5  # (frac_buy, frac_sell, cluster_size, mean_curv, herding_idx)
    ema_decay: float = 0.99  # EMA decay for codebook updates
    commitment_cost: float = 0.25


class NumpyVectorQuantizer:
    """
    Vector Quantizer using numpy (no PyTorch needed).

    Maintains a codebook of K vectors. For each input z,
    finds nearest codebook entry: c = argmin_k ||z - e_k||^2.
    Updates codebook via EMA.
    """

    def __init__(self, n_embeddings: int, embedding_dim: int, ema_decay: float = 0.99):
        self.K = n_embeddings
        self.D = embedding_dim
        self.decay = ema_decay

        # Initialize codebook with random unit vectors
        self.embeddings = np.random.randn(n_embeddings, embedding_dim)
        self.embeddings /= np.linalg.norm(self.embeddings, axis=1, keepdims=True).clip(min=1e-8)

        # EMA statistics
        self.ema_count = np.ones(n_embeddings)
        self.ema_weight = self.embeddings.copy()

    def quantize(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Quantize input z to nearest codebook entry.

        Parameters
        ----------
        z : array (..., D)

        Returns
        -------
        z_q : quantized vectors (..., D)
        indices : codebook indices (...)
        distances : distances to nearest entry (...)
        """
        flat_z = z.reshape(-1, self.D)

        # Compute distances: ||z - e_k||^2 = ||z||^2 + ||e||^2 - 2*z·e
        z_sq = np.sum(flat_z**2, axis=1, keepdims=True)
        e_sq = np.sum(self.embeddings**2, axis=1, keepdims=True).T
        dots = flat_z @ self.embeddings.T
        distances = z_sq + e_sq - 2 * dots

        indices = np.argmin(distances, axis=1)
        z_q = self.embeddings[indices]
        min_distances = distances[np.arange(len(indices)), indices]

        # Reshape back
        z_q = z_q.reshape(z.shape)
        indices = indices.reshape(z.shape[:-1])
        min_distances = min_distances.reshape(z.shape[:-1])

        return z_q, indices, min_distances

    def update_codebook(self, z: np.ndarray, indices: np.ndarray):
        """Update codebook via EMA."""
        flat_z = z.reshape(-1, self.D)
        flat_idx = indices.reshape(-1)

        # Count assignments
        counts = np.bincount(flat_idx, minlength=self.K).astype(float)

        # Sum of assigned vectors
        sums = np.zeros((self.K, self.D))
        for k in range(self.K):
            mask = flat_idx == k
            if np.any(mask):
                sums[k] = flat_z[mask].sum(axis=0)

        # EMA update
        self.ema_count = self.decay * self.ema_count + (1 - self.decay) * counts
        self.ema_weight = self.decay * self.ema_weight + (1 - self.decay) * sums

        # Normalize
        n = self.ema_count.clip(min=1e-5)
        self.embeddings = self.ema_weight / n[:, np.newaxis]


class SimpleEncoder:
    """Simple linear encoder: x → z."""

    def __init__(self, input_dim: int, latent_dim: int):
        self.W = np.random.randn(input_dim, latent_dim) * 0.1
        self.b = np.zeros(latent_dim)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x @ self.W + self.b)


class HierarchicalTokenizer:
    """
    Hierarchical tokenizer producing (coarse, fine, action) token triples.

    Input per timestep:
      price_features: (o, h, l, c, v) normalized
      action_features: (frac_buy, frac_sell, cluster_size, mean_curv, herding_idx)

    Output: token triple (c_t, f_t, a_t) ∈ {0..K_c-1} × {0..K_f-1} × {0..K_a-1}
    """

    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
        c = self.config

        # Encoders
        self.price_encoder = SimpleEncoder(c.input_dim_price, c.latent_dim)
        self.action_encoder = SimpleEncoder(c.input_dim_action, c.latent_dim)

        # Codebooks
        self.coarse_vq = NumpyVectorQuantizer(c.n_coarse_tokens, c.latent_dim // 2, c.ema_decay)
        self.fine_vq = NumpyVectorQuantizer(c.n_fine_tokens, c.latent_dim // 2, c.ema_decay)
        self.action_vq = NumpyVectorQuantizer(c.n_action_tokens, c.latent_dim, c.ema_decay)

    def normalize_price(self, ohlcv: np.ndarray) -> np.ndarray:
        """Normalize OHLCV: x̃ = ((o-c)/c, (h-c)/c, (l-c)/c, 0, v/v̄)."""
        T = ohlcv.shape[0]
        c = ohlcv[:, 3].clip(min=1e-8)  # Close
        v_mean = np.mean(ohlcv[:, 4]).clip(min=1e-8)

        normalized = np.column_stack(
            [
                (ohlcv[:, 0] - c) / c,  # (open-close)/close
                (ohlcv[:, 1] - c) / c,  # (high-close)/close
                (ohlcv[:, 2] - c) / c,  # (low-close)/close
                np.zeros(T),  # close-close = 0
                ohlcv[:, 4] / v_mean,  # volume / mean volume
            ]
        )
        return normalized

    def tokenize(
        self,
        price_features: np.ndarray,
        action_features: Optional[np.ndarray] = None,
        update_codebook: bool = True,
    ) -> Dict:
        """
        Tokenize a sequence of price and action features.

        Returns dict with token indices and reconstruction info.
        """
        # Encode prices
        z_price = self.price_encoder.encode(price_features)

        # Split into coarse and fine
        D = z_price.shape[1]
        z_coarse = z_price[:, : D // 2]
        z_fine = z_price[:, D // 2 :]

        # Quantize
        zq_c, idx_c, dist_c = self.coarse_vq.quantize(z_coarse)
        zq_f, idx_f, dist_f = self.fine_vq.quantize(z_fine)

        if update_codebook:
            self.coarse_vq.update_codebook(z_coarse, idx_c)
            self.fine_vq.update_codebook(z_fine, idx_f)

        result = {
            "coarse_tokens": idx_c,
            "fine_tokens": idx_f,
            "recon_loss": np.mean(dist_c) + np.mean(dist_f),
        }

        # Action tokens (if provided)
        if action_features is not None:
            z_action = self.action_encoder.encode(action_features)
            zq_a, idx_a, dist_a = self.action_vq.quantize(z_action)
            if update_codebook:
                self.action_vq.update_codebook(z_action, idx_a)
            result["action_tokens"] = idx_a
            result["recon_loss"] += np.mean(dist_a)

        return result

    def build_joint_sequence(
        self, coarse: np.ndarray, fine: np.ndarray, action: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Build interleaved joint token sequence:
        T = (c₁, f₁, a₁, c₂, f₂, a₂, ...)

        Offsets: coarse [0, K_c), fine [K_c, K_c+K_f), action [K_c+K_f, K_c+K_f+K_a)
        """
        c = self.config

        coarse_offset = coarse.astype(int)
        fine_offset = fine.astype(int) + c.n_coarse_tokens

        if action is not None:
            action_offset = action.astype(int) + c.n_coarse_tokens + c.n_fine_tokens
            seq = np.column_stack([coarse_offset, fine_offset, action_offset]).ravel()
        else:
            seq = np.column_stack([coarse_offset, fine_offset]).ravel()

        return seq


# ============================================================
# VOCABULARY COLLAPSE METRIC (Contribution C3 - Novel)
# ============================================================


def effective_vocabulary(token_sequence: np.ndarray, n_tokens: int = None) -> float:
    """
    Compute effective vocabulary size:

    V_eff = exp(H(p)) = exp(-Σ p_k log p_k)

    V_eff = K when all tokens equally used (maximum diversity)
    V_eff = 1 when single token dominates (complete collapse)

    Sharp V_eff drop signals herding onset.
    """
    tokens = token_sequence.astype(int)

    if n_tokens is None:
        n_tokens = tokens.max() + 1

    counts = np.bincount(tokens, minlength=n_tokens).astype(float)
    counts = counts[counts > 0]
    probs = counts / counts.sum()

    entropy = -np.sum(probs * np.log(probs + 1e-30))
    v_eff = np.exp(entropy)

    return v_eff


def vocabulary_collapse_curve(
    token_sequences_by_kappa: Dict[float, np.ndarray], n_tokens: int = None
) -> Dict:
    """
    Compute V_eff at each κ value to identify herding onset.

    Parameters
    ----------
    token_sequences_by_kappa : dict mapping κ → token array

    Returns
    -------
    dict with kappa values and corresponding V_eff
    """
    kappas = sorted(token_sequences_by_kappa.keys())
    v_effs = []

    for kappa in kappas:
        tokens = token_sequences_by_kappa[kappa]
        v_eff = effective_vocabulary(tokens, n_tokens)
        v_effs.append(v_eff)

    v_effs = np.array(v_effs)

    # Find collapse point: largest drop in V_eff
    if len(v_effs) > 2:
        dv = np.diff(v_effs)
        collapse_idx = np.argmin(dv)  # Largest negative change
        collapse_kappa = kappas[collapse_idx + 1]
    else:
        collapse_kappa = None

    return {
        "kappa": np.array(kappas),
        "v_eff": v_effs,
        "collapse_kappa": collapse_kappa,
        "max_v_eff": v_effs.max(),
        "min_v_eff": v_effs.min(),
    }


def tokenize_abm_output(
    prices: np.ndarray,
    returns: np.ndarray,
    demands: np.ndarray = None,
    curvature_ts: np.ndarray = None,
    config: Optional[TokenizerConfig] = None,
) -> Dict:
    """
    Convenience function: tokenize ABM simulation output.

    Parameters
    ----------
    prices : array (T, n_assets) or (T,)
    returns : array (T, n_assets) or (T,)
    demands : optional array (T, n_assets) — agent demands
    curvature_ts : optional array (T,) — mean curvature time series

    Returns
    -------
    dict with tokens and V_eff
    """
    if prices.ndim == 1:
        prices = prices.reshape(-1, 1)
    if returns.ndim == 1:
        returns = returns.reshape(-1, 1)

    T, n = returns.shape

    # Construct OHLCV-like features from returns
    # (in ABM we don't have candles, so use return + price as proxy)
    price_features = np.column_stack(
        [
            returns[:, 0],  # "open-close" proxy
            np.maximum(returns[:, 0], 0),  # "high-close" proxy
            np.minimum(returns[:, 0], 0),  # "low-close" proxy
            np.zeros(T),  # close-close = 0
            np.abs(returns[:, 0]),  # "volume" proxy (|return|)
        ]
    )

    # Action features
    action_features = None
    if demands is not None and curvature_ts is not None:
        if demands.ndim == 1:
            demands = demands.reshape(-1, 1)
        T_min = min(T, len(curvature_ts), demands.shape[0])
        frac_buy = (
            np.mean(demands[:T_min] > 0, axis=1)
            if demands.shape[1] > 1
            else (demands[:T_min, 0] > 0).astype(float)
        )
        frac_sell = (
            np.mean(demands[:T_min] < 0, axis=1)
            if demands.shape[1] > 1
            else (demands[:T_min, 0] < 0).astype(float)
        )
        action_features = np.column_stack(
            [
                frac_buy,
                frac_sell,
                np.abs(demands[:T_min]).mean(axis=1)
                if demands.ndim > 1
                else np.abs(demands[:T_min, 0]),
                curvature_ts[:T_min],
                np.abs(returns[:T_min, 0]),  # herding index proxy
            ]
        )
        price_features = price_features[:T_min]

    tokenizer = HierarchicalTokenizer(config)
    result = tokenizer.tokenize(price_features, action_features)

    # Compute V_eff
    result["v_eff_coarse"] = effective_vocabulary(
        result["coarse_tokens"], config.n_coarse_tokens if config else 64
    )
    result["v_eff_fine"] = effective_vocabulary(
        result["fine_tokens"], config.n_fine_tokens if config else 256
    )
    if "action_tokens" in result:
        result["v_eff_action"] = effective_vocabulary(
            result["action_tokens"], config.n_action_tokens if config else 32
        )

    return result


# ============================================================
# PYTORCH VQ-VAE (for training with gradients)
# ============================================================

if HAS_TORCH:

    class TorchVectorQuantizer(nn.Module):
        """VQ-VAE quantizer with straight-through estimator."""

        def __init__(self, n_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25):
            super().__init__()
            self.K = n_embeddings
            self.D = embedding_dim
            self.commitment_cost = commitment_cost
            self.embedding = nn.Embedding(n_embeddings, embedding_dim)
            nn.init.uniform_(self.embedding.weight, -1 / n_embeddings, 1 / n_embeddings)

        def forward(self, z: torch.Tensor):
            # z: (B, D)
            distances = (
                z.pow(2).sum(1, keepdim=True)
                + self.embedding.weight.pow(2).sum(1)
                - 2 * z @ self.embedding.weight.T
            )
            indices = distances.argmin(dim=1)
            z_q = self.embedding(indices)

            # Losses
            codebook_loss = F.mse_loss(z_q.detach(), z)
            commitment_loss = F.mse_loss(z_q, z.detach())
            loss = codebook_loss + self.commitment_cost * commitment_loss

            # Straight-through
            z_q_st = z + (z_q - z).detach()

            return z_q_st, indices, loss

    class VQVAETokenizer(nn.Module):
        """Full VQ-VAE tokenizer with encoder-decoder."""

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


