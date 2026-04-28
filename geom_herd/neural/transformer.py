"""
geom_herd/neural/transformer.py  (v2 — AdaLN-Zero conditioning)

Replaces the old input-additive geo injection with AdaLN-Zero
(adaptive layer norm, zero-initialized). Same config, same heads,
same forward signature — plug-compatible with the existing training
and eval scripts.

Why AdaLN-Zero instead of additive?

The previous mechanism:
    x = token_embed + pos_embed + Linear(geo)
injected geo with non-zero weights at step 0, so the geo stream is
RANDOM NOISE at initialization. The optimizer must first learn to
suppress that noise before any useful routing, giving the blind
baseline a head start — which is exactly what we observed
(blind 3.7167 vs conditioned 3.7622).

AdaLN-Zero (DiT, Peebles & Xie 2023) fixes this:
  - Geo controls a per-block scale/shift/gate on attention and FFN outputs
  - The final linear of the geo MLP is initialized to ZERO
  - At step 0, scale=0, shift=0, gate=0 → block output is IDENTITY
  - The conditioned model starts exactly equal to the blind model
  - Any improvement is purely from learned use of the geo signal

This is the canonical conditioning mechanism for conditional
generative transformers. Matches the README C3 spec.

Drop-in usage
-------------
Replace geom_herd/neural/transformer.py with this file. The public
API (TransformerConfig, CurvatureConditionedTransformer, HAS_TORCH)
is preserved, so train_transformer_real.py and view_result.py
continue to work unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


# ---------------------------------------------------------------------------
@dataclass
class TransformerConfig:
    vocab_size: int = 352
    d_model:    int = 384
    n_heads:    int = 8
    n_layers:   int = 6
    d_ff:       int = 1536
    max_seq_len:int = 384
    dropout:    float = 0.1
    geo_dim:    int = 5
    n_coarse:   int = 64
    n_fine:     int = 256
    n_action:   int = 32


# NumPy inference-only version kept here as a stub for back-compat.
# The actual work happens in the torch class below.
class Transformer:
    """NumPy inference stub — kept only for backwards compatibility
    with existing NumPy call sites. Not used in training."""
    def __init__(self, config: TransformerConfig = None):
        self.config = config or TransformerConfig()


if HAS_TORCH:

    # -----------------------------------------------------------------------
    # AdaLN-Zero building blocks
    # -----------------------------------------------------------------------
    def modulate(x: "torch.Tensor", shift: "torch.Tensor", scale: "torch.Tensor") -> "torch.Tensor":
        """DiT-style FiLM: y = x * (1 + scale) + shift.

        x     : (B, T, D)
        shift : (B, T, D) — or (B, 1, D) for broadcast
        scale : (B, T, D)
        """
        return x * (1.0 + scale) + shift

    class AdaLNBlock(nn.Module):
        """One transformer block with AdaLN-Zero conditioning on a per-token
        geo vector. Self-attention is causal (for autoregressive next-token)."""

        def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float,
                     geo_dim: int):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
            self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
            self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                               batch_first=True)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout),
            )
            # Geo → 6 modulation signals per token: (shift1, scale1, gate1, shift2, scale2, gate2)
            # One for attention pre-norm and gate, one for FFN pre-norm and gate.
            self.geo_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(geo_dim, 6 * d_model, bias=True),
            )
            # CRITICAL: zero-init the final linear so the block starts as identity.
            nn.init.zeros_(self.geo_mlp[-1].weight)
            nn.init.zeros_(self.geo_mlp[-1].bias)

        def forward(self, x: "torch.Tensor", geo: "torch.Tensor",
                    causal_mask: "torch.Tensor") -> "torch.Tensor":
            # geo: (B, T, geo_dim)
            shift1, scale1, gate1, shift2, scale2, gate2 = \
                self.geo_mlp(geo).chunk(6, dim=-1)  # each (B, T, D)

            # Attention sub-block
            h = modulate(self.norm1(x), shift1, scale1)
            attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
            x = x + gate1 * attn_out

            # FFN sub-block
            h = modulate(self.norm2(x), shift2, scale2)
            x = x + gate2 * self.ffn(h)
            return x

    # -----------------------------------------------------------------------
    # Main model
    # -----------------------------------------------------------------------
    class CurvatureConditionedTransformer(nn.Module):
        """Causal transformer with AdaLN-Zero conditioning on a per-token geo vector.

        Forward signature is unchanged from v1:
            (logits_c, logits_f, logits_a)            if targets is None
            (logits_c, logits_f, logits_a, loss)      if targets is given

        geo_features may be:
          - None           : acts as a zero vector (fully blind, same as v1 blind path)
          - (B, T, G)      : per-token geo (preferred)
          - (B, n_geo, G)  : legacy layout; we repeat-interleave to (B, T, G)
        """

        def __init__(self, config: TransformerConfig = None):
            super().__init__()
            c = config or TransformerConfig()
            self.config = c

            self.token_embed = nn.Embedding(c.vocab_size, c.d_model)
            self.pos_embed   = nn.Embedding(c.max_seq_len, c.d_model)
            self.drop = nn.Dropout(c.dropout)

            self.blocks = nn.ModuleList([
                AdaLNBlock(c.d_model, c.n_heads, c.d_ff, c.dropout, c.geo_dim)
                for _ in range(c.n_layers)
            ])

            # Final norm with AdaLN — also zero-init its scale/shift so at step 0
            # the output is exactly LayerNorm(x).
            self.final_norm = nn.LayerNorm(c.d_model, elementwise_affine=False)
            self.final_mod = nn.Sequential(
                nn.SiLU(),
                nn.Linear(c.geo_dim, 2 * c.d_model, bias=True),
            )
            nn.init.zeros_(self.final_mod[-1].weight)
            nn.init.zeros_(self.final_mod[-1].bias)

            self.head_coarse = nn.Linear(c.d_model, c.n_coarse)
            self.head_fine   = nn.Linear(c.d_model, c.n_fine)
            self.head_action = nn.Linear(c.d_model, c.n_action)

            # Small, stable init for token / pos embeddings
            nn.init.normal_(self.token_embed.weight, std=0.02)
            nn.init.normal_(self.pos_embed.weight,   std=0.02)

        # -------- helpers --------
        def _align_geo(self, geo: "Optional[torch.Tensor]", B: int, T: int,
                       device) -> "torch.Tensor":
            """Coerce any supported geo input layout to (B, T, geo_dim)."""
            if geo is None:
                return torch.zeros(B, T, self.config.geo_dim, device=device)
            if geo.dim() == 3 and geo.shape[1] == T:
                return geo
            if geo.dim() == 3:
                # Legacy: (B, n_geo, G) where n_geo = ceil(T / 3). Repeat to T.
                n_geo = geo.shape[1]
                reps = (T + n_geo - 1) // n_geo
                return geo.repeat_interleave(reps, dim=1)[:, :T, :]
            raise ValueError(f"unsupported geo shape {tuple(geo.shape)}")

        # -------- forward --------
        def forward(self, tokens: "torch.Tensor",
                    geo_features: "Optional[torch.Tensor]" = None,
                    targets: "Optional[torch.Tensor]" = None):
            B, T = tokens.shape
            device = tokens.device

            pos = torch.arange(T, device=device)
            x = self.token_embed(tokens) + self.pos_embed(pos)
            x = self.drop(x)

            geo = self._align_geo(geo_features, B, T, device)

            # Causal mask: upper-triangular, -inf above diagonal
            causal = torch.triu(
                torch.full((T, T), float("-inf"), device=device), diagonal=1
            )

            for blk in self.blocks:
                x = blk(x, geo, causal)

            # Final AdaLN
            shift, scale = self.final_mod(geo).chunk(2, dim=-1)
            x = modulate(self.final_norm(x), shift, scale)

            logits_c = self.head_coarse(x)
            logits_f = self.head_fine(x)
            logits_a = self.head_action(x)

            if targets is not None:
                loss = F.cross_entropy(
                    logits_c[:, :-1].reshape(-1, self.config.n_coarse),
                    targets[:, 1:].reshape(-1).clamp(0, self.config.n_coarse - 1),
                )
                return logits_c, logits_f, logits_a, loss

            return logits_c, logits_f, logits_a


# ---------------------------------------------------------------------------
# Preset configs for experiments/run_transformer.py parity.
# ---------------------------------------------------------------------------
TRANSFORMER_PRESETS = {
    "small":  dict(d_model=128, n_heads=4, n_layers=4, d_ff=512,  max_seq_len=256,
                   seq_len=256, n_sequences=300,  n_epochs=4,  batch_size=16, lr=3e-4),
    "medium": dict(d_model=256, n_heads=8, n_layers=6, d_ff=1024, max_seq_len=384,
                   seq_len=384, n_sequences=600,  n_epochs=5,  batch_size=12, lr=3e-4),
    "large":  dict(d_model=384, n_heads=8, n_layers=6, d_ff=1536, max_seq_len=384,
                   seq_len=384, n_sequences=900,  n_epochs=6,  batch_size=12, lr=3e-4),
}

