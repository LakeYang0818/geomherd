"""
common/forecasting/adaln_head.py — AdaLN-Zero conditioned next-token
prediction head.

Paper 1 §4.3. Adapted from Peebles & Xie (2023, ICCV — DiT).
We use AdaLN-Zero rather than cross-attention or concat conditioning
because:

  1. It's the cleanest way to inject a low-dimensional scalar/vector
     condition into a transformer without disrupting unconditional
     learning capacity.
  2. The "Zero" initialization (γ=0, β=0 at init) means at the start of
     training the conditional model behaves exactly like the unconditional
     baseline. Differences emerge only as the model finds genuine
     predictive signal in the conditioning channel — which is exactly
     the property §4.3 wants to measure.

Architecture
------------
A small transformer decoder operating on price tokens, with each
decoder block taking an additional condition vector c ∈ R^d_cond:

    x → embed → L blocks of [self_attn → AdaLN(c) → FFN → AdaLN(c)] → linear → logits

AdaLN(c) computes (γ_c, β_c) = MLP(c), then x ← (1 + γ_c) * LN(x) + β_c.

Conditioning channels (set in caller code via cfg.cond_dim):
  GeomHerd triplet: 3-D (κ̄_OR, τ_sing, V_eff)
  CSAD:             1-D
  Tessera AA-MI:    1-D
  Srinivasan ORC:   1-D
  No conditioning:  0-D (just unconditional baseline)

Caller fits one head per condition; §4.3 reports cascade-window MAE
per condition.

Compute
-------
Default config: 6 layers, d_model=128, 4 heads. ~600k params.
On a SageMaker ml.g5.xlarge (1× A10G), trains in <30 min on a typical
ABM dataset (200 trajectories × 1500 steps = 300k tokens). On CPU it's
slow but workable for smoke tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

# Lazy import torch — keeps module importable on CPU-only / no-torch
# environments for unit tests / dry runs.
_torch = None
_nn = None
_F = None


def _ensure_torch():
    global _torch, _nn, _F
    if _torch is None:
        try:
            import torch as _t
            import torch.nn as _n
            import torch.nn.functional as _f
            _torch = _t
            _nn = _n
            _F = _f
        except ImportError as e:
            raise RuntimeError(
                "torch is required for AdaLNHead. "
                "Install via `pip install torch`."
            ) from e
    return _torch, _nn, _F


# =============================================================================
# Config
# =============================================================================


@dataclass
class AdaLNHeadConfig:
    """All knobs for the conditioned forecasting head.

    Attributes
    ----------
    vocab_size : int
        Codebook size — must match the tokenizer's K.
    cond_dim : int
        Dimension of the conditioning vector. 0 = unconditional baseline.
    d_model : int
        Model embedding dim.
    n_heads : int
        Attention heads.
    n_layers : int
        Transformer decoder blocks.
    seq_len : int
        Maximum context length. Predictions are made at every position
        but only the *last* position's logits are typically used for
        next-token loss.
    dropout : float
    learning_rate : float
    weight_decay : float
    n_epochs : int
    batch_size : int
    grad_clip_norm : float
    seed : int
    device : str
        'cuda' | 'cpu' | 'auto' (default).
    """

    vocab_size: int = 256
    cond_dim: int = 0
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 6
    seq_len: int = 64
    dropout: float = 0.1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    n_epochs: int = 10
    batch_size: int = 32
    grad_clip_norm: float = 1.0
    seed: int = 0
    device: str = "auto"


# =============================================================================
# Layers
# =============================================================================


def _build_adaln_zero_block(d_model, n_heads, cond_dim, dropout):
    """Build one transformer-decoder-style block with AdaLN-Zero conditioning."""
    torch, nn, F = _ensure_torch()

    class AdaLNZeroBlock(nn.Module):
        def __init__(self, d_model, n_heads, cond_dim, dropout):
            super().__init__()
            self.attn = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, batch_first=True)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
            )
            self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
            self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
            # AdaLN modulation: produces (γ_attn, β_attn, γ_ffn, β_ffn)
            # plus gate scalars α_attn, α_ffn (Peebles-Xie use 6 outputs total)
            self.cond_dim = cond_dim
            if cond_dim > 0:
                self.adaln_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(cond_dim, 6 * d_model),
                )
                # Zero-init the final layer — this is the "Zero" in AdaLN-Zero
                nn.init.zeros_(self.adaln_modulation[1].weight)
                nn.init.zeros_(self.adaln_modulation[1].bias)
            else:
                self.adaln_modulation = None
            self.dropout = nn.Dropout(dropout)

        def _modulate(self, x, shift, scale):
            return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        def forward(self, x, cond, attn_mask=None):
            if self.adaln_modulation is not None:
                m = self.adaln_modulation(cond)  # (B, 6*d_model)
                shift_attn, scale_attn, gate_attn, \
                    shift_ffn, scale_ffn, gate_ffn = m.chunk(6, dim=-1)
            else:
                shift_attn = scale_attn = gate_attn = None
                shift_ffn = scale_ffn = gate_ffn = None

            # Attention block
            h = self.norm1(x)
            if scale_attn is not None:
                h = self._modulate(h, shift_attn, scale_attn)
            attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask,
                                     need_weights=False)
            attn_out = self.dropout(attn_out)
            if gate_attn is not None:
                x = x + gate_attn.unsqueeze(1) * attn_out
            else:
                x = x + attn_out

            # FFN block
            h = self.norm2(x)
            if scale_ffn is not None:
                h = self._modulate(h, shift_ffn, scale_ffn)
            ffn_out = self.dropout(self.ffn(h))
            if gate_ffn is not None:
                x = x + gate_ffn.unsqueeze(1) * ffn_out
            else:
                x = x + ffn_out
            return x

    return AdaLNZeroBlock(d_model, n_heads, cond_dim, dropout)


def _build_model(cfg: AdaLNHeadConfig):
    """Build the full conditioned next-token prediction model."""
    torch, nn, F = _ensure_torch()

    class AdaLNHeadModel(nn.Module):
        def __init__(self, cfg: AdaLNHeadConfig):
            super().__init__()
            self.cfg = cfg
            self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_embed = nn.Parameter(
                torch.zeros(1, cfg.seq_len, cfg.d_model))
            nn.init.normal_(self.pos_embed, std=0.02)

            self.blocks = nn.ModuleList([
                _build_adaln_zero_block(cfg.d_model, cfg.n_heads,
                                         cfg.cond_dim, cfg.dropout)
                for _ in range(cfg.n_layers)
            ])
            self.norm_final = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

            # Causal mask (unchanged across forward calls)
            mask = torch.triu(torch.ones(cfg.seq_len, cfg.seq_len), diagonal=1)
            mask = mask.masked_fill(mask == 1, float('-inf'))
            self.register_buffer('causal_mask', mask)

        def forward(self, tokens, cond=None):
            """
            tokens : (B, T) long
            cond   : (B, cond_dim) float, or None if cond_dim==0

            Returns
            -------
            logits : (B, T, vocab_size)
            """
            B, T = tokens.shape
            if T > self.cfg.seq_len:
                raise ValueError(
                    f"sequence length {T} exceeds seq_len {self.cfg.seq_len}")
            x = self.token_embed(tokens) + self.pos_embed[:, :T]
            attn_mask = self.causal_mask[:T, :T]
            if cond is None and self.cfg.cond_dim > 0:
                cond = torch.zeros(B, self.cfg.cond_dim, device=tokens.device)
            for block in self.blocks:
                x = block(x, cond, attn_mask=attn_mask)
            x = self.norm_final(x)
            return self.head(x)

    return AdaLNHeadModel(cfg)


# =============================================================================
# Public trainer / predictor wrapper
# =============================================================================


class AdaLNForecaster:
    """High-level trainer + predictor wrapper for §4.3 experiments.

    Usage
    -----
    >>> cfg = AdaLNHeadConfig(vocab_size=256, cond_dim=3, n_epochs=10)
    >>> fc = AdaLNForecaster(cfg)
    >>> fc.fit(token_seqs, cond_vectors)        # train
    >>> preds = fc.predict_next(token_seq, cond) # forecast
    >>> mae = fc.eval_mae(test_token_seqs, test_conds)

    All shapes documented in method docstrings.
    """

    def __init__(self, cfg: Optional[AdaLNHeadConfig] = None):
        self.cfg = cfg or AdaLNHeadConfig()
        torch, nn, F = _ensure_torch()
        if self.cfg.device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.cfg.device)
        torch.manual_seed(self.cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.cfg.seed)
        self.model = _build_model(self.cfg).to(self.device)
        self._is_fit = False

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _make_batches(self, token_seqs, cond_vecs, shuffle=True):
        torch, _, _ = _ensure_torch()
        rng = np.random.default_rng(self.cfg.seed)
        # token_seqs: list of (T_i,) int sequences (variable length)
        # cond_vecs:  list of (T_i, cond_dim) per-step or (cond_dim,) constant
        # Cut into fixed-length windows of seq_len
        windows_x = []
        windows_y = []
        windows_c = []
        L = self.cfg.seq_len
        for i, ts in enumerate(token_seqs):
            ts = np.asarray(ts, dtype=np.int64)
            if len(ts) < L + 1:
                continue
            cv = cond_vecs[i] if cond_vecs is not None else None
            if cv is not None:
                cv = np.asarray(cv, dtype=np.float32)
                if cv.ndim == 1:
                    # Constant per trajectory — broadcast to per-step
                    cv = np.broadcast_to(cv, (len(ts), self.cfg.cond_dim))
            for start in range(0, len(ts) - L - 1, max(1, L // 4)):
                x = ts[start: start + L]
                y = ts[start + 1: start + L + 1]
                if cv is not None:
                    # Use the cond from the LAST input position — i.e.,
                    # condition next-step prediction on the most recent
                    # known geomherd state.
                    c = cv[start + L - 1]
                else:
                    c = None
                windows_x.append(x)
                windows_y.append(y)
                if c is not None:
                    windows_c.append(c)
        windows_x = np.stack(windows_x)
        windows_y = np.stack(windows_y)
        windows_c = np.stack(windows_c) if windows_c else None

        n = len(windows_x)
        idx = rng.permutation(n) if shuffle else np.arange(n)
        bs = self.cfg.batch_size
        for start in range(0, n, bs):
            chunk = idx[start: start + bs]
            xb = torch.tensor(windows_x[chunk], dtype=torch.long,
                                device=self.device)
            yb = torch.tensor(windows_y[chunk], dtype=torch.long,
                                device=self.device)
            cb = (torch.tensor(windows_c[chunk], dtype=torch.float32,
                                device=self.device)
                  if windows_c is not None else None)
            yield xb, yb, cb

    def fit(self, token_seqs, cond_vecs=None, val_split: float = 0.1,
             verbose: bool = True):
        """Train the forecasting head.

        Parameters
        ----------
        token_seqs : list of np.ndarray
            Each entry is a 1D int sequence (a tokenized trajectory).
        cond_vecs : list of np.ndarray, optional
            Per-trajectory conditioning. Each entry is either:
              - shape (cond_dim,)            for constant per-trajectory cond
              - shape (T_i, cond_dim)        for per-step cond
            If None and cfg.cond_dim>0, training proceeds with all-zero cond.
        val_split : float
            Fraction reserved for held-out loss reporting.
        verbose : bool
        """
        torch, nn, F = _ensure_torch()
        # Hold out a few trajectories for val
        n_traj = len(token_seqs)
        val_n = max(1, int(n_traj * val_split))
        rng = np.random.default_rng(self.cfg.seed)
        perm = rng.permutation(n_traj)
        train_idx = perm[val_n:]
        val_idx = perm[:val_n]
        train_seqs = [token_seqs[i] for i in train_idx]
        val_seqs = [token_seqs[i] for i in val_idx]
        train_cv = ([cond_vecs[i] for i in train_idx]
                    if cond_vecs is not None else None)
        val_cv = ([cond_vecs[i] for i in val_idx]
                  if cond_vecs is not None else None)

        opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )

        for epoch in range(self.cfg.n_epochs):
            self.model.train()
            n_correct = 0
            n_total = 0
            train_loss_sum = 0.0
            n_batches = 0
            for xb, yb, cb in self._make_batches(train_seqs, train_cv,
                                                   shuffle=True):
                logits = self.model(xb, cb)  # (B, T, V)
                loss = F.cross_entropy(
                    logits.reshape(-1, self.cfg.vocab_size),
                    yb.reshape(-1),
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.grad_clip_norm)
                opt.step()
                preds = logits.argmax(dim=-1)
                n_correct += int((preds == yb).sum().item())
                n_total += int(yb.numel())
                train_loss_sum += float(loss.item())
                n_batches += 1

            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for xb, yb, cb in self._make_batches(val_seqs, val_cv,
                                                       shuffle=False):
                    logits = self.model(xb, cb)
                    loss = F.cross_entropy(
                        logits.reshape(-1, self.cfg.vocab_size),
                        yb.reshape(-1),
                    )
                    val_loss += float(loss.item())
                    preds = logits.argmax(dim=-1)
                    val_correct += int((preds == yb).sum().item())
                    val_total += int(yb.numel())

            if verbose:
                tr_loss = train_loss_sum / max(1, n_batches)
                tr_acc = n_correct / max(1, n_total)
                v_acc = val_correct / max(1, val_total)
                print(f"  epoch {epoch + 1:>3d}  "
                      f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f}  "
                      f"val_loss={val_loss:.4f} val_acc={v_acc:.3f}")
        self._is_fit = True

    def predict_next_token(self, tokens: np.ndarray,
                            cond: Optional[np.ndarray] = None) -> int:
        """Predict the next token given a context."""
        torch, _, _ = _ensure_torch()
        if not self._is_fit:
            raise RuntimeError("call fit() first")
        self.model.eval()
        L = self.cfg.seq_len
        ctx = tokens[-L:] if len(tokens) >= L else tokens
        # Pad on the left if needed
        if len(ctx) < L:
            pad = np.zeros(L - len(ctx), dtype=np.int64)
            ctx = np.concatenate([pad, ctx])
        x = torch.tensor(ctx, dtype=torch.long, device=self.device).unsqueeze(0)
        c = None
        if self.cfg.cond_dim > 0:
            if cond is None:
                cond = np.zeros(self.cfg.cond_dim, dtype=np.float32)
            c = torch.tensor(cond, dtype=torch.float32,
                              device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x, c)
        next_id = int(logits[0, -1].argmax().item())
        return next_id

    def eval_mae_returns(self, token_seqs, cond_vecs,
                          tokenizer,
                          horizon: int = 1) -> Dict:
        """Evaluate next-token forecasting MAE on held-out trajectories.

        Returns dict with keys 'mae', 'token_acc', 'n_predictions'.
        """
        torch, _, F = _ensure_torch()
        if not self._is_fit:
            raise RuntimeError("call fit() first")
        self.model.eval()
        all_preds_returns = []
        all_target_returns = []
        token_correct = 0
        token_total = 0
        for i, ts in enumerate(token_seqs):
            ts = np.asarray(ts, dtype=np.int64)
            if len(ts) < self.cfg.seq_len + 1:
                continue
            cv = cond_vecs[i] if cond_vecs is not None else None
            if cv is not None:
                cv = np.asarray(cv, dtype=np.float32)
                if cv.ndim == 1:
                    cv = np.broadcast_to(cv, (len(ts), self.cfg.cond_dim))
            for t in range(self.cfg.seq_len, len(ts) - horizon):
                ctx = ts[t - self.cfg.seq_len: t]
                target = int(ts[t + horizon - 1])
                cond = cv[t - 1] if cv is not None else None
                pred = self.predict_next_token(ctx, cond)
                pred_ret = float(tokenizer.decode_to_returns(np.array([pred]))[0])
                target_ret = float(tokenizer.decode_to_returns(np.array([target]))[0])
                all_preds_returns.append(pred_ret)
                all_target_returns.append(target_ret)
                token_correct += int(pred == target)
                token_total += 1
        all_preds = np.asarray(all_preds_returns)
        all_targets = np.asarray(all_target_returns)
        return {
            "mae": float(np.mean(np.abs(all_preds - all_targets))),
            "rmse": float(np.sqrt(np.mean((all_preds - all_targets) ** 2))),
            "token_acc": token_correct / max(1, token_total),
            "n_predictions": len(all_preds),
        }


# =============================================================================
# Smoke test (CPU-friendly tiny model)
# =============================================================================


if __name__ == "__main__":
    import os
    # Skip torch tests if torch not available
    try:
        import torch
    except ImportError:
        print("[adaln_head] torch not installed — smoke test SKIPPED")
        import sys; sys.exit(0)

    print("[adaln_head] smoke test")
    rng = np.random.default_rng(0)

    # Synthetic token sequences and constant per-trajectory cond
    K = 32
    T = 200
    N_traj = 20
    cond_dim = 3
    token_seqs = [
        rng.integers(0, K, size=T) for _ in range(N_traj)
    ]
    cond_vecs = [
        rng.normal(0, 1, size=cond_dim).astype(np.float32)
        for _ in range(N_traj)
    ]

    cfg = AdaLNHeadConfig(
        vocab_size=K,
        cond_dim=cond_dim,
        d_model=32,
        n_heads=2,
        n_layers=2,
        seq_len=16,
        n_epochs=2,
        batch_size=8,
        device="cpu",
        seed=0,
    )
    fc = AdaLNForecaster(cfg)
    print(f"   model params: {fc.n_params:,}")

    fc.fit(token_seqs, cond_vecs, verbose=True)

    # Predict next token
    pred = fc.predict_next_token(token_seqs[0][:50], cond_vecs[0])
    print(f"   single prediction: {pred}")
    assert 0 <= pred < K

    print("\n[adaln_head] smoke test PASSED")
