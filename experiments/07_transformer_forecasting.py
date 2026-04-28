"""
experiments/train_transformer_real.py

Path A, step 2. Train the existing CurvatureConditionedTransformer on a
real ABM corpus built by build_abm_corpus.py.

Key differences from the current broken pipeline:
  - Reads tokens + geo features FROM DISK (not rng.integers on the fly)
  - Splits into train / val (80 / 20) by sequence
  - Reports BOTH train loss and val loss every N steps, so we can
    distinguish learning from overfitting
  - Saves a checkpoint whose config matches your existing one
  - Supports --blind flag: zeroes the geo stream for the mandatory
    curvature-blind baseline (the most important ablation)

Usage
-----
    # 1. Build the corpus (a few minutes on Mac)
    python experiments/build_abm_corpus.py --out data/abm_corpus_v1.npz

    # 2a. Train the CURVATURE-BLIND baseline (the reference to beat)
    python experiments/train_transformer_real.py \
        --corpus data/abm_corpus_v1.npz \
        --out    results/transformer_blind.pt \
        --blind

    # 2b. Train the CURVATURE-CONDITIONED model (same hparams)
    python experiments/train_transformer_real.py \
        --corpus data/abm_corpus_v1.npz \
        --out    results/transformer_cond.pt

    # 2c. Compare:
    #   val_coarse_CE_cond   should be  < val_coarse_CE_blind
    #   both should be       <  4.16    (ln(64) random baseline)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geom_herd.neural.transformer as tmod  # type: ignore


# ---------------------------------------------------------------------------
def pick_device(requested: str) -> str:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return requested


def split_corpus(tokens: np.ndarray, geo: np.ndarray, val_frac: float, seed: int):
    """Sequence-level random split. We do NOT shuffle positions within a sequence."""
    n = len(tokens)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(round(val_frac * n)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return (tokens[train_idx], geo[train_idx]), (tokens[val_idx], geo[val_idx])


def batches(tokens: np.ndarray, geo: np.ndarray, batch_size: int, rng: np.random.Generator):
    """Yield minibatches in random order, one pass per call (one epoch)."""
    n = len(tokens)
    order = rng.permutation(n)
    for i in range(0, n - batch_size + 1, batch_size):
        sel = order[i : i + batch_size]
        yield tokens[sel], geo[sel]


@torch.no_grad()
def eval_val(model, tokens_v: np.ndarray, geo_v: np.ndarray, device: str, batch_size: int) -> dict:
    model.eval()
    losses, accs, n_tok = [], [], 0
    for i in range(0, len(tokens_v), batch_size):
        t = torch.from_numpy(tokens_v[i : i + batch_size]).long().to(device)
        g = torch.from_numpy(geo_v[i : i + batch_size]).float().to(device)
        _, _, _, loss = model(t, g, targets=t)
        logits_c, _, _ = model(t, g)
        preds = logits_c[:, :-1].argmax(dim=-1)
        tgt = t[:, 1:].clamp(0, model.config.n_coarse - 1)
        acc = (preds == tgt).float().mean().item()
        losses.append(float(loss.item()))
        accs.append(float(acc))
        n_tok += t.numel()
    model.train()
    return {"loss": float(np.mean(losses)), "acc": float(np.mean(accs)), "n_tokens": n_tok}


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out",    type=Path, default=Path("results/transformer_real.pt"))
    ap.add_argument("--preset", default="large", choices=["small", "medium", "large"])
    ap.add_argument("--blind",  action="store_true",
                    help="Zero out the geo stream (curvature-blind baseline ablation)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not tmod.HAS_TORCH:
        raise SystemExit("PyTorch is required: pip install torch")

    device = pick_device(args.device)
    print(f"device = {device}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # ----- load corpus -------------------------------------------------------
    print(f"loading {args.corpus} ...")
    d = np.load(args.corpus, allow_pickle=True)
    tokens = d["tokens"]   # (n_seq, seq_len) int64
    geo    = d["geo"]      # (n_seq, seq_len, 5) float32
    print(f"  tokens: {tokens.shape}   geo: {geo.shape}")
    if args.blind:
        print("  [BLIND] zeroing geo stream for baseline ablation")
        geo = np.zeros_like(geo)

    (train_t, train_g), (val_t, val_g) = split_corpus(tokens, geo, args.val_frac, args.seed)
    print(f"  train: {len(train_t)} seqs   val: {len(val_t)} seqs")

    # ----- build model -------------------------------------------------------
    from geom_herd.neural.transformer import TransformerConfig
    # Use the preset dimensions your code already uses
    if hasattr(tmod, "TRANSFORMER_PRESETS"):
        p = tmod.TRANSFORMER_PRESETS[args.preset]
    else:
        # Fallback: match the large preset you already shipped.
        p = {"d_model": 384, "n_heads": 8, "n_layers": 6, "d_ff": 1536, "max_seq_len": 384}
    cfg = TransformerConfig(
        d_model=p["d_model"], n_heads=p["n_heads"], n_layers=p["n_layers"],
        d_ff=p["d_ff"], max_seq_len=max(p["max_seq_len"], tokens.shape[1]),
        dropout=0.1,
    )
    # Sanity: corpus seq_len must fit model context.
    assert tokens.shape[1] <= cfg.max_seq_len, (
        f"corpus seq_len {tokens.shape[1]} exceeds model max_seq_len {cfg.max_seq_len}"
    )
    model = tmod.CurvatureConditionedTransformer(cfg).to(device)
    n_params = sum(x.numel() for x in model.parameters())
    print(f"model: {n_params:,} params   geo_dim={cfg.geo_dim}   vocab=[{cfg.n_coarse}, {cfg.n_fine}, {cfg.n_action}]")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = args.epochs * max(1, len(train_t) // args.batch_size)
    warmup = min(200, max(10, total_steps // 20))
    def lr_at(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    # ----- train -------------------------------------------------------------
    print(f"training: epochs={args.epochs}  total_steps={total_steps}  warmup={warmup}  lr_peak={args.lr:.1e}")
    step = 0
    t0 = time.perf_counter()
    best_val = float("inf")
    for epoch in range(args.epochs):
        for bt, bg in batches(train_t, train_g, args.batch_size, rng):
            for g_ in optim.param_groups:
                g_["lr"] = args.lr * lr_at(step)

            t = torch.from_numpy(bt).long().to(device)
            g = torch.from_numpy(bg).float().to(device)
            _, _, _, loss = model(t, g, targets=t)

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            step += 1

            if step % args.log_every == 0 or step == 1:
                dt = time.perf_counter() - t0
                print(f"  step {step:>5d}/{total_steps}  "
                      f"train_loss={loss.item():.4f}  "
                      f"lr={optim.param_groups[0]['lr']:.2e}  "
                      f"elapsed={dt:.1f}s")

        # end of epoch: val
        val = eval_val(model, val_t, val_g, device, args.batch_size)
        print(f"  epoch {epoch+1}/{args.epochs}  "
              f"val_loss={val['loss']:.4f}  val_top1={val['acc']:.4f}  "
              f"Δ_vs_random={math.log(cfg.n_coarse) - val['loss']:+.4f} nats")

        if val["loss"] < best_val:
            best_val = val["loss"]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "config": cfg,
                "state_dict": model.state_dict(),
                "preset": args.preset,
                "blind": args.blind,
                "val_loss": val["loss"],
                "val_acc":  val["acc"],
                "epoch": epoch + 1,
            }, args.out)
            print(f"  saved best checkpoint -> {args.out}")

    # ----- final report ------------------------------------------------------
    print()
    print("=" * 60)
    print("FINAL")
    print("=" * 60)
    print(f"  best val_loss:          {best_val:.4f}")
    print(f"  random baseline ln(V):  {math.log(cfg.n_coarse):.4f}")
    print(f"  improvement:            {math.log(cfg.n_coarse) - best_val:+.4f} nats")
    if best_val < math.log(cfg.n_coarse) - 0.1:
        print("  [OK] model is clearly above chance. PoC data path works.")
    else:
        print("  [!] still within 0.1 nats of random. Data may be too weak or model under-trained.")
    return 0


if __name__ == "__main__":
    sys.exit(main())


