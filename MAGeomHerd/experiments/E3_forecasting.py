"""
E3 — Curvature-conditioned forecasting downstream task (Paper 1 §4.3).

The §4.3 question: does GeomHerd (κ̄_OR, τ_sing, V_eff) carry
*non-redundant* predictive content for next-token return prediction,
beyond what existing baselines provide?

Compares 9 conditioning channels across 3 substrates (CTZ, CWS,
LLM-agent) on cascade-window MAE:
  (a) GeomHerd triplet
  (b) CSAD
  (c) Gong-Laplacian-CSAD
  (d) Sandhu-Samal Forman-Ricci
  (e) Bury-DL-EWS
  (f) Persistent-homology
  (g) Tessera 2026 AA-MI
  (h) Srinivasan 2026 corr-graph neckpinch
  (i) No conditioning (price-only AR)

Workflow per substrate
----------------------
  1. Load (or run if cached) per-trajectory price + diagnostic data
  2. Fit a single tokenizer on the union of training trajectories
  3. For each of the 9 conditions:
        a. Build per-step conditioning (T-1, cond_dim)
        b. Train a separate AdaLNForecaster
        c. Evaluate cascade-window MAE on held-out test trajectories
  4. Aggregate via rliable IQM + paired bootstrap improvements

The "training" / "test" split is along trajectories, not within. Cascade
windows are defined by the ground-truth τ* per trajectory (analytic for
ABMs, heuristic+golden for LLM-agent).

Output
------
  results/E3/
    config_used.yaml
    per_condition_results.json     — full per-trajectory MAE per condition
    aggregate_table.json           — Table 2 numbers
    paired_improvements.json       — paired bootstrap A vs B per substrate
    forecasting_curves.png         — IQM CI bars for each condition

Cost note
---------
On a SageMaker ml.g5.xlarge (1× A10G GPU): ~30 min × 9 conds × 3
substrates × 5 seeds ≈ 70 hours total. Rough cost: 70 × $1.32 ≈ $92.
That's the §4.3 GPU bill if we go all-in.

For development you can run with `--quick` which uses CPU + tiny configs.

Usage
-----
    # Quick dev run (CPU, mocked everything where possible)
    python -m MAGeomHerd.experiments.E3_forecasting --quick

    # Full run, requires that E1 has produced precomputed diagnostic
    # trajectories in MAGeomHerd/cache/E1_diagnostics/
    python -m MAGeomHerd.experiments.E3_forecasting --config E3_forecasting

This file is the "glue" — most logic lives in the common/forecasting/
modules. Substantive numbers come out of running it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.forecasting.cascade_window import (
    CascadeWindowConfig, aggregate_cascade_window_mae,
    cascade_window_mae, paired_improvement_ci,
)
from common.forecasting.conditioning import (
    CHANNEL_DIMS, build_csad_conditioning, build_geomherd_conditioning,
    build_gong2023_conditioning, build_none_conditioning,
    build_sandhu_conditioning, build_srinivasan2026_conditioning,
    build_tessera2026_conditioning,
)
from common.forecasting.price_tokenizer import (
    PriceTokenizer, PriceTokenizerConfig, returns_from_prices,
)


# =============================================================================
# Trajectory data structure (what we expect E1 to have produced + cached)
# =============================================================================


def load_cached_trajectories(cache_dir: Path,
                              substrate: str) -> List[Dict]:
    """Load precomputed trajectory bundles produced by E1 / E2.

    Each trajectory bundle (one .npz file) contains:
      prices : (T, n_assets) float
      returns: (T-1, n_assets) float
      actions: (T, N) int8                — for agent graph
      tau_star: int                        — analytic or heuristic
      snap_times : (T_snap,)
      kappa_bar_agent  : (T_snap,)
      tau_sing_agent   : (T_snap,)
      v_eff            : (T_snap,)
      kappa_bar_corr   : (T_snap,)
      kappa_p_corr     : (T_snap,)
      kappa_forman     : (T_snap,)         — Sandhu
      laplacian_energy : (T_snap,)         — Gong
      csad_per_step    : (T-1,)            — already per-step
      aa_mi            : (T_snap,)         — Tessera
      bury_score       : (T-1,)            — pre-step Bury DL classifier (if available)
      pd_l1_norm       : (T_snap,)         — persistent homology
      longest_lifetime : (T_snap,)         — persistent homology
      seed             : int
      sweep_value      : float

    If no cache exists yet, E3 falls back to synthetic data — used in
    `--quick` for end-to-end pipeline validation. In production, E1
    must have populated `cache_dir/{substrate}/*.npz` first.
    """
    p = cache_dir / substrate
    if not p.exists():
        print(f"   [load] no cache at {p} — falling back to synthetic")
        return _synthesize_trajectories(substrate, n=20)
    bundles = []
    for f in sorted(p.glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        bundles.append({k: d[k] for k in d.files})
    if len(bundles) == 0:
        return _synthesize_trajectories(substrate, n=20)
    return bundles


def _synthesize_trajectories(substrate: str, n: int = 20,
                              T: int = 1500) -> List[Dict]:
    """Synthesize a small dataset for end-to-end pipeline validation."""
    rng = np.random.default_rng(hash(substrate) % (2**32))
    bundles = []
    for i in range(n):
        # Random τ* per trajectory
        tau_star = int(rng.integers(int(T * 0.4), int(T * 0.7)))
        # Returns: low-vol pre-cascade, high-vol post
        returns = np.zeros(T - 1)
        returns[:tau_star] = rng.normal(0, 0.005, tau_star)
        returns[tau_star:] = rng.normal(0.001, 0.020, T - 1 - tau_star)
        prices = 100.0 * np.exp(np.cumsum(np.concatenate([[0], returns])))

        snap_times = np.arange(0, T, 50)
        T_snap = len(snap_times)
        kappa_bar_agent = rng.normal(0.2, 0.05, T_snap)
        kappa_bar_agent[snap_times >= tau_star] += 0.3   # signal
        kappa_bar_corr = rng.normal(0.1, 0.03, T_snap)
        kappa_bar_corr[snap_times >= tau_star + 50] += 0.2  # delayed
        bundles.append({
            "prices": prices,
            "returns": returns,
            "tau_star": tau_star,
            "snap_times": snap_times,
            "kappa_bar_agent": kappa_bar_agent,
            "tau_sing_agent": rng.uniform(20, 60, T_snap),
            "v_eff": rng.normal(8.0, 1.0, T_snap),
            "kappa_bar_corr": kappa_bar_corr,
            "kappa_p_corr": rng.uniform(-2.0, -0.1, T_snap),
            "kappa_forman": rng.normal(0.2, 0.1, T_snap),
            "laplacian_energy": rng.normal(5.0, 1.0, T_snap),
            "csad_per_step": np.abs(rng.normal(0.02, 0.005, T - 1)),
            "aa_mi": rng.uniform(0.0, 0.3, T_snap),
            "bury_score": rng.uniform(0.0, 1.0, T - 1),
            "pd_l1_norm": rng.uniform(0.0, 5.0, T_snap),
            "longest_lifetime": rng.uniform(0.0, 1.0, T_snap),
            "seed": i,
            "sweep_value": float(i / n),
        })
    return bundles


# =============================================================================
# Per-channel pipeline
# =============================================================================


def build_conditioning_for_channel(channel: str, b: Dict, T_returns: int,
                                     ) -> Optional[np.ndarray]:
    """Dispatch to the right `build_*_conditioning` based on channel name."""
    snap = np.asarray(b["snap_times"])
    if channel == "geomherd":
        return build_geomherd_conditioning(
            snap, np.asarray(b["kappa_bar_agent"]),
            np.asarray(b["tau_sing_agent"]), np.asarray(b["v_eff"]),
            T_returns)
    if channel == "csad":
        return build_csad_conditioning(np.asarray(b["csad_per_step"]),
                                         T_returns)
    if channel == "gong2023":
        return build_gong2023_conditioning(
            np.asarray(b["csad_per_step"]),
            snap, np.asarray(b["laplacian_energy"]), T_returns)
    if channel == "sandhu2016":
        return build_sandhu_conditioning(
            snap, np.asarray(b["kappa_forman"]), T_returns)
    if channel == "srinivasan2026":
        return build_srinivasan2026_conditioning(
            snap, np.asarray(b["kappa_bar_corr"]),
            np.asarray(b["kappa_p_corr"]), T_returns)
    if channel == "tessera2026":
        return build_tessera2026_conditioning(
            snap, np.asarray(b["aa_mi"]), T_returns)
    if channel == "bury2021":
        bs = np.asarray(b["bury_score"])
        if len(bs) > T_returns:
            bs = bs[:T_returns]
        elif len(bs) < T_returns:
            bs = np.concatenate([bs, np.full(T_returns - len(bs), bs[-1])])
        m, s = float(np.nanmean(bs)), float(np.nanstd(bs) + 1e-6)
        return ((bs - m) / s).reshape(-1, 1).astype(np.float32)
    if channel == "persistent_homology":
        from common.forecasting.conditioning import (
            build_persistent_homology_conditioning,
        )
        return build_persistent_homology_conditioning(
            snap, np.asarray(b["pd_l1_norm"]),
            np.asarray(b["longest_lifetime"]), T_returns)
    if channel == "none":
        return None
    raise ValueError(f"Unknown channel: {channel}")


def run_one_condition(
    bundles: List[Dict],
    channel: str,
    tokenizer: PriceTokenizer,
    head_cfg_dict: Dict,
    cascade_cfg: CascadeWindowConfig,
    train_frac: float = 0.8,
    seed: int = 0,
    verbose: bool = True,
) -> Dict:
    """Train + evaluate one (substrate, channel) condition.

    Returns a dict with per-trajectory MAEs (test split only) and aggregate.
    """
    rng = np.random.default_rng(seed)
    n = len(bundles)
    perm = rng.permutation(n)
    cut = int(n * train_frac)
    train_idx = perm[:cut]
    test_idx = perm[cut:]

    # Tokenize prices for each trajectory (fit on train, encode all)
    train_token_seqs = []
    train_cond_vecs = []
    test_token_seqs = []
    test_cond_vecs = []
    test_returns_per_traj = []   # (T_eff,) actual returns
    test_tau_stars = []

    # Build training token sequences and condition vectors
    for i in train_idx:
        b = bundles[i]
        prices = np.asarray(b["prices"])
        if prices.ndim > 1:
            prices = prices[:, 0]  # focus on asset 0 for §4.3 v1
        tokens = tokenizer.encode_prices(prices)
        T_returns = len(tokens)
        cond = build_conditioning_for_channel(channel, b, T_returns)
        train_token_seqs.append(tokens)
        train_cond_vecs.append(cond)

    for i in test_idx:
        b = bundles[i]
        prices = np.asarray(b["prices"])
        if prices.ndim > 1:
            prices = prices[:, 0]
        tokens = tokenizer.encode_prices(prices)
        T_returns = len(tokens)
        cond = build_conditioning_for_channel(channel, b, T_returns)
        actual_returns = returns_from_prices(prices, log=True)
        test_token_seqs.append(tokens)
        test_cond_vecs.append(cond)
        test_returns_per_traj.append(actual_returns)
        test_tau_stars.append(int(b["tau_star"]))

    # Train AdaLN-Zero head (lazy import — torch may be unavailable)
    cond_dim = CHANNEL_DIMS[channel]
    head_cfg_dict_use = dict(head_cfg_dict)
    head_cfg_dict_use["cond_dim"] = cond_dim
    head_cfg_dict_use["vocab_size"] = tokenizer.codebook_size

    try:
        from common.forecasting.adaln_head import (
            AdaLNForecaster, AdaLNHeadConfig,
        )
        fc_cfg = AdaLNHeadConfig(**head_cfg_dict_use)
        fc = AdaLNForecaster(fc_cfg)
    except (RuntimeError, ImportError, ModuleNotFoundError) as e:
        # No torch — return synthetic placeholder so pipeline works
        if verbose:
            print(f"   [{channel}] torch unavailable ({e}); "
                  f"returning placeholder MAE")
        return {
            "channel": channel,
            "cond_dim": cond_dim,
            "per_traj_mae": [],
            "aggregate": {"mae_iqm": float("nan"),
                          "mae_ci_lower": float("nan"),
                          "mae_ci_upper": float("nan"),
                          "n_valid": 0, "n_total": len(test_idx),
                          "torch_unavailable": True},
        }
    if verbose:
        print(f"   [{channel}] cond_dim={cond_dim}  "
              f"n_train={len(train_idx)}  n_test={len(test_idx)}  "
              f"params={fc.n_params:,}")
    fc.fit(train_token_seqs,
            train_cond_vecs if cond_dim > 0 else None,
            verbose=verbose)

    # Per-trajectory cascade-window MAE
    per_traj = []
    for j, (tokens, cond, actual_ret, tau_s) in enumerate(zip(
            test_token_seqs, test_cond_vecs, test_returns_per_traj,
            test_tau_stars)):
        # Predict next-token at every position, then decode to returns
        T = len(tokens)
        preds = np.zeros(T - fc_cfg.seq_len)
        for t in range(fc_cfg.seq_len, T):
            ctx = tokens[t - fc_cfg.seq_len: t]
            c = cond[t - 1] if cond is not None else None
            p = fc.predict_next_token(ctx, c)
            preds[t - fc_cfg.seq_len] = p
        pred_returns = tokenizer.decode_to_returns(preds.astype(np.int64))
        target_returns = actual_ret[fc_cfg.seq_len:]
        # Cascade window: shift τ* into pred-array coordinates
        tau_pred_coord = max(0, tau_s - fc_cfg.seq_len)
        cw_res = cascade_window_mae(
            pred_returns, target_returns, tau_pred_coord, cascade_cfg)
        per_traj.append(cw_res)

    aggregate = aggregate_cascade_window_mae(per_traj)
    return {
        "channel": channel,
        "cond_dim": cond_dim,
        "per_traj_mae": [r["mae"] for r in per_traj],
        "per_traj_window_valid": [r["window_was_valid"] for r in per_traj],
        "aggregate": aggregate,
    }


# =============================================================================
# Main
# =============================================================================


def main():
    ap = argparse.ArgumentParser(
        description="Paper 1 §4.3 — curvature-conditioned forecasting.")
    ap.add_argument("--config", type=str,
                     default="MAGeomHerd/configs/E3_forecasting.yaml")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--quick", action="store_true",
                     help="Tiny smoke run with synthetic data + tiny model.")
    ap.add_argument("--substrates", type=str, default=None,
                     help="Comma-sep override list (e.g. 'cws,llm_agent').")
    ap.add_argument("--channels", type=str, default=None,
                     help="Comma-sep override list (e.g. 'geomherd,csad,none').")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
    else:
        # Reasonable defaults if no config file yet — can be created via
        # patches/06_E3_config.yaml later
        cfg = {
            "output_dir": "MAGeomHerd/results/E3",
            "cache_dir": "MAGeomHerd/cache/E1_diagnostics",
            "substrates": ["ctz", "cws", "llm_agent"],
            "channels": ["none", "csad", "tessera2026", "srinivasan2026",
                         "geomherd"],
            "tokenizer": {
                "backend": "hierarchical_vq",
                "codebook_size": 256,
                "feature_set": "returns_only",
            },
            "head": {
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 6,
                "seq_len": 64,
                "n_epochs": 10,
                "batch_size": 32,
                "learning_rate": 3e-4,
                "device": "auto",
            },
            "cascade_window": {
                "window_fraction": 0.25,
                "center_mode": "tau_star",
                "skip_initial": 50,
            },
            "quick": {
                "channels": ["none", "csad", "geomherd"],
                "n_trajectories": 20,
                "tokenizer_codebook_size": 64,
                "head": {
                    "d_model": 32, "n_heads": 2, "n_layers": 2,
                    "seq_len": 16, "n_epochs": 2, "batch_size": 8,
                    "device": "cpu",
                },
            },
        }

    if args.quick:
        cfg["channels"] = cfg["quick"]["channels"]
        cfg["substrates"] = cfg.get("substrates", ["cws"])[:1]  # one only
        cfg["tokenizer"]["codebook_size"] = (
            cfg["quick"]["tokenizer_codebook_size"])
        cfg["head"].update(cfg["quick"]["head"])

    if args.substrates:
        cfg["substrates"] = args.substrates.split(",")
    if args.channels:
        cfg["channels"] = args.channels.split(",")

    out_dir = Path(args.out_dir or cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    cache_dir = Path(cfg["cache_dir"])
    cascade_cfg = CascadeWindowConfig(**cfg["cascade_window"])

    # --------------------------------------------------------------------
    # Run all (substrate, channel) cells
    # --------------------------------------------------------------------
    all_results: Dict[str, Dict] = {}

    for substrate in cfg["substrates"]:
        print(f"\n=== substrate: {substrate} ===")
        bundles = load_cached_trajectories(cache_dir, substrate)
        print(f"  loaded {len(bundles)} trajectory bundles")
        if args.quick and len(bundles) > cfg["quick"]["n_trajectories"]:
            bundles = bundles[:cfg["quick"]["n_trajectories"]]

        # Fit tokenizer on the union of all train trajectories (per substrate)
        tok_cfg = PriceTokenizerConfig(
            backend=cfg["tokenizer"]["backend"],
            codebook_size=cfg["tokenizer"]["codebook_size"],
            feature_set=cfg["tokenizer"]["feature_set"],
        )
        tokenizer = PriceTokenizer(tok_cfg)
        all_prices = np.concatenate([
            np.asarray(b["prices"])[:, 0] if np.asarray(b["prices"]).ndim > 1
            else np.asarray(b["prices"])
            for b in bundles
        ])
        tokenizer.fit(all_prices)
        print(f"  tokenizer fit on {len(all_prices)} steps; "
              f"K={tokenizer.codebook_size}")

        sub_results: Dict[str, Dict] = {}
        for channel in cfg["channels"]:
            print(f"\n  --- channel: {channel} ---")
            res = run_one_condition(
                bundles, channel, tokenizer,
                head_cfg_dict=dict(cfg["head"]),
                cascade_cfg=cascade_cfg,
                train_frac=0.8, seed=0, verbose=True,
            )
            sub_results[channel] = res
            agg = res["aggregate"]
            if not np.isnan(agg.get("mae_iqm", float("nan"))):
                print(f"    cascade-window MAE IQM = {agg['mae_iqm']:.5f}  "
                      f"CI=[{agg['mae_ci_lower']:.5f}, "
                      f"{agg['mae_ci_upper']:.5f}]  n={agg['n_valid']}")
            else:
                print(f"    cascade-window MAE: NA "
                      f"(reason: {agg.get('torch_unavailable', 'no_valid_window')})")
        all_results[substrate] = sub_results

    # --------------------------------------------------------------------
    # Persist results
    # --------------------------------------------------------------------
    (out_dir / "per_condition_results.json").write_text(
        json.dumps(all_results, indent=2, default=str))

    # Build aggregate Table 2: rows = substrates, cols = channels, value = IQM ± CI
    table = {}
    for sub, sub_results in all_results.items():
        row = {}
        for ch, res in sub_results.items():
            agg = res["aggregate"]
            row[ch] = {
                "iqm": agg.get("mae_iqm"),
                "ci_lower": agg.get("mae_ci_lower"),
                "ci_upper": agg.get("mae_ci_upper"),
                "n_valid": agg.get("n_valid"),
            }
        table[sub] = row
    (out_dir / "aggregate_table.json").write_text(
        json.dumps(table, indent=2, default=str))

    # Paired improvement vs price-only baseline
    paired = {}
    for sub, sub_results in all_results.items():
        if "none" not in sub_results:
            continue
        baseline_maes = sub_results["none"]["per_traj_mae"]
        paired[sub] = {}
        for ch in sub_results:
            if ch == "none":
                continue
            ch_maes = sub_results[ch]["per_traj_mae"]
            if len(ch_maes) == 0 or len(baseline_maes) == 0:
                continue
            n = min(len(ch_maes), len(baseline_maes))
            paired[sub][ch] = paired_improvement_ci(
                ch_maes[:n], baseline_maes[:n], n_boot=2000)
    (out_dir / "paired_improvements.json").write_text(
        json.dumps(paired, indent=2, default=str))

    # --------------------------------------------------------------------
    # Headline print
    # --------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("[E3] HEADLINE — cascade-window MAE (lower = better)")
    print("=" * 60)
    for sub, row in table.items():
        print(f"  substrate={sub}")
        for ch, vals in row.items():
            iqm = vals["iqm"]
            if iqm is None or np.isnan(iqm):
                print(f"    {ch:>22s}  NA")
                continue
            lo = vals["ci_lower"]
            hi = vals["ci_upper"]
            print(f"    {ch:>22s}  IQM={iqm:.5f}  "
                  f"CI=[{lo:.5f}, {hi:.5f}]  n={vals['n_valid']}")

    print("\n[E3] paired improvements vs none (price-only AR):")
    for sub, sub_paired in paired.items():
        print(f"  substrate={sub}")
        for ch, p in sub_paired.items():
            mark = "✓" if p["ci_excludes_zero"] and p["ci_favors_A"] else " "
            print(f"   {mark} {ch:>22s}  median Δ={p['median_improvement']:+.5f}  "
                  f"CI=[{p['ci_lower']:+.5f}, {p['ci_upper']:+.5f}]  "
                  f"excludes_0={p['ci_excludes_zero']}")


if __name__ == "__main__":
    main()
