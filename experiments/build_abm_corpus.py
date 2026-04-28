"""
experiments/build_abm_corpus.py  —  v3-rev1 (HOTFIX)

Fixes four bugs in the previous v3 builder, one API-level and one
value-level. The value-level fix (κ scaling) is the one that likely
explains why blind ≈ conditioned on v2.

-----------------------------------------------------------------------
BUGS PATCHED
-----------------------------------------------------------------------
  [1] import was  `OnVectorConfig`  — no such class; real name is
      `OnVectorABMParams` (used by every other file in the repo).
  [2] called      `abm.step()`     — no such method. `OnVectorABM`
      exposes only `simulate()` which runs T steps at once.
  [3] wrong attrs `abm.cfg.kappa`, `abm.spins` — correct: `abm.params`,
      and `result["returns"]` is the per-step matrix we actually want.
  [4] SCIENTIFIC FIX: old regimes used `kappa ∈ {0.5, 1.0, 2.0}` without
      scaling by κ_c. The O(n) model has κ_c = n_assets. For n_assets=8
      that puts all three regimes at 0.06×, 0.125×, 0.25× κ_c — ALL
      deeply SUBCRITICAL.  Spins never magnetize, cross-asset correlations
      never grow, and the geo features cannot distinguish regimes.
      That is almost certainly why the v2 corpus gave blind ≈ conditioned
      even after AdaLN-Zero: the architecture was neutral AND the data
      was regime-homogeneous. Every other file in the repo scales by κ_c
      (see run_phase_transition_sweep, on_vector_abm.py line 3759).

-----------------------------------------------------------------------
NEW regime spec (for n_assets = 8, κ_c = 8)
-----------------------------------------------------------------------
    regime 0  sub    — fixed κ = 0.3 · κ_c = 2.4   (paramagnetic)
    regime 1  crit   — fixed κ = 1.0 · κ_c = 8.0   (phase boundary)
    regime 2  super  — fixed κ = 1.5 · κ_c = 12.0  (ferromagnetic)
    regime 3  trans  — OU process: μ=κ_c, slow mean-reversion,
                       stationary std ≈ 1.5 so kappa wanders across
                       regime boundaries within one trajectory.

-----------------------------------------------------------------------
RUN
-----------------------------------------------------------------------
    # default (≈ 10–20 min on M-series Mac, ~1000 sequences)
    python experiments/build_abm_corpus.py --out data/abm_corpus_v3.npz

    # with real Ollivier-Ricci curvature (needs `pip install networkit pot`)
    python experiments/build_abm_corpus.py --out data/abm_corpus_v3.npz --use-orc

    # quick smoke test (~2 min, ~200 seqs — just to verify the pipeline)
    python experiments/build_abm_corpus.py --out data/abm_corpus_tiny.npz \
        --traj-per-regime 3 --steps 800 --n-noise 80

Output keys in the .npz
    tokens       (N, T)    int64   sigma-binned per-asset tokens in [0, n_coarse)
    geo          (N, T, 5) float32 per-step features = ``curvature_features.GEO_NAMES``
                      (mean_kappa, q10_kappa, neg_edge_fraction, neckpinch, v_eff)
    regime       (N,)      int32   regime id (0=sub, 1=crit, 2=super, 3=trans)
    kappa_mean   (N,)      float32 per-sequence mean of kappa_t over the window
    meta         str (JSON) build parameters and corpus diagnostics
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

try:
    from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams
    from geom_herd.geometry.geo_pipeline import extract_geo_features_timeseries
except Exception as e:
    raise SystemExit(f"[fatal] cannot import OnVectorABM / geo_pipeline: {e}")

# Real ORC is optional — falls back to correlation proxy.
try:
    import networkit as nk  # noqa: F401
    import ot  # noqa: F401
    HAS_ORC = True
except Exception:
    HAS_ORC = False


# ---------------------------------------------------------------------------
# ABM simulation — single trajectory
# ---------------------------------------------------------------------------

def run_fixed_kappa(
    kappa: float,
    n_assets: int,
    n_steps: int,
    n_noise: int,
    seed: int,
) -> dict:
    """
    Run one trajectory under a FIXED kappa (no OU drift).

    Returns dict with
      returns       : (T, n_assets) float32
      kappa_history : (T,)          float32   constant kappa everywhere
    """
    params = OnVectorABMParams(
        N_noise=n_noise,
        N_fund=max(5, n_noise // 10),
        n_assets=n_assets,
        T=n_steps,
        kappa=float(kappa),
        kappa_dynamic=False,   # freeze kappa
        n_metropolis_steps=10, # slightly reduced from default 20 for Mac speed
        seed=int(seed),
    )
    abm = OnVectorABM(params)
    out = abm.simulate()
    return {
        "returns":       out["returns"].astype(np.float32),
        "kappa_history": out["kappa_history"].astype(np.float32),
    }


def run_transition(
    n_assets: int,
    n_steps: int,
    n_noise: int,
    seed: int,
) -> dict:
    """
    Run one trajectory where kappa drifts across regimes via a tuned OU
    process (μ = κ_c, σ large, η small → lots of drift).  This gives a
    genuinely non-stationary series for the geo conditioning path to use.
    """
    kappa_c = float(n_assets)
    params = OnVectorABMParams(
        N_noise=n_noise,
        N_fund=max(5, n_noise // 10),
        n_assets=n_assets,
        T=n_steps,
        kappa=kappa_c,          # starting point
        kappa_dynamic=True,
        kappa_mu=kappa_c,       # OU mean = κ_c
        kappa_eta=0.015,        # very slow reversion → trajectory wanders
        kappa_sigma=0.40,       # moderate noise per step
        n_metropolis_steps=10,
        seed=int(seed),
    )
    abm = OnVectorABM(params)
    out = abm.simulate()
    return {
        "returns":       out["returns"].astype(np.float32),
        "kappa_history": out["kappa_history"].astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Geo features — unified ``curvature_features`` pipeline (see geo_pipeline)
# ---------------------------------------------------------------------------

def extract_geo_features(
    returns: np.ndarray,
    window: int = 60,
    use_orc: bool = False,
    top_k_per_node: int = 4,
) -> np.ndarray:
    """
    Per timestep ``t``, five channels from ``geom_herd.geometry.curvature_features``:

      0. ``mean_kappa`` — mean edge curvature (ORC or proxy on the corr graph)
      1. ``q10_kappa`` — 10th percentile edge curvature
      2. ``neg_edge_fraction`` — share of edges with κ<0
      3. ``neckpinch`` — max_e w(e)·max(0,-κ_e)
      4. ``v_eff`` — exp(entropy) of window return histogram

    ``use_orc`` enables Networkit+POT when installed; otherwise the same edge
    proxy as ``--use-orc`` off in older builds (``force_proxy=True``).
    """
    force_proxy = not (bool(use_orc) and HAS_ORC)
    return extract_geo_features_timeseries(
        returns,
        window,
        top_k_per_node=top_k_per_node,
        force_proxy=force_proxy,
    )


# ---------------------------------------------------------------------------
# Sigma-bin tokenization (per-asset, temporal structure preserved)
# ---------------------------------------------------------------------------

def sigma_bin(series: np.ndarray, n_bins: int, n_sigma: float = 3.0) -> np.ndarray:
    """
    Bin a 1-D series into [0, n_bins) by σ-buckets clipped to [-nσ, +nσ].
    Preserves non-uniform marginal AND temporal correlations in raw series.
    """
    mu = series.mean()
    sd = series.std() + 1e-8
    z = (series - mu) / sd
    z = np.clip(z, -n_sigma, n_sigma)
    bins = ((z + n_sigma) / (2 * n_sigma) * n_bins).astype(np.int64)
    return np.clip(bins, 0, n_bins - 1)


# ---------------------------------------------------------------------------
# Sequence assembly — one asset per sequence, pure temporal autoregression
# ---------------------------------------------------------------------------

def trajectories_to_sequences(
    tokens_t: list[np.ndarray],   # each (T, n_assets)
    geos_t:   list[np.ndarray],   # each (T, 5)
    kappa_t:  list[np.ndarray],   # each (T,)
    regimes_t: list[int],
    seq_len: int,
):
    """Slice each (T,) token series (one per asset per traj) into contiguous
    windows of length seq_len.  Geo and kappa are market-level (broadcast
    across assets within the same trajectory)."""
    all_toks, all_geo, all_kappa, all_reg = [], [], [], []
    for tok_traj, geo_traj, kappa_traj, reg in zip(tokens_t, geos_t, kappa_t, regimes_t):
        T, n_assets = tok_traj.shape
        n_windows = T // seq_len
        if n_windows == 0:
            continue
        for a in range(n_assets):
            for w in range(n_windows):
                s, e = w * seq_len, (w + 1) * seq_len
                all_toks.append(tok_traj[s:e, a])
                all_geo.append(geo_traj[s:e])
                all_kappa.append(float(kappa_traj[s:e].mean()))
                all_reg.append(reg)
    return (
        np.stack(all_toks, axis=0).astype(np.int64),
        np.stack(all_geo,  axis=0).astype(np.float32),
        np.asarray(all_kappa, dtype=np.float32),
        np.asarray(all_reg,   dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def empirical_entropy(tokens: np.ndarray, vocab: int) -> float:
    flat = tokens.reshape(-1)
    counts = np.bincount(flat, minlength=vocab).astype(np.float64)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def conditional_entropy(tokens: np.ndarray, vocab: int) -> float:
    """H(X_t | X_{t-1}) empirically, in nats."""
    flat_prev = tokens[:, :-1].reshape(-1)
    flat_curr = tokens[:, 1:].reshape(-1)
    joint = np.zeros((vocab, vocab), dtype=np.float64)
    np.add.at(joint, (flat_prev, flat_curr), 1.0)
    total = joint.sum()
    if total <= 0:
        return float("nan")
    pxy = joint / total
    px = pxy.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = pxy * (np.log(px + 1e-12) - np.log(pxy + 1e-12))
    return float(cond.sum())


def regime_separation_score(geo: np.ndarray, reg: np.ndarray) -> dict:
    """
    For each of the 5 geo dims, compute how much the per-regime means
    vary vs within-regime std.  A separation score > 1 means the dim
    carries regime information the conditioning path can exploit.
    """
    scores = {}
    for d in range(geo.shape[-1]):
        vals = geo[..., d].reshape(-1)          # flatten over seqs & time
        reg_flat = np.repeat(reg, geo.shape[1])  # one reg per seq → per-token
        between = []
        within  = []
        for r in np.unique(reg_flat):
            mask = reg_flat == r
            between.append(vals[mask].mean())
            within.append(vals[mask].std())
        sep = float(np.std(between) / (np.mean(within) + 1e-8))
        scores[f"dim{d}"] = sep
    return scores


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=str, required=True, help="output .npz path")
    ap.add_argument("--n-assets", type=int, default=8)
    ap.add_argument("--n-noise",  type=int, default=100,
                    help="noise traders per asset-group. Lower = faster on Mac.")
    ap.add_argument("--traj-per-regime", type=int, default=8)
    ap.add_argument("--steps",    type=int, default=1800,
                    help="timesteps per trajectory")
    ap.add_argument("--seq-len",  type=int, default=384)
    ap.add_argument("--n-coarse", type=int, default=64)
    ap.add_argument("--orc-window", type=int, default=60)
    ap.add_argument("--use-orc",  action="store_true",
                    help="use real Ollivier-Ricci curvature (needs networkit + POT)")
    ap.add_argument("--seed",     type=int, default=0)
    args = ap.parse_args()

    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    if args.use_orc and not HAS_ORC:
        print("[!] --use-orc requested but networkit/ot not importable — falling back to proxy")
        args.use_orc = False
    if args.use_orc:
        print("[OK] real Ollivier-Ricci curvature enabled (networkit + POT)")
    else:
        print("[..] correlation-proxy geo features (run `pip install networkit pot` + --use-orc for real ORC)")

    # ---- regime sweep, kappa SCALED BY κ_c --------------------------------
    kappa_c = float(args.n_assets)
    regimes_spec = [
        ("sub",   0.3 * kappa_c),   # paramagnetic
        ("crit",  1.0 * kappa_c),   # phase boundary
        ("super", 1.5 * kappa_c),   # ferromagnetic
        ("trans", None),            # OU-driven crossing
    ]
    print(f"\nn_assets = {args.n_assets}  →  κ_c = {kappa_c:.1f}")
    print("regimes:")
    for name, k in regimes_spec:
        if k is None:
            print(f"  {name:<6}  OU drift (μ = κ_c, σ = 0.40)")
        else:
            print(f"  {name:<6}  κ = {k:.2f}   (κ/κ_c = {k/kappa_c:.2f})")

    tokens_per_traj, geo_per_traj, kappa_per_traj, reg_per_traj = [], [], [], []
    rng = np.random.default_rng(args.seed)

    t_build_start = time.perf_counter()

    for reg_id, (reg_name, kappa) in enumerate(regimes_spec):
        print(f"\n[regime {reg_id}: {reg_name}]")
        for k in range(args.traj_per_regime):
            seed = int(rng.integers(0, 2**31 - 1))
            t0 = time.perf_counter()
            if reg_name == "trans":
                result = run_transition(
                    n_assets=args.n_assets,
                    n_steps=args.steps,
                    n_noise=args.n_noise,
                    seed=seed,
                )
            else:
                result = run_fixed_kappa(
                    kappa=kappa,
                    n_assets=args.n_assets,
                    n_steps=args.steps,
                    n_noise=args.n_noise,
                    seed=seed,
                )

            returns = result["returns"]           # (T, n_assets)
            kappa_h = result["kappa_history"]     # (T,)

            # tokenize each asset separately
            tokens_traj = np.stack(
                [sigma_bin(returns[:, a], args.n_coarse) for a in range(args.n_assets)],
                axis=-1,
            )
            geo_traj = extract_geo_features(
                returns, window=args.orc_window, use_orc=args.use_orc,
            )

            tokens_per_traj.append(tokens_traj)
            geo_per_traj.append(geo_traj)
            kappa_per_traj.append(kappa_h)
            reg_per_traj.append(reg_id)

            dt = time.perf_counter() - t0
            print(f"  traj {k+1}/{args.traj_per_regime}  "
                  f"ret_std={returns.std():.4f}  "
                  f"κ_traj_mean={kappa_h.mean():.2f}  "
                  f"mean_kappa={geo_traj[:, 0].mean():+.3f}  "
                  f"[{dt:.1f}s]")

    t_build_total = time.perf_counter() - t_build_start
    print(f"\nABM simulation done in {t_build_total/60:.1f} min")

    # ---- assemble sequences ----------------------------------------------
    tokens_seq, geo_seq, kappa_seq, reg_seq = trajectories_to_sequences(
        tokens_per_traj, geo_per_traj, kappa_per_traj, reg_per_traj,
        seq_len=args.seq_len,
    )
    print(f"\nassembled: {tokens_seq.shape[0]} sequences of length {args.seq_len}")
    print(f"  tokens: {tokens_seq.shape}   geo: {geo_seq.shape}   regimes: {reg_seq.shape}")

    # ---- entropy diagnostics ---------------------------------------------
    H     = empirical_entropy(tokens_seq, vocab=args.n_coarse)
    lnV   = float(np.log(args.n_coarse))
    H_cond = conditional_entropy(tokens_seq, vocab=args.n_coarse)
    print("\n--- entropy diagnostics ---")
    print(f"  marginal H:        {H:.4f} nats   (ln|V|={lnV:.4f})")
    print(f"  H / ln|V|:         {H / lnV:.4f}")
    print(f"  H(t | t-1):        {H_cond:.4f} nats   (I(t; t-1) = +{H - H_cond:.4f})")
    if H / lnV > 0.99:
        print("  [!] WARNING: near-uniform marginal. Tokenization likely broken.")
    elif H / lnV > 0.95:
        print("  [..] mostly uniform marginal — Transformer will struggle.")
    else:
        print("  [OK] non-trivial marginal structure.")
    if H - H_cond < 0.05:
        print("  [!] WARNING: weak Markov-1 signal.")
    else:
        print(f"  [OK] Markov-1 structure present. Target to beat: {H_cond:.3f}.")

    # ---- regime separation (the crucial new check) -----------------------
    sep = regime_separation_score(geo_seq, reg_seq)
    print("\n--- regime separation (per geo dim) ---")
    names = ["kappa_mean", "kappa_std", "V_eff    ", "abs_ret  ", "disp     "]
    for i, nm in enumerate(names):
        s = sep[f"dim{i}"]
        flag = "[OK]" if s > 0.3 else ("[~] " if s > 0.1 else "[!]")
        print(f"  {flag} {nm}: between/within = {s:.3f}")
    max_sep = max(sep.values())
    if max_sep > 0.5:
        print("  [OK] geo features differentiate regimes — conditioning has signal to exploit.")
    elif max_sep > 0.2:
        print("  [..] geo features weakly differentiate regimes.")
    else:
        print("  [!] geo features DO NOT differentiate regimes — tune ABM / use real ORC.")

    print("\nLOWER BOUNDS on achievable val_coarse_CE:")
    print(f"  marginal prior:        {H:.4f}")
    print(f"  conditional H(t|t-1):  {H_cond:.4f}")
    print("  (blind model should approach H(t|t-1); conditioned should go below it)")

    # ---- save -------------------------------------------------------------
    meta = dict(
        vocab_size=args.n_coarse,
        n_assets=args.n_assets,
        n_noise=args.n_noise,
        traj_per_regime=args.traj_per_regime,
        steps=args.steps,
        seq_len=args.seq_len,
        orc_window=args.orc_window,
        use_orc=args.use_orc,
        kappa_c=kappa_c,
        regimes=[(r[0], r[1] if r[1] is not None else "OU") for r in regimes_spec],
        emp_entropy=H,
        cond_entropy=H_cond,
        regime_separation=sep,
        seed=args.seed,
        build_minutes=t_build_total / 60.0,
    )
    np.savez_compressed(
        outpath,
        tokens=tokens_seq,
        geo=geo_seq,
        regime=reg_seq,
        kappa_mean=kappa_seq,
        meta=json.dumps(meta),
    )
    print(f"\nsaved -> {outpath}  ({outpath.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

