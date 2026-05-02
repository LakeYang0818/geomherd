"""
D4 — CSAD ↔ curvature bridge  (Paper 1 §7 Proposition 1; Fig 5)

Purpose
-------
Test the analytical mean-field bridge:

    CSAD_t  ≈  σ_ξ √(2/π) · (1 - κ̄_OR(t))^(1/2)   +  O(N^{-1/2})

and report the empirical cross-correlation lead of κ̄_OR over CSAD.

Procedure
---------
1. For each seed × κ value:
     * Run O(n) ABM, compute CSAD per timestep on the cross-asset returns
     * Compute κ̄_OR per timestep on the agent interaction graph
2. Pool all (κ̄, CSAD) pairs across seeds.
3. Fit power-law CSAD = a (1 - κ̄)^b + c → expect b ≈ 0.5, R² > 0.5.
4. Run augmented Chang-Cheng-Khorana regression:
     CSAD_t = α + γ₁|R_m,t| + γ₂R²_m,t + γ₃κ̄_t + ε_t
   (panel (a) is the test; panel (c)+(d) are illustrative — App F).
5. Wild bootstrap p-value on γ₃.
6. Granger causality test: κ̄ → CSAD lag.
7. Cross-correlation lag: estimate ℓ* (target ≈ -20 simulator steps).

Outputs
-------
  results/D4/bridge_fit.json
  results/D4/cross_corr.npz
  results/D4/cck_regression.json
  results/D4/csad_kappa_pairs.npz       (Fig 5 panel a input)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.abm import OnVectorABM, OnVectorABMParams
from common.geometry import (
    OllivierRicciCurvature,
    agent_graph_to_networkx,
    compute_geometric_metrics,
    augmented_csad_regression,
    bootstrap_null,
    granger_causality_test,
    validate_csad_curvature_bridge,
)
from common.utils import csad_measure


def kappa_trajectory(model: OnVectorABM, snap_every: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    """Re-run from saved spin snapshots and compute κ̄_OR on each.

    Returns
    -------
    times : np.ndarray (T_snaps,)
    kappa_bar : np.ndarray (T_snaps,)
    """
    snaps = model.spin_history  # list of {time, spins, active}
    times = []
    kappa_bar = []
    for snap in snaps:
        spins = snap["spins"]
        active = snap["active"]
        adj = np.maximum(spins @ spins.T, 0) * np.outer(active, active)
        np.fill_diagonal(adj, 0)
        adj[adj < 0.1] = 0
        G = agent_graph_to_networkx(adj, threshold=0.05)
        if G.number_of_edges() == 0:
            continue
        m = compute_geometric_metrics(G)
        kappa_bar.append(m["kappa_mean"])
        times.append(snap["time"])
    return np.asarray(times), np.asarray(kappa_bar)


def run_one(seed: int, s: float, n_assets: int = 4, N_noise: int = 200,
            T: int = 1500, snapshot_every: int = 25) -> Dict:
    """One ABM run yielding (times, κ̄_OR(t), CSAD(t), R_m(t))."""
    kappa_c = float(n_assets)
    params = OnVectorABMParams(
        N_noise=N_noise, N_fund=N_noise // 10, n_assets=n_assets,
        T=T, kappa=s * kappa_c, kappa_dynamic=False, seed=seed,
        snapshot_every=snapshot_every,
    )
    model = OnVectorABM(params)
    res = model.simulate()
    returns = res["returns"]
    csad_data = csad_measure(returns)
    csad_t = csad_data["csad"]   # array (T,)
    r_m   = csad_data["r_market"]
    times, kappa_bar = kappa_trajectory(model)
    # Align: snapshot times are ABM "time" indices into returns
    csad_at = np.asarray([csad_t[t] if t < len(csad_t) else float("nan")
                          for t in times])
    rm_at = np.asarray([r_m[t] if t < len(r_m) else float("nan")
                          for t in times])
    return {
        "s": s, "seed": seed,
        "times": times,
        "kappa_bar": kappa_bar,
        "csad": csad_at,
        "r_market": rm_at,
    }


def cross_correlation(x: np.ndarray, y: np.ndarray, max_lag: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Cross-correlation Cxy(ℓ) = Corr(x_t, y_{t+ℓ}) for ℓ ∈ [-max_lag, max_lag].
    Negative ℓ → x leads y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < max_lag * 2 + 4:
        return np.arange(-max_lag, max_lag + 1), np.full(2 * max_lag + 1, np.nan)
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    lags = np.arange(-max_lag, max_lag + 1)
    cc = np.zeros_like(lags, dtype=float)
    for i, lag in enumerate(lags):
        if lag < 0:
            xa = x[:lag] if lag != 0 else x
            yb = y[-lag:] if lag != 0 else y
        elif lag > 0:
            xa = x[lag:]
            yb = y[:-lag] if lag != 0 else y
        else:
            xa, yb = x, y
        L = min(len(xa), len(yb))
        if L < 4:
            cc[i] = float("nan")
        else:
            cc[i] = float(np.mean(xa[:L] * yb[:L]))
    return lags, cc


def main():
    ap = argparse.ArgumentParser(description="Paper 1 D4 — CSAD bridge.")
    ap.add_argument("--out-dir", default="archive/results/D_series_legacy/D4", type=str)
    ap.add_argument("--n-seeds", default=10, type=int)
    ap.add_argument("--N-noise", default=150, type=int)
    ap.add_argument("--T", default=1500, type=int)
    ap.add_argument("--saturations", default="0.5,0.7,0.9,1.0,1.1,1.2", type=str)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.n_seeds = 2
        args.N_noise = 50
        args.T = 250

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sats = [float(x) for x in args.saturations.split(",")]
    # Snapshot stride: paper-grade 25 → ~60 samples at T=1500.
    # For quick mode with T=250, use stride 10 → ~25 samples.
    snap_stride = 10 if args.quick else 25
    n_snaps = args.T // snap_stride
    # Cross-correlation max_lag must fit in the trajectory:
    #   n_snaps >= 2 * max_lag + 4   →   max_lag <= (n_snaps - 4) / 2
    max_lag = max(5, min(20, (n_snaps - 4) // 2))

    all_kappa: List[float] = []
    all_csad: List[float] = []
    all_rm: List[float] = []
    cross_corrs: List[np.ndarray] = []
    lags_ref: np.ndarray = None

    for s in sats:
        for seed in range(args.n_seeds):
            try:
                r = run_one(seed * 100 + int(s * 10), s,
                            N_noise=args.N_noise, T=args.T,
                            snapshot_every=snap_stride)
            except Exception as exc:
                print(f"   s={s:.2f} seed={seed} FAILED: {exc!r}")
                continue
            all_kappa.extend(r["kappa_bar"].tolist())
            all_csad.extend(r["csad"].tolist())
            all_rm.extend(r["r_market"].tolist())
            lags, cc = cross_correlation(r["kappa_bar"], r["csad"], max_lag=max_lag)
            cross_corrs.append(cc)
            lags_ref = lags
            print(f"   s={s:.2f} seed={seed:>2}  "
                  f"⟨κ̄⟩={float(np.mean(r['kappa_bar'])):+.3f}  "
                  f"⟨CSAD⟩={float(np.mean(r['csad'])):.4f}")

    kappa_arr = np.asarray(all_kappa)
    csad_arr = np.asarray(all_csad)
    rm_arr = np.asarray(all_rm)
    valid = np.isfinite(kappa_arr) & np.isfinite(csad_arr) & np.isfinite(rm_arr)
    kappa_arr, csad_arr, rm_arr = kappa_arr[valid], csad_arr[valid], rm_arr[valid]
    print(f"[D4] pooled {len(kappa_arr)} (κ̄, CSAD, R_m) triples")

    # ── Power-law bridge fit ─────────────────────────────────────────────────
    fit = validate_csad_curvature_bridge(csad_arr, kappa_arr)
    print(f"[D4] bridge fit  R²={fit['r_squared']:.3f}  "
          f"a={fit['a']:.4f}  b={fit['b']:.3f}  c={fit['c']:.4f}  "
          f"validated={fit['bridge_validated']}")

    # ── Augmented CCK regression with wild bootstrap ─────────────────────────
    reg = augmented_csad_regression(csad_arr, rm_arr, kappa_arr)
    boot = bootstrap_null(csad_arr, rm_arr, kappa_arr, n_boot=2000, seed=0)
    print(f"[D4] augmented CCK  R²: std={reg['standard']['r_squared']:.3f}  "
          f"aug={reg['augmented']['r_squared']:.3f}  "
          f"γ₃={reg['augmented']['gamma3']:+.4g}  "
          f"p_boot={boot['p_boot']:.4f}")

    # ── Granger causality on per-seed time series ────────────────────────────
    # Use first seed of each saturation as representative
    granger_per_s: Dict = {}
    for s in sats:
        r = run_one(seed=int(s * 10), s=s, N_noise=args.N_noise, T=args.T,
                    snapshot_every=snap_stride)
        if len(r["kappa_bar"]) >= 30:
            granger_per_s[float(s)] = granger_causality_test(
                r["kappa_bar"], r["csad"], max_lag=20
            )

    # ── Cross-correlation aggregate ──────────────────────────────────────────
    cc_stack = np.vstack(cross_corrs)
    cc_mean = np.nanmean(cc_stack, axis=0)
    cc_std = np.nanstd(cc_stack, axis=0)
    if lags_ref is not None and np.any(np.isfinite(cc_mean)):
        idx_peak = int(np.nanargmax(np.abs(cc_mean)))
        ell_star = int(lags_ref[idx_peak])
    else:
        ell_star = None

    np.savez(out / "csad_kappa_pairs.npz",
             kappa=kappa_arr, csad=csad_arr, r_market=rm_arr)
    np.savez(out / "cross_corr.npz",
             lags=lags_ref, mean=cc_mean, std=cc_std)

    summary = {
        "bridge_fit": fit,
        "cck_regression": {
            "standard": reg["standard"],
            "augmented": {
                "alpha": reg["augmented"]["alpha"],
                "gamma1": reg["augmented"]["gamma1"],
                "gamma2": reg["augmented"]["gamma2"],
                "gamma3": reg["augmented"]["gamma3"],
                "r_squared": reg["augmented"]["r_squared"],
                "gamma3_p_parametric": float(reg["augmented"]["p_values"][3]),
            },
            "r_squared_improvement": reg["r_squared_improvement"],
            "gamma3_bootstrap": {
                "p_boot": boot["p_boot"],
                "ci95": boot["ci95"],
                "n_boot": boot["n_boot"],
                "significant_at_0.05": boot["significant_at"]["0.05"],
            },
        },
        "granger_per_s": granger_per_s,
        "cross_correlation": {
            "lag_at_peak": ell_star,
            "n_seeds_pooled": len(cross_corrs),
        },
        "args": vars(args),
    }
    (out / "bridge_fit.json").write_text(json.dumps(summary, indent=2, default=lambda o: str(o)))
    (out / "cck_regression.json").write_text(json.dumps(summary["cck_regression"], indent=2,
                                                       default=lambda o: str(o)))

    print(f"[D4] HEADLINE  cross-correlation peak lag = {ell_star} simulator steps")


if __name__ == "__main__":
    main()
