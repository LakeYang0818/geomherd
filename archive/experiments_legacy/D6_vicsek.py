"""
D6 — Cross-domain generality on Vicsek flocking  (Paper 1 §10; Fig 6)

Purpose
-------
Show the Paper 1 toolkit (curvature on the agent interaction graph,
pinch-point detection, V_eff codebook utilization) applies to a
non-financial multi-agent simulator without simulator-specific tuning.

Vicsek is the canonical alignment / herding model: as noise η decreases
through a critical η_c, particles transition from disordered motion
(low polarization φ) to flocking (high φ). The interaction graph at
each timestep is the radius-r proximity graph.

Procedure
---------
1. Sweep η across a grid bracketing the order-disorder transition.
2. For each (η, seed):
     * Run Vicsek to steady state.
     * Build the proximity graph at the final timestep.
     * Compute ORC, the curvature distribution, and V_eff on level-1
       edge tokens.
     * Record polarization φ as the standard order parameter for cross-
       reference.
3. Compare:
     * Curvature distributions in disordered (η > η_c) vs ordered.
     * V_eff vs η.
     * Bimodality of κ in the ordered phase.

Headline numbers:
  Curvature distribution shifts from unimodal (disordered)
    to bimodal (ordered) as η decreases.
  Effect size |d| > 1 between regimes.
  V_eff drops monotonically as η decreases through η_c.

Outputs
-------
  results/D6/eta_sweep.npz                  (φ, V_eff, κ̄ per (η, seed))
  results/D6/curvature_distributions.npz    (κ values per η)
  results/D6/snapshots.npz                  (positions, headings) for Fig 6
  results/D6/d6_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.abm import VicsekModel, VicsekParams
from common.geometry import compute_geometric_metrics
from common.tokenizer import effective_vocabulary
from common.utils import cohens_d_with_ci


def run_one(eta: float, seed: int, N: int = 500, T: int = 1000,
            r: float = 1.0, v0: float = 0.5) -> dict:
    """Run one Vicsek seed; return polarization, κ-distribution, V_eff."""
    L = float(np.sqrt(N))   # density ρ ≈ 1
    params = VicsekParams(N=N, L=L, v0=v0, r=r, eta=eta, T=T, seed=seed)
    model = VicsekModel(params)
    res = model.simulate(snapshot_every=T)   # only end-of-run snapshot
    phi_steady = float(np.mean(res["polarization"][-T // 4:]))
    G = model.get_interaction_graph()
    if G.number_of_edges() == 0:
        return {"eta": eta, "seed": seed, "phi": phi_steady,
                "kappa_mean": float("nan"), "kappa_std": float("nan"),
                "v_eff": float("nan"), "kappa_dist": np.array([]),
                "positions": model.positions.copy(), "theta": model.theta.copy()}

    metrics = compute_geometric_metrics(G)
    kappa_dist = metrics["kappa_distribution"]

    # V_eff: discretise κ into bins and treat bin index as "token"
    K = 32
    if len(kappa_dist) > 0:
        bins = np.linspace(kappa_dist.min(), kappa_dist.max() + 1e-9, K + 1)
        token_ids = np.digitize(kappa_dist, bins) - 1
        token_ids = np.clip(token_ids, 0, K - 1)
        v_eff = effective_vocabulary(token_ids, n_tokens=K)
    else:
        v_eff = float("nan")

    return {
        "eta": float(eta),
        "seed": seed,
        "phi": phi_steady,
        "kappa_mean": float(metrics["kappa_mean"]),
        "kappa_std":  float(np.sqrt(metrics["kappa_var"])),
        "v_eff":      float(v_eff),
        "kappa_dist": kappa_dist,
        "positions":  model.positions.copy(),
        "theta":      model.theta.copy(),
    }


def main():
    ap = argparse.ArgumentParser(description="Paper 1 D6 — Vicsek cross-domain.")
    ap.add_argument("--out-dir", default="archive/results/D_series_legacy/D6", type=str)
    ap.add_argument("--n-seeds", default=5, type=int)
    ap.add_argument("--N", default=500, type=int)
    ap.add_argument("--T", default=1000, type=int)
    ap.add_argument("--eta-grid", default="0.1,0.5,1.0,2.0,3.0,4.0,5.0", type=str)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.n_seeds = 2
        args.N = 200
        args.T = 300
        args.eta_grid = "0.5,2.0,4.0"

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    etas = [float(x) for x in args.eta_grid.split(",")]
    n_eta = len(etas)

    phi_arr = np.full((n_eta, args.n_seeds), np.nan)
    kbar_arr = np.full((n_eta, args.n_seeds), np.nan)
    veff_arr = np.full((n_eta, args.n_seeds), np.nan)
    kappa_per_eta: dict = {}
    snapshots: dict = {}

    print(f"[D6] sweep η={etas}  n_seeds={args.n_seeds}  N={args.N}  T={args.T}")
    for ei, eta in enumerate(etas):
        kappa_pool = []
        snap_for_eta = []
        for s in range(args.n_seeds):
            try:
                r = run_one(eta=eta, seed=ei * 100 + s, N=args.N, T=args.T)
            except Exception as exc:
                print(f"   η={eta:.2f} seed={s} FAILED: {exc!r}")
                continue
            phi_arr[ei, s] = r["phi"]
            kbar_arr[ei, s] = r["kappa_mean"]
            veff_arr[ei, s] = r["v_eff"]
            if len(r["kappa_dist"]):
                kappa_pool.append(r["kappa_dist"])
            if s == 0:
                snap_for_eta = (r["positions"], r["theta"])
            print(f"   η={eta:.2f} seed={s:>2}  φ={r['phi']:.3f}  "
                  f"κ̄={r['kappa_mean']:+.3f}  V_eff={r['v_eff']:.2f}")
        kappa_per_eta[float(eta)] = np.concatenate(kappa_pool) if kappa_pool else np.array([])
        if snap_for_eta:
            snapshots[float(eta)] = snap_for_eta

    np.savez(out / "eta_sweep.npz",
             eta=np.asarray(etas), phi=phi_arr, kappa_bar=kbar_arr, v_eff=veff_arr)
    np.savez(out / "curvature_distributions.npz",
             **{f"eta_{e:.2f}": v for e, v in kappa_per_eta.items()})
    np.savez(out / "snapshots.npz",
             **{f"pos_eta_{e:.2f}": s[0] for e, s in snapshots.items()},
             **{f"theta_eta_{e:.2f}": s[1] for e, s in snapshots.items()})

    # Effect size between most-disordered and most-ordered
    eta_high = max(etas); eta_low = min(etas)
    d_kappa = float("nan")
    d_info: dict = {}
    if len(kappa_per_eta[eta_high]) and len(kappa_per_eta[eta_low]):
        d_info = cohens_d_with_ci(
            kappa_per_eta[eta_low],   # ordered (small η)
            kappa_per_eta[eta_high],  # disordered (large η)
            n_boot=2000,
        )
        d_kappa = d_info["cohens_d"]

    summary = {
        "etas": etas,
        "phi_mean_per_eta": [float(np.nanmean(phi_arr[i])) for i in range(n_eta)],
        "kappa_bar_mean_per_eta": [float(np.nanmean(kbar_arr[i])) for i in range(n_eta)],
        "v_eff_mean_per_eta": [float(np.nanmean(veff_arr[i])) for i in range(n_eta)],
        "n_seeds": args.n_seeds,
        "effect_size_kappa_ordered_vs_disordered": d_info,
        "args": vars(args),
    }
    (out / "d6_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n[D6] HEADLINE")
    print(f"   φ:        η={eta_low:.2f} → {summary['phi_mean_per_eta'][0]:.3f}   "
          f"η={eta_high:.2f} → {summary['phi_mean_per_eta'][-1]:.3f}")
    print(f"   V_eff:    η={eta_low:.2f} → {summary['v_eff_mean_per_eta'][0]:.2f}   "
          f"η={eta_high:.2f} → {summary['v_eff_mean_per_eta'][-1]:.2f}")
    if d_info:
        print(f"   |d| (ordered vs disordered): {d_kappa:.2f}  "
              f"CI=[{d_info['ci_lower']:.2f}, {d_info['ci_upper']:.2f}]")


if __name__ == "__main__":
    main()
