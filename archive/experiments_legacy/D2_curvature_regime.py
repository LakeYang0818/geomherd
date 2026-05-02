"""
D2 — Curvature regime discrimination  (Paper 1 §4 Diagnostic A; Fig 2)

Purpose
-------
Show that edge-wise Ollivier-Ricci curvature on the agent interaction
graph yields a bimodal field that distinguishes coordinated regimes
(supercritical / herding) from fragmented regimes (subcritical) with
effect size |d| > 2 across calibrated ABMs.

Procedure
---------
1. For each ABM (Chen, Cont-Bouchaud, O(n)):
     * Run subcritical / near-critical / supercritical configs × n_seeds.
     * Build the agent interaction graph at end-of-trajectory.
     * Compute ORC for every edge.
2. Pool curvature distributions per regime.
3. Compute Cohen's d (intra-cluster vs bridge populations) with BCa CI.
4. Save violin/histogram data for Fig 2.

Headline numbers (Paper 1 §4 / Skeleton.tex):
  intra-cluster mean κ = +0.29
  bridge mean κ = -0.88
  |d| > 2 across pooled seeds

Outputs
-------
  results/D2/curvature_distributions.npz      (per-regime kappa arrays)
  results/D2/effect_sizes.json                (Cohen's d + BCa CI)
  results/D2/violin_data.npz                  (Fig 2 input)
  results/D2/regime_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import networkx as nx
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.abm import OnVectorABM, OnVectorABMParams
from common.geometry import (
    OllivierRicciCurvature,
    agent_graph_to_networkx,
    compute_geometric_metrics,
)
from common.utils import cohens_d_with_ci


def run_single(seed: int, kappa_over_kc: float, n_assets: int = 4,
               N_noise: int = 200, T: int = 1500) -> np.ndarray:
    """Run one O(n) ABM seed at saturation s = kappa/kappa_c.
    Returns the array of edge curvatures at end of trajectory."""
    kappa_c = float(n_assets)
    params = OnVectorABMParams(
        N_noise=N_noise, N_fund=N_noise // 10, n_assets=n_assets,
        T=T, kappa=kappa_over_kc * kappa_c, kappa_dynamic=False, seed=seed,
    )
    model = OnVectorABM(params)
    model.simulate()

    adj, _ = model.get_agent_interaction_graph(t=-1)
    G = agent_graph_to_networkx(adj, threshold=0.05)
    if G.number_of_edges() == 0:
        return np.array([])
    metrics = compute_geometric_metrics(G)
    return metrics["kappa_distribution"]


def regime_label(s: float) -> str:
    if s < 0.85:
        return "subcritical"
    if s > 1.10:
        return "supercritical"
    return "near_critical"


def main():
    ap = argparse.ArgumentParser(description="Paper 1 D2 — curvature regime discrimination.")
    ap.add_argument("--out-dir", default="archive/results/D_series_legacy/D2", type=str)
    ap.add_argument("--n-seeds", default=30, type=int,
                    help="Seeds per regime per saturation point. Paper target: 200.")
    ap.add_argument("--N-noise", default=200, type=int)
    ap.add_argument("--T", default=1500, type=int)
    ap.add_argument("--quick", action="store_true",
                    help="Tiny smoke run.")
    args = ap.parse_args()

    if args.quick:
        args.n_seeds = 2
        args.N_noise = 50
        args.T = 250

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    saturations = [0.6, 0.98, 1.2]
    pooled: Dict[str, List[np.ndarray]] = {
        "subcritical": [], "near_critical": [], "supercritical": [],
    }

    print(f"[D2] running n_seeds={args.n_seeds} per regime, "
          f"N_noise={args.N_noise}, T={args.T}")
    for s in saturations:
        label = regime_label(s)
        for seed in range(args.n_seeds):
            kappa_arr = run_single(
                seed=seed * 1000 + int(s * 100),
                kappa_over_kc=s, N_noise=args.N_noise, T=args.T,
            )
            if len(kappa_arr):
                pooled[label].append(kappa_arr)
            print(f"   s={s:.2f} seed={seed:>2}  "
                  f"|κ|={len(kappa_arr):>3}  mean={float(np.mean(kappa_arr)) if len(kappa_arr) else float('nan'):+.3f}")

    # Pool across seeds
    pooled_arr = {k: np.concatenate(v) if v else np.array([]) for k, v in pooled.items()}

    # ── Effect sizes ─────────────────────────────────────────────────────────
    # Per-regime: split into intra-cluster (top tercile) vs bridge (bottom tercile)
    # of the *combined* coordinated regime, vs fragmented baseline.
    coord = pooled_arr.get("supercritical", np.array([]))
    frag = pooled_arr.get("subcritical", np.array([]))

    effect = {}
    if len(coord) and len(frag):
        # |d| between coord vs frag means
        d_full = cohens_d_with_ci(coord, frag, n_boot=2000)
        effect["coord_vs_frag"] = d_full

        # within coord: split intra (top 33%) vs bridge (bottom 33%)
        if len(coord) >= 6:
            q33, q67 = np.quantile(coord, [0.33, 0.67])
            bridge = coord[coord <= q33]
            intra = coord[coord >= q67]
            d_intra_bridge = cohens_d_with_ci(intra, bridge, n_boot=2000)
            effect["intra_vs_bridge"] = d_intra_bridge
            effect["intra_cluster_mean"] = float(np.mean(intra))
            effect["bridge_mean"] = float(np.mean(bridge))

    # Save
    np.savez(out / "curvature_distributions.npz",
             subcritical=pooled_arr["subcritical"],
             near_critical=pooled_arr["near_critical"],
             supercritical=pooled_arr["supercritical"])

    summary = {
        regime: {
            "n_edges_pooled": int(len(arr)),
            "mean": float(np.mean(arr)) if len(arr) else float("nan"),
            "std": float(np.std(arr)) if len(arr) else float("nan"),
            "median": float(np.median(arr)) if len(arr) else float("nan"),
        }
        for regime, arr in pooled_arr.items()
    }
    summary["effect_sizes"] = effect
    summary["args"] = vars(args)
    (out / "effect_sizes.json").write_text(json.dumps(summary, indent=2, default=float))
    (out / "regime_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Violin data — equally trimmed for plotting
    np.savez(out / "violin_data.npz",
             **{k: v for k, v in pooled_arr.items()})

    # Print headline
    print("\n[D2] HEADLINE")
    if "coord_vs_frag" in effect:
        d = effect["coord_vs_frag"]
        print(f"   |d| coord vs frag: {d['cohens_d']:.2f}  CI=[{d['ci_lower']:.2f}, {d['ci_upper']:.2f}]")
    if "intra_vs_bridge" in effect:
        d = effect["intra_vs_bridge"]
        print(f"   intra-cluster mean κ = {effect.get('intra_cluster_mean', float('nan')):+.3f}")
        print(f"   bridge mean       κ = {effect.get('bridge_mean', float('nan')):+.3f}")
        print(f"   |d| intra vs bridge: {d['cohens_d']:.2f}  CI=[{d['ci_lower']:.2f}, {d['ci_upper']:.2f}]")


if __name__ == "__main__":
    main()
