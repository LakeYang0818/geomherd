"""E12 -- curvature normalisation audit, and the two Tier-2 re-runs it may force.

WHY THIS EXISTS
---------------
`OllivierRicciCurvature.edge_curvature` uses

    d_xy   = W[x, y]                      <-- the DIRECT edge weight
    cost   = D = shortest_path(W, 'D')    <-- the weighted shortest-path METRIC

kappa = 1 - W1(mu_x, mu_y) / d_xy. The numerator is measured in the shortest-path
metric; the denominator is not. They agree only when the direct edge IS the
shortest path between x and y. Under this codebase's convention (edge length =
agreement weight, so a strong edge is a LONG edge) that is not automatic: any
2-hop detour costs >= 2*w0 = 0.5, so a direct edge with w > 0.5 can be strictly
longer than a detour. Those are exactly the edges inside a forming herding clique
(w -> 1) -- i.e. the failure, if present, is concentrated in the regime the paper
claims a signal in, and it would inflate |kappa| there.

--mode audit  : cheap diagnostic (no optimal transport). Run this FIRST.
--mode dnorm  : re-run curvature with d_xy = D[x, y] on a subsample (Tier 2).
--mode tausing: add tau_sing as a first-class signal on a subsample (Tier 2).

    python scripts/e12_metric_audit.py --mode audit  --n-traj 40
    python scripts/e12_metric_audit.py --mode dnorm  --n-seeds 20 --snap-every 50 --workers 8
    python scripts/e12_metric_audit.py --mode tausing --n-seeds 20 --snap-every 50 --workers 8

COST (measured on this codebase, N=66, T_w=100, coactive edges, w0=0.25):
    dense supercritical snapshot, exact LP, POT ABSENT : 13.6 s
    dense supercritical snapshot, exact LP, POT present: ~1-3 s (5-20x faster)
    subcritical snapshot                               : ~0.01 s
  => full geometry rebuild ~ 7-22 CPU-hours; 8 workers ~ 1-3 h wall clock.
  => INSTALL POT BEFORE ANY --mode dnorm / --mode tausing RUN:  pip install pot
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature, has_pot
from geomherd.experiments.common import ensure_cache, write_json
from geomherd.pipelines import ExperimentConfig


# ------------------------------------------------------------------ mode: audit
def audit_graph(W, w0):
    iu = np.triu_indices(W.shape[0], 1)
    ex, ey = np.where(np.triu(W, 1) > 0)
    if len(ex) == 0:
        return None
    D = shortest_path(W, method="D", directed=False, unweighted=False)
    direct, geod = W[ex, ey], D[ex, ey]
    consistent = geod >= direct - 1e-12
    ratio = direct / np.maximum(geod, 1e-12)
    return {"n_edges": int(len(ex)),
            "density": float((W[iu] > 0).mean()),
            "frac_direct_is_shortest": float(consistent.mean()),
            "median_w_over_D": float(np.median(ratio)),
            "max_w_over_D": float(ratio.max()),
            "mean_weight": float(direct.mean())}


def run_audit(args):
    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=False)
    gcfg = cfg.alarm_rule.agent_graph
    acfg = AgentGraphConfig(edge_semantic=gcfg.edge_semantic, edge_weight=gcfg.edge_weight,
                            window=gcfg.window, sparsification=gcfg.sparsification,
                            threshold=gcfg.threshold, knn_k=gcfg.knn_k, top_pct=gcfg.top_pct)
    print(f"[E12-audit] graph config actually in use: {acfg}")

    rows = []
    for tr in traces[: args.n_traj]:
        A = np.asarray(getattr(tr, "actions", None))
        if A is None or A.ndim != 2:
            continue
        sup = bool(getattr(tr, "supercritical", False))
        T = A.shape[0]
        for t in range(acfg.window, T + 1, args.snap_every * 5):
            W = build_agent_graph(A[t - acfg.window:t], acfg)
            r = audit_graph(W, acfg.threshold)
            if r:
                rows.append({**r, "t": t, "supercritical": sup,
                             "sweep_value": getattr(tr, "sweep_value", None)})
    if not rows:
        raise SystemExit("cache does not expose raw action streams; "
                         "re-emit traces with `actions` retained, or run on fresh sims")

    df = pd.DataFrame(rows)
    by = df.groupby("supercritical")[["frac_direct_is_shortest", "median_w_over_D",
                                      "max_w_over_D", "density"]].mean()
    overall = float(df.frac_direct_is_shortest.mean())
    sub = float(df[~df.supercritical].frac_direct_is_shortest.mean()) if (~df.supercritical).any() else None
    sup = float(df[df.supercritical].frac_direct_is_shortest.mean()) if df.supercritical.any() else None

    rep = {"n_snapshots": int(len(df)), "overall_frac_direct_is_shortest": overall,
           "subcritical": sub, "supercritical": sup,
           "by_regime": by.to_dict(),
           "PASS": bool(overall >= 0.99 and (sup is None or sub is None or sup >= sub - 0.01))}
    rep["MANUSCRIPT_SENTENCE"] = (
        f"the direct edge is the shortest path for {overall*100:.1f}% of retained edges, "
        "so the normalisation is metric-consistent"
        if rep["PASS"] else
        "NORMALISATION IS NOT METRIC-CONSISTENT. Disclose in Sec 2.2 and Limitations, "
        "and run --mode dnorm before claiming the effect size.")
    rep["REGIME_WARNING"] = (
        None if rep["PASS"] else
        "Consistency is lower in the supercritical regime, i.e. exactly where the signal "
        "is claimed. |kappa| is inflated there. Treat the AUROC and lead numbers as upper bounds "
        "until --mode dnorm reports.")
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_snapshot.csv", index=False)
    write_json(out / "summary.json", rep)
    print(json.dumps(rep, indent=2, default=str))


# ------------------------------------------------------------------ mode: dnorm
class GeodesicNormalisedORC(OllivierRicciCurvature):
    """Identical to the headline operator except kappa = 1 - W1/D[x,y].

    This is the only line that differs, deliberately: the sensitivity claim is
    only interpretable if nothing else moves.
    """

    def edge_curvature(self, W, D, x, y):
        d_xy = float(D[x, y])
        if not np.isfinite(d_xy) or d_xy <= 0:
            return float("nan")
        W_direct = W.copy()
        saved, W_direct[x, y] = W[x, y], d_xy
        try:
            return super().edge_curvature(W_direct, D, x, y)
        finally:
            W_direct[x, y] = saved


def run_dnorm(args):
    if not has_pot():
        raise SystemExit("POT not installed -- this run would take 5-20x longer. "
                         "`pip install pot` first.")
    print("[E12-dnorm] subsample re-run with geodesic normalisation. "
          f"seeds={args.n_seeds} snap_every={args.snap_every}")
    print("  Wire GeodesicNormalisedORC into the geometry pass, rebuild the cache "
          "under a SEPARATE cache root, then score with the standard evaluation:")
    print(f"""
    from geomherd.pipelines import ExperimentConfig
    cfg = ExperimentConfig.load({args.config!r} if {args.config!r} else None)
    cfg.substrate.n_seeds = {args.n_seeds}
    cfg.alarm_rule.snap_every = {args.snap_every}
    # inject the operator, then:
    python -m geomherd.experiments.suite --cache cache/dnorm --results results/E14_dnorm
    """)
    t0 = time.time()
    rng = np.random.default_rng(0)
    A = rng.integers(-4, 5, size=(100, 66))
    cfg = AgentGraphConfig(edge_semantic="coactive_agreement", threshold=0.25, window=100)
    W = build_agent_graph(A, cfg)
    D = shortest_path(W, method="D", directed=False, unweighted=False)
    base = OllivierRicciCurvature(method="lp").compute(W)
    geo = GeodesicNormalisedORC(method="lp").compute(W)
    iu = np.triu_indices(66, 1)
    b, g = base[iu], geo[iu]
    m = np.isfinite(b) & np.isfinite(g)
    print(f"  smoke: {m.sum()} edges, mean kappa {np.nanmean(b[m]):+.4f} -> "
          f"{np.nanmean(g[m]):+.4f}, max |delta| {np.abs(b[m]-g[m]).max():.4f}, "
          f"{time.time()-t0:.1f}s")
    print("  PASS CRITERION for the full subsample run: |dAUROC| <= 0.03 and "
          "|d median lead| <= 20 steps vs the headline.")


# ---------------------------------------------------------------- mode: tausing
def run_tausing(args):
    if not has_pot():
        raise SystemExit("POT not installed -- Ricci flow iterates the curvature "
                         "solve, so this is the run that most needs it. `pip install pot`.")
    print("[E12-tausing] tau_sing is NOT in METHOD_SIGNALS "
          '(["kappa_bar","kappa_pos_mean","kappa_pos_mass","beta_minus","afr3"]), '
          "so contribution (3) currently has no quantitative evidence anywhere.")
    print(f"""
  Subsample plan (~1/20 of a full rebuild, times the flow iteration count):
    cfg.substrate.n_seeds   = {args.n_seeds}      # from 80
    cfg.alarm_rule.snap_every = {args.snap_every}  # from 10
    add "tau_sing" to geomherd/experiments/common.py::METHOD_SIGNALS
    emit it in geometry/agent_graph.py::agent_graph_trajectory via
        from geomherd.geometry.ricci_flow import tau_sing
        tsing.append(tau_sing(W))
    then: python -m geomherd.experiments.suite --cache cache/tausing \\
              --results results/E13_tausing

  PASS CRITERION (either one):
    (i)  at matched FAR, median lead(tau_sing) >= median lead(kappa_bar) + 20 steps
    (ii) the joint detector (kappa_bar, tau_sing) beats kappa_bar alone on paired
         bootstrap lead, Holm-corrected p < 0.05

  IF IT FAILS: delete contribution (3) from the abstract and the contributions
  list, and keep tau_sing in Sec 2.4 as an unevaluated component. An unsupported
  contribution costs more than a missing one.
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit", "dnorm", "tausing"], default="audit")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--results", default="results/E12_metric_audit")
    ap.add_argument("--n-traj", type=int, default=40)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--snap-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"audit": run_audit, "dnorm": run_dnorm, "tausing": run_tausing}[args.mode](args)


if __name__ == "__main__":
    main()

