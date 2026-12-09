#!/usr/bin/env python3
"""Test the logic design's necessary condition, topology by topology.

    python scripts/logic_probe.py --seeds 8 --workers 8 --out results_probe

The design says curvature reads the ARRANGEMENT of agreement (cohesive cliques,
bridges between them). Two things must then hold, and this probe measures both
on every snapshot of every run:

1. Curvature is not a function of the action histogram. R^2 of each curvature
   channel regressed (with squares and cross terms) on graph-free statistics of
   the action marginal. On an exchangeable (mean-field) population the design
   itself predicts R^2 near 1; on a modular one it must be clearly lower.
2. What is left over is about the communities. The residual is correlated with
   the dispersion of alignment ACROSS communities (some aligned, some not), the
   state the clique/bridge reading is about, after the same controls.

It also reports how well the behavioural graph recovers the planted coupling:
edge-level AUROC of agreement weight for same-community pairs, for synchronous
agreement and for the lagged imitation kernel.

No event labels are used, so the probe runs before any pre-registered study and
cannot leak into one.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph  # noqa: E402
from geomherd.geometry.ollivier_ricci import (OllivierRicciCurvature,  # noqa: E402
                                              augmented_forman_ricci)
from geomherd.geometry.sign_decomposition import (SignDecompositionConfig,  # noqa: E402
                                                  spectrum_scalars)
from geomherd.signals.action_marginal import action_marginal_scalars  # noqa: E402
from geomherd.statistics import auroc_with_bootstrap_ci  # noqa: E402
from geomherd.substrates.cws import CwsParams, CwsSimulator  # noqa: E402

#: Same imitation rate in both, so the only difference is who an agent can copy:
#: anyone (exchangeable, the design predicts NO geometric information) or a
#: neighbour on a modular network (the design predicts cliques and bridges).
TOPOLOGIES = {
    "meanfield": dict(topology="meanfield", kappa_ratio=0.8, imitation_rate=0.05),
    "block": dict(topology="block", n_blocks=4, p_in=0.5, p_out=0.02,
                  kappa_ratio=0.8, imitation_rate=0.05),
}
CURV = ("kappa_bar", "kappa_pos_mass", "beta_minus", "kappa_bar_hop", "afr3")


def _curv(d):
    return [c for c in CURV if c in d and d[c].notna().any()]
ACT = ("act_collision", "act_entropy", "act_top_share", "act_switch_rate")


def lagged_imitation(A: np.ndarray, null_action: int = 0) -> np.ndarray:
    from geomherd.geometry.agent_graph import _agreement_imitation
    return _agreement_imitation(A, null_action)


def topologies_from_design(path: str) -> dict:
    """The best qualifying design from design_scan.json, and its mean-field twin.

    Both arms get the same imitation, noise and coupling strength, so the only
    difference is WHO an agent can copy. The seed is left out: the probe is about
    whether structure is visible, not about the cascade.
    """
    d = json.loads(Path(path).read_text())
    if not d.get("qualifying"):
        raise SystemExit(f"{path} has no qualifying design; run the scan or pick one by hand")
    b = d["qualifying"][0]
    common = dict(kappa_ratio=b["kappa_ratio"], imitation_rate=b["imitation_rate"],
                  imitation_weight=b["imitation_weight"], proposal_scale=b["proposal_scale"])
    return {"meanfield": dict(topology="meanfield", **common),
            "block": dict(topology="block", n_blocks=d["settings"]["n_blocks"],
                          p_in=d["settings"]["p_in"], p_out=b["p_out"], **common),
            "_n": int(b["n_agents"])}


def one_run(job):
    topo, seed, args = job
    topos = args.get("topologies") or TOPOLOGIES
    p = CwsParams(n_noise=args["n"], n_fund=4, horizon=args["T"], seed=seed,
                  **topos[topo])
    out = CwsSimulator(p).simulate()
    A = out.actions
    cfg = AgentGraphConfig(window=args["window"])
    orc = OllivierRicciCurvature()
    orc_h = OllivierRicciCurvature(metric="hop")
    scfg = SignDecompositionConfig()
    rows, rec = [], []
    blocks = out.agent_block if out.agent_block is not None else np.zeros(A.shape[1], int)
    same = (blocks[:, None] == blocks[None, :])
    iu = np.triu_indices(A.shape[1], 1)
    for t in range(args["window"], A.shape[0] + 1, args["stride"]):
        Aw = A[t - args["window"]:t]
        W = build_agent_graph(Aw, cfg)
        K = orc.compute(W)
        v = K[iu]
        s = spectrum_scalars(v[np.isfinite(v)], scfg)
        if args.get("hop", True):
            kh = orc_h.compute(W)[iu]
            sh = spectrum_scalars(kh[np.isfinite(kh)], scfg)
        else:
            sh = {"kappa_bar": np.nan}
        kf = augmented_forman_ricci(W)[iu]
        kf = kf[np.isfinite(kf)]
        am = action_marginal_scalars(Aw)
        bo = (out.block_order[t - 1] if out.block_order is not None
              else np.array([out.order_parameter[t - 1]]))
        # Edge-level reading of the sign: are negatively curved edges the
        # between-community ones, and positively curved edges within?
        e = W[iu] > 0
        cross = ~same[iu]
        fin = np.isfinite(v)
        neg = e & fin & (v < scfg.kappa_minus)
        pos = e & fin & (v > scfg.kappa_plus)
        edge_sign = {"base_cross_share": float(cross[e].mean()) if e.any() else np.nan,
                     "neg_cross_share": float(cross[neg].mean()) if neg.any() else np.nan,
                     "pos_within_share": float((~cross)[pos].mean()) if pos.any() else np.nan}
        row = {"topology": topo, "seed": seed, "t": t, **edge_sign,
               "kappa_bar": s["kappa_bar"], "kappa_pos_mass": s["kappa_pos_mass"],
               "beta_minus": s["beta_minus"], "kappa_bar_hop": sh["kappa_bar"],
               "afr3": float(kf.mean()) if kf.size else np.nan,
               "density": float((W[iu] > 0).mean()),
               "order": float(out.order_parameter[t - 1]),
               "block_dispersion": float(np.std(bo)), **am}
        rows.append(row)
        if out.agent_block is not None and t % (4 * args["stride"]) == args["window"] % (4 * args["stride"]):
            rec.append((same[iu].astype(int), build_agent_graph(Aw, cfg)[iu],
                        lagged_imitation(Aw)[iu]))
    recovery = {}
    if rec:
        y = np.concatenate([r[0] for r in rec])
        for k, name in ((1, "synchronous"), (2, "imitation")):
            x = np.concatenate([r[k] for r in rec])
            recovery[name] = float(auroc_with_bootstrap_ci(x, y, n_boot=1)["auroc"])
    return rows, recovery


def _design(X: np.ndarray) -> np.ndarray:
    """Linear, square and pairwise terms: a flexible function of the controls."""
    cols = [np.ones(len(X))] + [X[:, i] for i in range(X.shape[1])]
    cols += [X[:, i] * X[:, j] for i in range(X.shape[1]) for j in range(i, X.shape[1])]
    return np.column_stack(cols)


def residual(y: np.ndarray, X: np.ndarray):
    D = _design(X)
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    r = y - D @ beta
    return r, 1.0 - r.var() / y.var()


def analyse(rows: list[dict]) -> dict:
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df.dropna(subset=_curv(df) + list(ACT) + ["density"])
    out = {}
    for topo, d in df.groupby("topology"):
        X = d[list(ACT)].to_numpy(float)
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        bd_r, _ = residual(d["block_dispersion"].to_numpy(float), X)
        res = {}
        for c in _curv(d):
            r, r2 = residual(d[c].to_numpy(float), X)
            rho = float(np.corrcoef(r, bd_r)[0, 1]) if np.std(bd_r) > 0 else float("nan")
            res[c] = {"r2_on_action_marginal": round(float(r2), 4),
                      "residual_corr_with_block_dispersion": round(rho, 4)}
        r_den, r2d = residual(d["density"].to_numpy(float), X)
        res["density"] = {"r2_on_action_marginal": round(float(r2d), 4),
                          "residual_corr_with_block_dispersion":
                              round(float(np.corrcoef(r_den, bd_r)[0, 1]), 4)
                              if np.std(bd_r) > 0 else float("nan")}
        es = {k: round(float(d[k].mean()), 4) for k in
              ("base_cross_share", "neg_cross_share", "pos_within_share") if k in d}
        out[topo] = {"n_snapshots": int(len(d)), "channels": res, "edge_sign": es}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--T", type=int, default=900)
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results_probe")
    ap.add_argument("--no-hop", action="store_true", help="skip the hop-metric pass (half the cost)")
    ap.add_argument("--design", default=None,
                    help="design_scan.json: probe its best qualifying design and that design's mean-field twin")
    a = ap.parse_args(argv)
    args = {"n": a.n, "T": a.T, "window": a.window, "stride": a.stride, "hop": not a.no_hop}
    topos = dict(TOPOLOGIES)
    if a.design:
        topos = topologies_from_design(a.design)
        args["n"] = topos.pop("_n")
        args["topologies"] = topos
    jobs = [(topo, s, args) for topo in topos for s in range(a.seeds)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one_run, jobs))
    rows = [r for rr, _ in res for r in rr]
    rec = {}
    for (topo, _, _), (_, recv) in zip(jobs, res):
        for k, v in recv.items():
            rec.setdefault(topo, {}).setdefault(k, []).append(v)
    summary = {"settings": {**{k: v for k, v in args.items() if k != "topologies"},
                            "seeds": a.seeds, "topologies": topos},
               "identifiability": analyse(rows),
               "planted_coupling_recovery_auroc":
                   {t: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for t, d in rec.items()}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "snapshots.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
