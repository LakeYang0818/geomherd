
"""Is the cheap flow backend the same experiment as the exact one?

    python -m geomherd_ext.flow_audit --config experiments/E01_lead_time_cws/config.yaml
    python -m geomherd_ext.flow_audit --config ... --n 6 --max-snapshots 20

`tau_sing` is only computable at all because the flow is driven by a closed-form
Forman curvature rather than by Ollivier: the flow needs a curvature evaluation
per iteration, so an Ollivier-driven flow costs `max_iter` times the most
expensive operation in the project. That substitution is a **modelling choice,
not a free optimisation**, and the two backends visibly disagree on hand-built
graphs -- a barbell pinches at 10 under Ollivier and 3 under Forman.

This audit re-simulates a handful of trajectories, recomputes the snapshot
graphs, and runs both flows on the same graphs. It reports rank agreement
(Spearman), the censoring rate under each, and the raw disagreement. It needs
the config rather than the cache because snapshot graphs are not persisted --
only the scalars derived from them are.

Read the result as a gate on the *claim*, not on the code:

* high rank agreement -> the cheap backend orders trajectories the way the exact
  one would, and `tau_sing` may be reported with the substitution disclosed;
* low rank agreement -> `tau_sing` is a statistic of the Forman flow
  specifically. Either say exactly that, or drop contribution 3. On the WO-4
  cache `tau_sing` scored AUROC 0.493, so the honest reading is that there is
  nothing here worth the extra compute either way.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
from geomherd.geometry.ricci_flow import RicciFlowConfig, flow_diagnostics
from geomherd.pipelines import ExperimentConfig
from geomherd.pipelines.trajectory import AGENT_GRAPH_KEYS, simulate


def _spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")

    def rank(v):
        o = np.argsort(v, kind="mergesort")
        r = np.empty(v.size)
        r[o] = np.arange(v.size)
        return r

    rx, ry = rank(x[m]), rank(y[m])
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="experiments/E01_lead_time_cws/config.yaml")
    ap.add_argument("--out", default="results/wo5")
    ap.add_argument("--n", type=int, default=4, help="trajectories to re-simulate")
    ap.add_argument("--max-snapshots", type=int, default=15,
                    help="snapshots per trajectory; the ORC flow is the cost here")
    a = ap.parse_args(argv)

    cfg = ExperimentConfig.load(a.config)
    ar = cfg.alarm_rule
    agcfg = AgentGraphConfig(**{k: getattr(ar.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    orc = OllivierRicciCurvature(method=ar.curvature.method, alpha=ar.curvature.alpha)
    base = dict(eps=ar.ricci_flow.eps, max_iter=ar.ricci_flow.max_iter,
                neck_kappa=ar.ricci_flow.neck_kappa,
                weight_sigma=ar.ricci_flow.weight_sigma,
                heavy_quantile=ar.ricci_flow.heavy_quantile,
                normalise=ar.ricci_flow.normalise)
    c_afr = RicciFlowConfig(curvature="afr3", **base)
    c_orc = RicciFlowConfig(curvature="orc", **base)

    levels = list(cfg.substrate.sweep_values)
    picks = [(float(levels[i % len(levels)]), i) for i in range(a.n)]
    rows, t_afr, t_orc = [], 0.0, 0.0
    for sv, seed in picks:
        out = simulate(cfg, sv, seed)
        A = out.actions
        t = agcfg.window
        k = 0
        while t <= A.shape[0] and k < a.max_snapshots:
            W = build_agent_graph(A[t - agcfg.window:t], agcfg)
            t0 = time.time()
            fa = flow_diagnostics(W, c_afr, orc)
            t_afr += time.time() - t0
            t0 = time.time()
            fo = flow_diagnostics(W, c_orc, orc)
            t_orc += time.time() - t0
            rows.append({"sweep_value": sv, "seed": seed, "snapshot": k,
                         "tau_afr3": fa["tau_sing"], "tau_orc": fo["tau_sing"],
                         "cens_afr3": fa["censored"], "cens_orc": fo["censored"],
                         "margin_afr3": fa["neck_margin"],
                         "margin_orc": fo["neck_margin"]})
            t += ar.snap_every
            k += 1
    df = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out) / "flow_backend_audit.csv", index=False)

    rho = _spearman(df["tau_afr3"], df["tau_orc"])
    exact = float((df["tau_afr3"] == df["tau_orc"]).mean())
    summary = {
        "n_snapshots": len(df), "spearman_tau": rho, "exact_agreement": exact,
        "mean_tau_afr3": float(df["tau_afr3"].mean()),
        "mean_tau_orc": float(df["tau_orc"].mean()),
        "censoring_afr3": float(df["cens_afr3"].mean()),
        "censoring_orc": float(df["cens_orc"].mean()),
        "seconds_afr3": t_afr, "seconds_orc": t_orc,
        "orc_cost_multiple": (t_orc / t_afr) if t_afr > 0 else float("nan"),
    }
    print(df.head(12).to_string(index=False))
    print()
    for k, v in summary.items():
        print(f"  {k:22s} {v}")
    json.dump(summary, open(Path(a.out) / "flow_backend_audit.json", "w"),
              indent=2, default=str)
    print()
    if not np.isfinite(rho):
        print("  rank agreement undefined -- one backend is constant on this sample.")
    elif rho >= 0.8:
        print("  The cheap backend orders snapshots the way the exact one does. "
              "tau_sing may be reported with the substitution disclosed.")
    else:
        print("  The backends do NOT agree on ordering. tau_sing is then a "
              "statistic of the Forman flow specifically, not of 'the Ricci "
              "flow'. Say exactly that, or drop contribution 3. Note that on the "
              "WO-4 cache tau_sing scored AUROC 0.493 either way, so the cheaper "
              "resolution is to demote it and keep the flow as a described "
              "descriptor.")
    print(f"\n  wrote {a.out}/flow_backend_audit.{{csv,json}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


