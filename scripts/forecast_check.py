#!/usr/bin/env python3
"""Positive control before any rb3: is the contagion target forecastable at all?

    python scripts/forecast_check.py --workers 8                # full grid, ~10-30 min
    python scripts/forecast_check.py --quick --workers 4        # a few minutes

rb2 asked curvature to forecast herding reaching a second community and every
signal failed, including the oracle that defines the event (3 of 40). A test
whose positive control fails cannot say anything about the signal under test.
This script finds out, with simulation and agreement matrices only (no
curvature), whether any design in the CWS imitation family offers a target that
is forecastable in principle on a population whose community structure is
visible.

Target (fixed-time outcome, not a threshold crossing). For each seeded run, let
tau_1 be the first time some community aligns (block order > theta). At the
decision time t_d = tau_1 + delta, using only the window [t_d - window, t_d):

    y = 1  if herding reaches a second community after t_d
    y = 0  if it never does within the horizon
    runs where it already has by t_d, or with no first community, are excluded

Features at t_d, all oriented so higher means "will spread":

  ORACLE (privileged: needs the true community membership)
    oracle_leader_share   largest share of any OTHER community holding the
                          leading community's modal action (primary oracle,
                          declared here before any run)
    oracle_second         second-largest community alignment
    oracle_cross_agree    mean agreement between the leading community and the rest
  GRAPH-FREE (what a detector without membership sees)
    act_collision, act_top_share, density, order        higher = spread
    act_entropy, act_switch_rate                         lower  = spread

Pass rule for a (design, delta) cell, fixed here:
    primary oracle AUROC >= 0.70 with bootstrap lower bound >= 0.60
    recovery (same runs, same window) >= 0.70
    positive share in [0.25, 0.75] and at least 30 eligible runs

Reading:
  * no cell passes  -> the CWS imitation family cannot host a test of the
                       logic's predictive claim; write the audit paper (path A)
  * some cell passes -> those cells define rb3, and `room = oracle AUROC - best
                       graph-free AUROC` says how much a membership-free
                       detector such as curvature could at most add
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.geometry.agent_graph import _agreement_binary  # noqa: E402
from geomherd.signals.action_marginal import action_marginal_scalars  # noqa: E402
from geomherd.statistics import auroc_with_bootstrap_ci  # noqa: E402
from geomherd.substrates.cws import CwsParams, CwsSimulator  # noqa: E402

PASS = {"oracle_auroc": 0.70, "oracle_lo": 0.60, "recovery": 0.70,
        "pos_lo": 0.25, "pos_hi": 0.75, "min_eligible": 30}
PRIMARY_ORACLE = "oracle_leader_share"
ORACLE = ("oracle_leader_share", "oracle_second", "oracle_cross_agree")
FREE_UP = ("act_collision", "act_top_share", "density", "order")
FREE_DOWN = ("act_entropy", "act_switch_rate")
DELTAS = (50, 100, 200)

GRID = {"p_out": [0.005, 0.01, 0.02], "imitation_rate": [0.02, 0.03, 0.05],
        "kappa_ratio": [0.6, 0.8], "block_size": [24]}
QUICK = {"p_out": [0.005, 0.02], "imitation_rate": [0.03], "kappa_ratio": [0.6],
         "block_size": [24]}
FIXED = dict(imitation_weight=1.0, proposal_scale=0.2, seed_strength=3.0)


def features_at(A, blocks, block_order, order, t_d, window):
    """Every feature at decision time t_d, from the window [t_d - window, t_d)."""
    Aw = A[t_d - window:t_d]
    nb = int(blocks.max()) + 1
    lead = int(np.argmax(block_order[t_d - 1]))
    tail = A[max(0, t_d - 25):t_d]                    # last 25 steps, for stability
    vals, cnt = np.unique(tail[:, blocks == lead], return_counts=True)
    modal = vals[np.argmax(cnt)]
    share = [float((tail[:, blocks == b] == modal).mean()) for b in range(nb) if b != lead]
    srt = np.sort(block_order[t_d - 1])[::-1]
    W = _agreement_binary(Aw)
    lead_m = blocks == lead
    iu = np.triu_indices(A.shape[1], 1)
    am = action_marginal_scalars(Aw)
    same = (blocks[:, None] == blocks[None, :])[iu].astype(int)
    rec = auroc_with_bootstrap_ci(W[iu], same, n_boot=1)["auroc"]
    return {"oracle_leader_share": max(share) if share else np.nan,
            "oracle_second": float(srt[1]) if srt.size > 1 else np.nan,
            "oracle_cross_agree": float(W[np.ix_(lead_m, ~lead_m)].mean()),
            "act_collision": am["act_collision"], "act_top_share": am["act_top_share"],
            "act_entropy": am["act_entropy"], "act_switch_rate": am["act_switch_rate"],
            "density": float((W[iu] > 0.25).mean()), "order": float(order[t_d - 1]),
            "recovery": float(rec)}


def run_design(job):
    d, a = job
    N = 4 * d["block_size"]
    rows = []
    for seed in range(a["seed_offset"], a["seed_offset"] + a["seeds"]):
        p = CwsParams(n_noise=N, n_fund=4, horizon=a["horizon"], seed=seed, topology="block",
                      n_blocks=4, p_in=0.5, p_out=d["p_out"], kappa_ratio=d["kappa_ratio"],
                      imitation_rate=d["imitation_rate"], seed_block=0, seed_asset=0,
                      seed_time=a["seed_time"], **FIXED)
        o = CwsSimulator(p).simulate()
        t1 = o.event_time(a["theta"], "first_block")
        tsp = o.event_time(a["theta"], "spread")
        if t1 < 0:
            continue
        for delta in DELTAS:
            t_d = t1 + delta
            if t_d < a["window"] or t_d > a["horizon"] - 50:
                continue
            if 0 <= tsp <= t_d:
                continue                               # already spread: nothing to forecast
            f = features_at(o.actions, o.agent_block, o.block_order, o.order_parameter,
                            t_d, a["window"])
            rows.append({**d, "delta": delta, "seed": seed, "y": int(tsp > t_d), **f})
    return rows


def score(df):
    """One row per (design, delta): AUROCs, recovery, balance, pass flag."""
    import pandas as pd
    keys = list(GRID) + ["delta"]
    out = []
    for k, g in df.groupby(keys):
        y = g["y"].to_numpy(int)
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row.update({"n_eligible": int(len(g)), "pos_share": float(y.mean()) if len(y) else np.nan,
                    "recovery": float(g["recovery"].mean())})
        both = 0 < y.sum() < len(y)
        for f in ORACLE + FREE_UP + FREE_DOWN:
            s = g[f].to_numpy(float) * (-1.0 if f in FREE_DOWN else 1.0)
            if both and np.isfinite(s).sum() >= 10:
                r = auroc_with_bootstrap_ci(s, y, n_boot=500)
                row[f], row[f + "_lo"] = float(r["auroc"]), float(r["ci"][0])
            else:
                row[f], row[f + "_lo"] = np.nan, np.nan
        free = [row[f] for f in FREE_UP + FREE_DOWN if np.isfinite(row[f])]
        row["best_free"] = max(free) if free else np.nan
        row["room"] = row[PRIMARY_ORACLE] - row["best_free"] if free else np.nan
        row["passes"] = bool(
            np.isfinite(row[PRIMARY_ORACLE])
            and row[PRIMARY_ORACLE] >= PASS["oracle_auroc"]
            and row[PRIMARY_ORACLE + "_lo"] >= PASS["oracle_lo"]
            and row["recovery"] >= PASS["recovery"]
            and PASS["pos_lo"] <= row["pos_share"] <= PASS["pos_hi"]
            and row["n_eligible"] >= PASS["min_eligible"])
        out.append(row)
    return pd.DataFrame(out).sort_values(["passes", PRIMARY_ORACLE], ascending=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--seed-offset", type=int, default=30000,
                    help="a seed range no earlier scan or run has used")
    ap.add_argument("--horizon", type=int, default=1200)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--seed-time", type=int, default=300)
    ap.add_argument("--theta", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results_forecast_check")
    a = ap.parse_args(argv)
    grid = QUICK if a.quick else GRID
    designs = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    args = {"seeds": a.seeds, "seed_offset": a.seed_offset, "horizon": a.horizon,
            "window": a.window, "seed_time": a.seed_time, "theta": a.theta}
    # one job per (design, seed chunk), so workers stay busy on small grids too
    chunk = max(1, a.seeds // max(1, a.workers))
    jobs = [(d, dict(args, seed_offset=a.seed_offset + s, seeds=min(chunk, a.seeds - s)))
            for d in designs for s in range(0, a.seeds, chunk)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for part in ex.map(run_design, jobs) for r in part]
    import pandas as pd
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "forecast_runs.csv", index=False)
    if df.empty:
        print("no eligible runs: no community ever aligned")
        return 0
    s = score(df)
    s.to_csv(out / "forecast_check.csv", index=False)
    passing = s[s.passes].to_dict(orient="records")
    verdict = ("PATH B: some cells pass; they define rb3" if passing else
               "PATH A: no cell passes; the CWS imitation family cannot host the test")
    (out / "forecast_check.json").write_text(json.dumps(
        {"pass_rule": PASS, "primary_oracle": PRIMARY_ORACLE, "settings": args,
         "n_cells": int(len(s)), "n_passing": len(passing), "verdict": verdict,
         "passing": passing}, indent=2, default=float))
    pd.set_option("display.width", 240)
    cols = list(grid) + ["delta", "n_eligible", "pos_share", "recovery", PRIMARY_ORACLE,
                         PRIMARY_ORACLE + "_lo", "oracle_second", "best_free", "room", "passes"]
    print(s[cols].round(3).to_string(index=False))
    print(f"\n{len(passing)} of {len(s)} cells pass -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
