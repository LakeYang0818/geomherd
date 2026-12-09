#!/usr/bin/env python3
"""Choose the rb2 substrate before any curvature is computed.

    python scripts/design_scan.py --workers 8                 # the default grid
    python scripts/design_scan.py --quick --workers 4         # a few minutes

Simulation only, plus agreement matrices: no curvature, no cache, no labels used
to tune anything downstream. For every design in the grid, and for each seed, it
runs the seeded cascade AND an unseeded control, then reports:

  recovery_sync / recovery_imit   AUROC of agreement weight for same-community pairs
                                  (synchronous kernel, lagged-imitation kernel),
                                  window --window, before any event. The precondition:
                                  a graph that cannot see the communities cannot have
                                  geometry about them.
  seeded_first_rate               share of seeded runs whose FIRST community to align
                                  is the seeded one (the cascade starts where it should)
  spread_rate                     seeded runs where a second community aligns
  spread_delay_steps              median time from first to second community aligning
  spontaneous_first_rate          unseeded runs where some community aligns (reported)
  spontaneous_spread_rate         unseeded runs where herding reaches a second community:
                                  these are the negatives for the spread target, so this
                                  one carries a bar
  global_rate                     seeded runs with a global event
  runway_ok_rate                  spread events after the dead time (window + baseline)

and marks a design QUALIFIES when every pre-set bar below holds. The bars are
fixed here, before the scan runs, and are the ones docs/LOGIC_AUDIT.md section 7
calls for. Results: design_scan.csv (one row per design) and design_scan.json
(the qualifying designs, best first).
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

from geomherd.geometry.agent_graph import _agreement_binary, _agreement_imitation  # noqa: E402
from geomherd.statistics import auroc_with_bootstrap_ci  # noqa: E402
from geomherd.substrates.cws import CwsParams, CwsSimulator  # noqa: E402

BARS = {
    "recovery_imit": 0.70,        # the graph can see the communities
    "seeded_first_rate": 0.70,    # the cascade starts in the seeded community
    "spread_rate": 0.60,          # and reaches a second one in most runs
    "spontaneous_spread_max": 0.25,  # without the seed, herding rarely crosses communities
    "runway_ok_rate": 0.70,       # spread happens after the detector can fire
    "spread_delay_min": 50,       # steps between first and second community
}

#: Imitation makes communities visible but, copied in full and often, also makes
#: every community reach consensus on its own (voter dynamics). Partial copying
#: (`imitation_weight`) and noisier moves (`proposal_scale`) are the knobs that keep
#: communities diverse until the seed arrives, so both are scanned.
GRID = {
    "imitation_rate": [0.01, 0.02, 0.05],
    "imitation_weight": [0.3, 1.0],
    "proposal_scale": [0.08, 0.20],
    "p_out": [0.005, 0.02],
    "block_size": [12, 20],
    "kappa_ratio": [0.6, 0.8],
    "seed_strength": [3.0],
    "theta_block": [0.7, 0.8],
}
#: Local refinement around the first confirmed-near-miss (recovery 0.688 on fresh
#: seeds against a 0.70 bar): more copying and fewer cross-community links, the two
#: levers that raise recovery, holding the cascade knobs fixed.
LOCAL = {"imitation_rate": [0.02, 0.03], "imitation_weight": [1.0], "proposal_scale": [0.2],
         "p_out": [0.002, 0.005], "block_size": [20, 24], "kappa_ratio": [0.6],
         "seed_strength": [3.0], "theta_block": [0.7]}
QUICK = {"imitation_rate": [0.02, 0.05], "imitation_weight": [0.3], "proposal_scale": [0.2],
         "p_out": [0.005, 0.02], "block_size": [20], "kappa_ratio": [0.6, 0.8],
         "seed_strength": [3.0], "theta_block": [0.7]}


def _recovery(A, blocks, window, t_end):
    iu = np.triu_indices(A.shape[1], 1)
    same = (blocks[:, None] == blocks[None, :])[iu].astype(int)
    lo = max(0, t_end - window)
    if t_end - lo < 10:
        return np.nan, np.nan
    seg = A[lo:t_end]
    s = auroc_with_bootstrap_ci(_agreement_binary(seg)[iu], same, n_boot=1)["auroc"]
    i = auroc_with_bootstrap_ci(_agreement_imitation(seg)[iu], same, n_boot=1)["auroc"]
    return float(s), float(i)


def one_design(job):
    d, a = job
    n_blocks = a["n_blocks"]
    N = n_blocks * d["block_size"]
    base = dict(n_noise=N, n_fund=4, horizon=a["horizon"], topology="block",
                n_blocks=n_blocks, p_in=a["p_in"], p_out=d["p_out"],
                kappa_ratio=d["kappa_ratio"], imitation_rate=d["imitation_rate"],
                imitation_weight=d["imitation_weight"], proposal_scale=d["proposal_scale"])
    th = d["theta_block"]
    dead = a["window"] + a["baseline"]
    rec_s, rec_i, first_seeded, spread, delay, glob, runway, spont, spont_sp = (
        [] for _ in range(9))
    off = int(a.get("seed_offset", 0))
    for seed in range(off, off + a["seeds"]):
        o = CwsSimulator(CwsParams(seed=seed, seed_block=0, seed_asset=0,
                                   seed_strength=d["seed_strength"],
                                   seed_time=a["seed_time"], **base)).simulate()
        f = o.event_time(th, "first_block")
        sp = o.event_time(th, "spread")
        glob.append(o.event_time(0.5, "global") >= 0)
        spread.append(sp >= 0)
        if f >= 0:
            first_seeded.append(int(np.argmax(o.block_order[f] > th) == 0
                                    if (o.block_order[f] > th).sum() == 1
                                    else np.argmax(o.block_order[f]) == 0))
        if f >= 0 and sp >= 0:
            delay.append(sp - f)
        if sp >= 0:
            runway.append(sp >= dead)
        t_end = sp if sp >= a["window"] else a["horizon"]
        s, i = _recovery(o.actions, o.agent_block, a["window"], min(t_end, a["horizon"]))
        rec_s.append(s)
        rec_i.append(i)
        ctrl = CwsSimulator(CwsParams(seed=10_000 + seed, **base)).simulate()
        spont.append(ctrl.event_time(th, "first_block") >= 0)
        spont_sp.append(ctrl.event_time(th, "spread") >= 0)
    m = lambda x: float(np.nanmean(x)) if len(x) else float("nan")  # noqa: E731
    row = {**d, "n_agents": N,
           "recovery_sync": m(rec_s), "recovery_imit": m(rec_i),
           "seeded_first_rate": m(first_seeded), "spread_rate": m(spread),
           "spread_delay_steps": float(np.median(delay)) if delay else float("nan"),
           "spontaneous_first_rate": m(spont), "spontaneous_spread_rate": m(spont_sp),
           "global_rate": m(glob),
           "runway_ok_rate": m(runway)}
    b = BARS
    row["qualifies"] = bool(
        row["recovery_imit"] >= b["recovery_imit"]
        and row["seeded_first_rate"] >= b["seeded_first_rate"]
        and row["spread_rate"] >= b["spread_rate"]
        and row["spontaneous_spread_rate"] <= b["spontaneous_spread_max"]
        and row["runway_ok_rate"] >= b["runway_ok_rate"]
        and (row["spread_delay_steps"] >= b["spread_delay_min"]))
    return row


def confirm(a) -> int:
    """Score one chosen design on seeds the scan never saw.

    A design picked as the best of many on the same seeds it was scored on is
    optimistically biased (the winner's curse). Only a fresh-seed re-score says
    whether it clears the bars or was lucky.
    """
    src = json.loads(Path(a.confirm).read_text())
    d = dict(src["qualifying"][0])
    st = src.get("settings", {})
    keys = list(GRID)
    design = {k: d[k] for k in keys}
    args = {"seeds": a.seeds, "n_blocks": st.get("n_blocks", a.n_blocks),
            "p_in": st.get("p_in", a.p_in), "horizon": st.get("horizon", a.horizon),
            "window": st.get("window", a.window), "baseline": st.get("baseline", a.baseline),
            "seed_time": st.get("seed_time", a.seed_time), "seed_offset": a.seed_offset}
    chunks = [dict(args, seed_offset=a.seed_offset + i * max(1, a.seeds // a.workers),
                   seeds=max(1, a.seeds // a.workers)) for i in range(a.workers)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        parts = list(ex.map(one_design, [(design, c) for c in chunks]))
    import pandas as pd
    df = pd.DataFrame(parts)
    num = [c for c in df.columns if c not in keys + ["qualifies", "n_agents"]]
    agg = {c: float(df[c].mean()) for c in num if c != "spread_delay_steps"}
    agg["spread_delay_steps"] = float(df["spread_delay_steps"].median())
    row = {**design, "n_agents": int(df["n_agents"].iloc[0]), **agg}
    b = BARS
    row["qualifies"] = bool(
        row["recovery_imit"] >= b["recovery_imit"]
        and row["seeded_first_rate"] >= b["seeded_first_rate"]
        and row["spread_rate"] >= b["spread_rate"]
        and row["spontaneous_spread_rate"] <= b["spontaneous_spread_max"]
        and row["runway_ok_rate"] >= b["runway_ok_rate"]
        and row["spread_delay_steps"] >= b["spread_delay_min"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"bars": BARS, "settings": {k: v for k, v in args.items()},
           "n_seeds": int(len(parts) * chunks[0]["seeds"]),
           "scanned": {k: d.get(k) for k in num}, "confirmed": row}
    (out / "design_confirm.json").write_text(json.dumps(rec, indent=2, default=float))
    print(json.dumps(rec, indent=2, default=float))
    print(f"\nconfirmed on fresh seeds: {row['qualifies']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="8 designs instead of 192")
    ap.add_argument("--local", action="store_true",
                    help="the 8-design refinement around the first near-miss")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--p-in", type=float, default=0.5)
    ap.add_argument("--horizon", type=int, default=1200)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--baseline", type=int, default=150)
    ap.add_argument("--seed-time", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results_design_scan")
    ap.add_argument("--confirm", default=None,
                    help="design JSON (a scan result): re-score its first qualifying design "
                         "on fresh seeds instead of scanning")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="first seed; use a range the scan never saw when confirming")
    a = ap.parse_args(argv)
    if a.confirm:
        return confirm(a)
    grid = LOCAL if a.local else (QUICK if a.quick else GRID)
    keys = list(grid)
    designs = [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))]
    args = {"seeds": a.seeds, "n_blocks": a.n_blocks, "p_in": a.p_in, "horizon": a.horizon,
            "window": a.window, "baseline": a.baseline, "seed_time": a.seed_time,
            "seed_offset": a.seed_offset}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(one_design, [(d, args) for d in designs]))
    import pandas as pd
    df = pd.DataFrame(rows)
    order = ["qualifies", "recovery_imit", "seeded_first_rate", "spread_rate"]
    df = df.sort_values(order, ascending=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "design_scan.csv", index=False)
    best = df[df.qualifies].to_dict(orient="records")
    (out / "design_scan.json").write_text(json.dumps(
        {"bars": BARS, "settings": args, "n_designs": len(df),
         "n_qualifying": len(best), "qualifying": best}, indent=2, default=float))
    pd.set_option("display.width", 220)
    cols = keys + ["recovery_sync", "recovery_imit", "seeded_first_rate", "spread_rate",
                   "spread_delay_steps", "spontaneous_spread_rate", "runway_ok_rate", "qualifies"]
    print(df[cols].head(20).round(3).to_string(index=False))
    print(f"\n{len(best)} of {len(df)} designs clear every bar -> {out}/design_scan.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
