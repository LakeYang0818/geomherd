
#!/usr/bin/env python3
"""Show what event-conditioning does to the paired agent-vs-price set.

Runs agent_vs_price_lag twice on the same panel: once with the filters off (the
previous behaviour, which pivoted the whole panel on alarm_t) and once with them
on (what the paper claims: both alarms fire, on a supercritical trajectory,
before tau*). The audit block reports how many trajectories each filter removes.

    python scripts/verify_paired_set.py --synthetic
    python scripts/verify_paired_set.py --config experiments/E02_lead_time_cws_recall/config.yaml
    python scripts/verify_paired_set.py --config experiments/E02_lead_time_cws_recall/config.yaml --op both

Uses the same --config / --cache / --workers / --smoke / --no-build flags as
every experiment runner, so the defaults match (cache/traces, not cache/).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geomherd.evaluation import agent_vs_price_lag, build_panel  # noqa: E402
from geomherd.experiments.common import (  # noqa: E402
    OP_PRECISION,
    OP_RECALL,
    PRICE_GRAPH_SIGNALS,
    add_common_args,
    default_signals,
    ensure_cache,
    load_config,
    results_dir,
    write_json,
)

AGENT = "kappa_bar"


def synthetic_panel(n_super=240, n_sub=160, far=0.91, recall=0.87,
                    horizon=1200, seed=0) -> pd.DataFrame:
    """A panel with the CWS replay set's shape and the recall point's alarm rates.

    Supercritical trajectories carry an event; subcritical ones do not. Both
    detectors fire often on subcritical paths, which is what the recall-oriented
    operating point actually does (FAR 0.912 in Table 3). Illustration only: the
    numbers it prints are not results, they show which filter removes what.
    """
    rng = np.random.default_rng(seed)
    rows = []
    levels = [(0.5, False), (0.8, False), (1.2, True), (1.8, True), (2.5, True)]
    per_level = {True: n_super // 3, False: n_sub // 2}
    for sweep, supercritical in levels:
        for seed_id in range(per_level[supercritical]):
            event_t = float(rng.integers(600, 900)) if supercritical else -1.0
            for sig in [AGENT] + PRICE_GRAPH_SIGNALS:
                p_fire = (recall if supercritical else far)
                if sig != AGENT:
                    p_fire *= 0.85
                if rng.random() >= p_fire:
                    alarm_t = np.nan
                elif supercritical:
                    centre = event_t - (260 if sig == AGENT else 120)
                    alarm_t = float(np.clip(rng.normal(centre, 160), 0, horizon))
                else:
                    alarm_t = float(rng.integers(100, horizon))
                lead = (event_t - alarm_t) if (event_t >= 0 and np.isfinite(alarm_t)) else np.nan
                rows.append({
                    "signal": sig, "alarm_t": alarm_t, "lead": lead,
                    "lead_positive": lead if (np.isfinite(lead) and lead > 0) else np.nan,
                    "score": float(rng.normal(3 if supercritical else 1, 1)),
                    "fired": bool(np.isfinite(alarm_t)),
                    "sweep_value": sweep, "seed": seed_id,
                    "supercritical": supercritical,
                    "event_t": event_t, "has_event": event_t >= 0,
                    "horizon": horizon, "n_snapshots": horizon // 10,
                })
    return pd.DataFrame(rows)


def check_panel_keys(panel: pd.DataFrame) -> None:
    """agent_vs_price_lag pivots on (sweep_value, seed) with aggfunc='first'.

    Duplicate keys are silently collapsed, which would understate every count
    downstream, so fail loudly here instead.
    """
    n = panel.groupby(["sweep_value", "seed", "signal"]).size()
    if int(n.max()) > 1:
        raise SystemExit(
            f"panel has {int((n > 1).sum())} duplicated (sweep_value, seed, signal) keys; "
            "the pivot in agent_vs_price_lag would silently drop rows")


def report(panel: pd.DataFrame, price: list, n_boot: int) -> dict:
    old = agent_vs_price_lag(panel, AGENT, price, n_boot=n_boot,
                             supercritical_only=False, require_event=False,
                             require_pre_event=False)
    new = agent_vs_price_lag(panel, AGENT, price, n_boot=n_boot)

    a = new["audit"]
    print(f"  price-graph signals used     {new['price_signals_used'] or price}")
    print(f"  trajectories in panel        {a['n_trajectories']}")
    print(f"    supercritical              {a['n_supercritical']}")
    print(f"    with an event (eligible)   {a['n_eligible']}")
    print(f"    both alarms fire at all    {a['n_cofire']}")
    print(f"    dropped: alarm after tau*  {a['n_dropped_post_event']}")
    print(f"    PAIRED (both before tau*)  {a['n_paired']}")
    print()
    print(f"  {'':22s}{'n_paired':>10s}{'median lag':>12s}{'agent first':>13s}{'p':>10s}")
    for label, r in (("unfiltered (previous)", old), ("event-conditioned (fix)", new)):
        print(f"  {label:22s}{r['n_paired']:>10d}{r['median_lag']:>12.1f}"
              f"{r['frac_agent_first']:>13.3f}{r['p_value']:>10.2e}")
    return {"unfiltered": old, "event_conditioned": new}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--synthetic", action="store_true",
                    help="run on a synthetic panel instead of the trace cache")
    ap.add_argument("--op", choices=["recall", "precision", "both"], default="recall")
    args = ap.parse_args()

    if args.synthetic:
        print("synthetic panel shaped like the CWS replay set "
              "(240 supercritical / 160 subcritical, recall-point alarm rates)\n")
        panel = synthetic_panel()
        check_panel_keys(panel)
        report(panel, PRICE_GRAPH_SIGNALS, n_boot=2000)
        return

    cfg = load_config(args)
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    sigs = default_signals(traces)
    price = [s for s in PRICE_GRAPH_SIGNALS if s in sigs]
    bw = cfg.alarm_rule.cusum.baseline_window
    ops = {"recall": OP_RECALL, "precision": OP_PRECISION}
    if args.op != "both":
        ops = {args.op: ops[args.op]}

    print(f"config: {args.config}   cache: {args.cache}   traces: {len(traces)}")
    if AGENT not in sigs:
        raise SystemExit(f"{AGENT!r} not in cached signals: {sigs}")
    if not price:
        raise SystemExit(f"no price-graph signals cached; have {sigs}")

    out = {"config": args.config, "cache": args.cache, "n_traces": len(traces),
           "operating_points": {}}
    for label, op in ops.items():
        panel = build_panel(traces, sigs, op["k_sigma"], op["h_sigma"], bw)
        check_panel_keys(panel)
        print(f"\n{label} point (k={op['k_sigma']}, h={op['h_sigma']}):")
        out["operating_points"][label] = report(panel, price,
                                                n_boot=cfg.statistics.n_bootstrap)

    path = results_dir("E12_agent_vs_price_lag", args.results) / "paired_set_audit.json"
    write_json(path, out)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()



