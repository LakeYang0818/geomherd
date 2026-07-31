"""E01/E02: lead time at a stated operating point, with the full metric panel.

Runs both operating points and every signal, so the precision/recall trade-off
is a table rather than an argument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomherd.evaluation import (
    agent_vs_price_lag,
    build_panel,
    lead_summary,
    paired_comparison,
    score_discrimination,
)
from geomherd.experiments.common import (
    ALL_BASELINE_SIGNALS,
    OP_PRECISION,
    OP_RECALL,
    PRICE_GRAPH_SIGNALS,
    default_signals,
    ensure_cache,
    results_dir,
    write_json,
)


def run(cfg, args, op: dict, exp_id: str, method: str = "kappa_bar") -> dict:
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    sigs = default_signals(traces)
    bw = cfg.alarm_rule.cusum.baseline_window
    panel = build_panel(traces, sigs, op["k_sigma"], op["h_sigma"], bw)

    out = results_dir(exp_id, args.results)
    panel.to_csv(out / "per_trajectory.csv", index=False)

    nb = cfg.statistics.n_bootstrap
    summary = [lead_summary(panel, s, n_boot=nb) for s in sigs]
    disc = [score_discrimination(panel, s, n_boot=min(nb, 2000)) for s in sigs]
    per_method = pd.DataFrame([
        {"signal": a["signal"], "median_lead": a["median_lead"],
         "lead_ci_lo": a["lead_ci_lo"], "lead_ci_hi": a["lead_ci_hi"],
         "recall": a["recall"], "far": a["far"], "arl0_snapshots": a["arl0_snapshots"],
         "n_events": a["n_events"], "n_leading_alarms": a["n_leading_alarms"],
         "auroc_score": b["auroc_score"], "auroc_ci_lo": b["auroc_ci"][0],
         "auroc_ci_hi": b["auroc_ci"][1], "auroc_binarised": b["auroc_binarised_alarm"]}
        for a, b in zip(summary, disc)])
    per_method.to_csv(out / "per_method_summary.csv", index=False)

    baselines = [s for s in ALL_BASELINE_SIGNALS if s in sigs]
    paired = paired_comparison(panel, method, baselines, n_boot=nb,
                               co_firing_only=cfg.statistics.co_firing_only,
                               statistic=cfg.statistics.permutation_statistic)
    paired.to_csv(out / "paired_bootstrap.csv", index=False)

    lag = agent_vs_price_lag(panel, method,
                             [s for s in PRICE_GRAPH_SIGNALS if s in sigs], n_boot=nb)

    res = {
        "experiment_id": exp_id, "operating_point": op, "method_signal": method,
        "n_trajectories": len(traces),
        "n_supercritical": int(sum(1 for r in traces if r.supercritical)),
        "n_events": int(sum(1 for r in traces if r.event_t >= 0)),
        "per_method": per_method.to_dict(orient="records"),
        "paired_vs_baselines": paired.to_dict(orient="records"),
        "agent_vs_price_lag": lag,
    }
    write_json(out / "summary.json", res)
    return res


def run_precision(cfg, args, exp_id="E01_lead_time_cws"):
    return run(cfg, args, OP_PRECISION, exp_id)


def run_recall(cfg, args, exp_id="E02_lead_time_cws_recall"):
    return run(cfg, args, OP_RECALL, exp_id)

