
"""E01/E02: lead time at a stated operating point, with the full metric panel.

Runs both operating points and every signal, so the precision/recall trade-off
is a table rather than an argument.

[CHANGED] The experiment now emits `slate.csv`, `runway.json` and
`mechanism_disclosure.csv` alongside the existing artifacts, and carries the
runway block into `summary.json`. Nothing is removed: `per_method_summary.csv`
and the `per_method` records keep their shape so every downstream reader keeps
working. What changes is that a lead now travels with the design fact that
decides whether it means anything, instead of arriving as a bare number that a
later reader has to take on trust.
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
    write_slate,
)
from geomherd.pipelines.trajectory import add_oracle_signals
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
    add_oracle_signals(traces, cfg.alarm_rule.agent_graph.window)
    sigs = default_signals(traces)
    bw = cfg.alarm_rule.cusum.baseline_window
    panel = build_panel(traces, sigs, op["k_sigma"], op["h_sigma"], bw)

    out = results_dir(exp_id, args.results)
    panel.to_csv(out / "per_trajectory.csv", index=False)

    nb = cfg.statistics.n_bootstrap
    summary = [lead_summary(panel, s, n_boot=nb) for s in sigs]
    disc = [score_discrimination(panel, s, n_boot=min(nb, 2000)) for s in sigs]
    # [REBUTTAL FIX] the early-warning AUROC: pre-event snapshots only,
    # realised-event label, time-matched cut on runs that never tip.
    disc_pre = [score_discrimination(panel, s, n_boot=min(nb, 2000),
                                     score_col="score_pre", label_col="has_event")
                for s in sigs]
    per_method = pd.DataFrame([
        {"signal": a["signal"], "median_lead": a["median_lead"],
         "lead_ci_lo": a["lead_ci_lo"], "lead_ci_hi": a["lead_ci_hi"],
         "recall": a["recall"], "far": a["far"], "arl0_snapshots": a["arl0_snapshots"],
         "n_events": a["n_events"], "n_leading_alarms": a["n_leading_alarms"],
         "auroc_score": b["auroc_score"], "auroc_ci_lo": b["auroc_ci"][0],
         "auroc_ci_hi": b["auroc_ci"][1], "auroc_binarised": b["auroc_binarised_alarm"],
         "auroc_pre_event": c["auroc_score"], "auroc_pre_event_ci_lo": c["auroc_ci"][0],
         "auroc_pre_event_ci_hi": c["auroc_ci"][1], "n_pre_event_scorable": c.get("n"),
         # The guards travel with the number they qualify. A downstream reader
         # that wants only the lead can still take it; one that wants to know
         # whether the lead is anticipation or length bias no longer has to
         # open a second file to find out.
         "lead_reportable": a["lead_reportable"],
         "lead_ceiling_ratio": a["lead_ceiling_ratio"],
         "attainable_lead_median_steps": a["attainable_lead_median_steps"],
         "lead_vs_event_corr": a["lead_vs_event_corr"],
         "lead_vs_alarm_corr": a["lead_vs_alarm_corr"],
         "frac_fired_at_earliest_snapshot": a["frac_fired_at_earliest_snapshot"]}
        for a, b, c in zip(summary, disc, disc_pre)])
    per_method.to_csv(out / "per_method_summary.csv", index=False)

    # slate.csv + runway.json + mechanism_disclosure.csv
    runway = write_slate(panel, out, sigs, n_boot_lead=min(nb, 2000),
                         n_boot_auroc=min(nb, 2000))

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
        "runway": runway,
        "per_method": per_method.to_dict(orient="records"),
        "paired_vs_baselines": paired.to_dict(orient="records"),
        "agent_vs_price_lag": lag,
    }
    write_json(out / "summary.json", res)

    if not runway["runway_ok"]:
        print(f"  [runway] {exp_id}: median detection window "
              f"{runway['median_detection_window_snapshots']:.1f} snapshots. "
              f"Lead numbers from this run are not reportable.")
    unreportable = [r["signal"] for r in per_method.to_dict(orient="records")
                    if not r["lead_reportable"]]
    if unreportable:
        print(f"  [guard] lead not reportable for: {', '.join(unreportable)}")
    return res


def run_precision(cfg, args, exp_id="E01_lead_time_cws"):
    return run(cfg, args, OP_PRECISION, exp_id)


def run_recall(cfg, args, exp_id="E02_lead_time_cws_recall"):
    return run(cfg, args, OP_RECALL, exp_id)


