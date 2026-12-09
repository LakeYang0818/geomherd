
"""WO-6 -- the two leaks WO-5 exposed in its own reporting, closed.

    python -m geomherd_ext.wo6_gate --cache cache/traces --out results/wo6
    python -m geomherd_ext.wo6_gate --cache cache/traces --apply-mechanism-orientation

Read-only. Everything here is a re-reading of the WO-4 tranche; no rebuild.

WO-5 produced two headline sentences that do not survive their own output:

**"Dominates every price-graph comparator at every budget."** True, and much
weaker than it sounds. On the same run `dyad_node_share` posted 19.2 steps of
censored lead at FAR 0.05 against 2.7 for the curvature channel, and
`largest_component_frac` 23.8 against 9.1 at 0.10. Those are counts of connected
components on the same agent graph and cost no transport at all. Step 3 here
reports dominance against three families separately, because beating a price
graph and beating the free statistics of the graph you already built are
different claims and only the second is about curvature.

**"Primary by out-of-fold increment: kappa_neg_mean."** The increment was scored
out of fold; the *selection* was not. Nine candidates were ranked on 800
trajectories and the winner was then evaluated on the same 800. Step 2 re-runs
the selection nested inside an outer seed-block loop and reports the optimism.

Step 4 addresses the contradiction WO-5 surfaced and did not explain: our channel
dominated the censored frontier while posting negative median advantage against
three comparators on the co-fire set. Both are correct and they measure
different things.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.geometry import reset_solver_stats, solver_stats

from . import adapter, audit, detect, frontier, mechanism, select

CANDIDATES = ("kappa_neg_mean", "kappa_neg_mass", "beta_minus", "kappa_pos_mean",
              "kappa_pos_mass", "kappa_pos_frac", "kappa_bar", "tau_sing",
              "neck_margin")


def _p(t):
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default=None)
    ap.add_argument("--out", default="results/wo6")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS)
    ap.add_argument("--baseline-w", type=int, default=None)
    ap.add_argument("--k-sigma", type=float, default=0.5)
    ap.add_argument("--statistic", default="glr", choices=["glr", "cusum"])
    ap.add_argument("--budgets", type=float, nargs="*",
                    default=[0.05, 0.10, 0.20, 0.25])
    ap.add_argument("--paired-budget", type=float, default=0.25)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--apply-mechanism-orientation", action="store_true")
    ap.add_argument("--allow-ragged", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reset_solver_stats()
    board: dict = {"config": vars(a)}

    # ------------------------------------------------------------ 1. slate
    _p("STEP 1  tranche, window, and the recall ceiling this configuration allows")
    counts = adapter.list_hashes(a.cache)
    if not probes:
        print("no readable tranche.")
        return 2
    h = a.hash or adapter.select_tranche(a.cache, verbose=True)
    p = probes[h]
    sl = adapter.load_slate(a.cache, h, strict_length=not a.allow_ragged)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps,
                                   a.baseline_w)
    cfg = detect.AlarmConfig(statistic=a.statistic, k_sigma=a.k_sigma,
                             baseline_w=bw["baseline_w"])
    label = "event"
    print(f"tranche {h}: {p['n_traces']} traces, {len(p['signal_keys'])} signals")
    print(f"baseline window: {bw['baseline_w']} snapshots "
          f"({bw['fraction_of_trajectory']:.0%}), too_large={bw['too_large']}")

    # Degenerate comparators, named rather than silently scored as weak.
    dead = []
    for nm, X in sl.raw.items():
        v = X[np.isfinite(X)]
        if v.size == 0 or float(np.nanstd(X)) < 1e-15:
            dead.append(nm)
    if dead:
        print(f"\n  DEGENERATE (constant or all-NaN): {dead}")
        print("  These have not been beaten; they have not been computed. In the "
              "WO-5 run lap_csad had a calm slope of 4e-19 and never co-fired "
              "with anything -- that is a broken comparator being reported as a "
              "weak one, which flatters the head-to-head.")
    board["degenerate_signals"] = dead

    tt = select.tau_star_timing(sl, bw["baseline_w"])
    print(f"\n  tau* timing: median {tt['tau_star_median']:.0f} snapshots, "
          f"min {tt['tau_star_min']:.0f}, {tt['n_before_baseline']} of "
          f"{tt['n_eligible']} events at or before the baseline window")
    print(f"  RECALL CEILING: {tt['reachable_fraction']:.3f}")
    print("  No detector in this configuration can exceed that, because an event "
          "at or before the baseline window cannot be preceded by an alarm. Read "
          "every recall in the frontier against this number, not against 1.0.")
    print(f"  median detection window: "
          f"{tt['median_detection_window_snapshots']:.0f} snapshots")
    board["tau_star_timing"] = tt

    mt = mechanism.mechanism_table(sl, cfg, label)
    mt.to_csv(out / "mechanism_orientation.csv", index=False)
    contra = mt.attrs.get("contradicted", [])
    board["contradicted"] = contra
    if a.apply_mechanism_orientation:
        flipped = mechanism.apply_mechanism_orientation(sl, mt)
        print(f"\n  orientation APPLIED to {flipped} (disclosed change)")
        board["orientation_applied"] = flipped
    else:
        print(f"\n  orientation NOT applied. Contradicted: {contra}")
        board["orientation_applied"] = []

    # -------------------------------------------------- 2. nested selection
    _p("STEP 2  selecting a channel without scoring it on the sample that chose it")
    ns = select.nested_selection(sl, cfg, CANDIDATES, label, a.n_folds)
    if "error" in ns:
        print("  " + ns["error"])
    else:
        print(ns["per_fold"].to_string(index=False))
        print(f"\n  full-sample winner   : {ns['full_sample_winner']} "
              f"at AUROC {ns['full_sample_auroc']:.4f}")
        print(f"  NESTED (held-out)    : {ns['nested_auroc']:.4f}")
        print(f"  optimism of selection: {ns['optimism']:+.4f}")
        print(f"  selection stability  : {ns['selection_stability']:.2f} "
              f"of folds pick the same channel ({ns['n_candidates']} candidates)")
        print(f"  density alone        : {ns['density_auroc']:.4f}")
        print("\n  The nested number is what a reader gets by running the pipeline. "
              "The full-sample number is the maximum of nine candidates and is "
              "biased upward by roughly the spread between them.")
        if np.isfinite(ns["selection_stability"]) and ns["selection_stability"] < 0.8:
            print("  Low stability: the winner is not reproducible across folds. "
                  "Report the FAMILY that wins, not the individual channel.")
        ns["per_fold"].to_csv(out / "nested_selection.csv", index=False)
        board["nested_selection"] = {k: v for k, v in ns.items() if k != "per_fold"}
    ours = ns.get("full_sample_winner", "kappa_pos_mean")

    # ------------------------------------------ 3. dominance, by control family
    _p("STEP 3  dominance against THREE families -- price, structure, flow")
    ft = frontier.matched_far_frontier(sl, cfg, tuple(a.budgets), label)
    ft.to_csv(out / "frontier.csv", index=False)
    dom = select.dominance_by_family(ft, ours)
    cols = ["budget", "ours_value", "best_price", "beats_price",
            "best_struct", "best_struct_signal", "beats_struct",
            "best_flow", "beats_flow"]
    with pd.option_context("display.width", 240):
        print(dom[[c for c in cols if c in dom.columns]].to_string(index=False))
    dom.to_csv(out / "dominance_by_family.csv", index=False)
    board["dominance_by_family"] = dom.to_dict(orient="records")
    if len(dom):
        bp = int(dom["beats_price"].sum())
        bs = int(dom["beats_struct"].sum())
        n = len(dom)
        print(f"\n  beats price-graph comparators at {bp}/{n} budgets")
        print(f"  beats FREE structure statistics at {bs}/{n} budgets")
        if bs < n:
            worst = dom.loc[~dom["beats_struct"]]
            names = sorted(set(worst["best_struct_signal"].dropna()))
            print(f"  Loses to {names} at "
                  f"{list(worst['budget'])}. Those are counts on the same graph "
                  "and cost no optimal transport. Until curvature beats them, the "
                  "contribution demonstrated is the agent graph, not its geometry "
                  "-- and that is the first thing a reviewer will check.")
        else:
            print("  Curvature beats the free statistics of its own graph at every "
                  "budget. That is the version of the claim worth writing.")

    # ---------------------------------------- 4. why the two verdicts disagree
    _p(f"STEP 4  the frontier and the paired test, side by side (budget {a.paired_budget})")
    others = [o for o in (select.PRICE_CONTROLS + select.STRUCTURE_CONTROLS)
              if o in sl.scores and o != ours]
    cd = select.cofire_diagnostics(sl, ours, others, cfg, a.paired_budget, label)
    ccols = ["other", "family", "recall_ours", "recall_other", "n_cofire",
             "n_only_ours", "n_only_other", "median_advantage_steps_on_cofire",
             "frac_we_fire_first", "censored_lead_ours_steps",
             "censored_lead_other_steps", "verdicts_disagree"]
    with pd.option_context("display.width", 250):
        print(cd[[c for c in ccols if c in cd.columns]].to_string(index=False))
    cd.to_csv(out / "cofire_diagnostics.csv", index=False)
    board["cofire"] = cd.to_dict(orient="records")
    if len(cd) and "verdicts_disagree" in cd:
        dis = cd[cd["verdicts_disagree"]]
        print(f"\n  {len(dis)} of {len(cd)} comparators: the two statistics "
              "disagree about who wins.")
        print("  This is not a contradiction to resolve by picking one. The "
              "censored frontier credits the trajectories only WE fire on; the "
              "paired test discards them and asks who was first given that both "
              "fired. A detector with higher recall wins the first and can lose "
              "the second, and the paper has to say which claim it is making.")
        if len(dis):
            print(f"  Disagreeing: {list(dis['other'])}")

    pa = frontier.paired_at_budget(sl, ours, cfg, a.paired_budget,
                                   others=others, label=label)
    if len(pa):
        pa.to_csv(out / "paired_at_budget.csv", index=False)
        neg = pa[pa["median_advantage_steps"] < 0]
        if len(neg):
            print(f"\n  NEGATIVE advantage against {list(neg['other'])}: on the "
                  "co-fire set those detectors fire EARLIER than ours. Report it. "
                  "A same-event lead claim cannot be made against a comparator "
                  "with a negative point estimate, whatever the frontier says.")
        board["paired"] = pa.to_dict(orient="records")

    # ------------------------------------------------------ 5. audit + board
    _p("STEP 5  audit, solver health, scoreboard")
    audit.trajectory_audit(sl).to_csv(out / "trajectory_audit.csv", index=False)
    ss = solver_stats()
    print(f"  transport solves this run: {ss['total_calls']}, "
          f"non-converged {ss['total_nonconverged']} "
          f"({ss['nonconvergence_rate']:.4%})")
    if ss["total_nonconverged"]:
        print("  A non-converged solve returns the best iterate and warns once. "
              "The curvature value is approximate and nothing downstream says so; "
              "this counter is how that becomes reportable.")
    board["solver_stats"] = ss
    print(f"\n  primary (full sample) : {ours}")
    print(f"  nested estimate       : {ns.get('nested_auroc', float('nan')):.4f}")
    print(f"  recall ceiling        : {tt['reachable_fraction']:.3f}")
    json.dump(board, open(out / "scoreboard.json", "w"), indent=2, default=str)
    print(f"\n  wrote {out}/ (mechanism_orientation, nested_selection, frontier, "
          "dominance_by_family, cofire_diagnostics, paired_at_budget, "
          "trajectory_audit, scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


