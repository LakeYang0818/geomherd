
"""WO-5 -- the frontier as the headline, on a detector that is allowed to look.

    python -m geomherd_ext.wo5_gate --cache cache/traces --out results/wo5
    python -m geomherd_ext.wo5_gate --cache cache/traces --apply-mechanism-orientation
    python -m geomherd_ext.wo5_gate --cache cache/traces --baseline-w 35   # legacy

Read-only. Writes CSVs and one JSON into `--out`.

What WO-4 measured, and what this gate does about it:

1. **The baseline window was eating the trajectory.** D2 pinned 35 snapshots at
   snap_every=10 (31 % of a 111-snapshot run). The cache runs snap_every=20, so
   the same 35 is 62 % of a 56-snapshot run and leaves 21 snapshots in which
   anything can be detected. Recall came out 0.01-0.10 with every p_floor at 1.0.
   The window is now resolved in simulator STEPS, which is invariant to cadence,
   and reproduces 35 exactly at the cadence it was pinned under.

2. **Every bridge channel scored below chance.** Direction is re-derived from
   the label-free calm-pool slope, reported beside the declaration, and applied
   only behind a flag.

3. **kappa_pos_mean did not earn its place over density; beta_minus did.** The
   primary channel is contested rather than assumed.

4. **tau_sing scored 0.493.** It is scored here as a candidate like any other
   and is expected to lose; the point is that the demotion is evidenced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import adapter, audit, detect, enhance, frontier, mechanism, orient

CANDIDATE_PRIMARIES = ("beta_minus", "kappa_pos_mean", "kappa_pos_mass",
                       "kappa_pos_frac", "kappa_bar", "kappa_neg_mean",
                       "kappa_neg_mass", "tau_sing", "neck_margin")


def _p(t):
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default=None)
    ap.add_argument("--out", default="results/wo5")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS,
                    help="baseline window in SIMULATOR STEPS (cadence-invariant)")
    ap.add_argument("--baseline-w", type=int, default=None,
                    help="override in snapshots; use only to reproduce an old number")
    ap.add_argument("--baseline-frac", type=float, default=None)
    ap.add_argument("--k-sigma", type=float, default=0.5)
    ap.add_argument("--statistic", default="glr", choices=["glr", "cusum"])
    ap.add_argument("--budgets", type=float, nargs="*",
                    default=[0.05, 0.10, 0.20, 0.25])
    ap.add_argument("--paired-budget", type=float, default=0.25,
                    help="the RECALL-side point: the co-fire set is what limits power")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--apply-mechanism-orientation", action="store_true",
                    help="re-orient the contradicted channels. A DISCLOSED "
                         "methodological change, justified by the calm-pool "
                         "coefficient and never by the AUROC.")
    ap.add_argument("--allow-ragged", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    board: dict = {"config": vars(a)}

    # ------------------------------------------------- 1. tranche + window
    _p("STEP 1  tranche, and a baseline window the detector can see past")
    counts = adapter.list_hashes(a.cache)
    if not probes:
        print("no readable tranche.")
        return 2
    h = a.hash or adapter.select_tranche(a.cache, verbose=True)
    p = probes[h]
    print(f"tranche {h}: {p['n_traces']} traces, {len(p['signal_keys'])} signals, "
          f"schema {p.get('signal_schema')}")
    sl = adapter.load_slate(a.cache, h, strict_length=not a.allow_ragged)

    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps,
                                   a.baseline_w, a.baseline_frac)
    print(f"\nbaseline window   : {bw['baseline_w']} snapshots  "
          f"({bw['fraction_of_trajectory']:.0%} of the trajectory, "
          f"{bw['post_baseline_snapshots']} snapshots left to detect in)")
    print(f"  resolved from   : {bw['source']}")
    legacy = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, baseline_w=35)
    print(f"  legacy 35       : {legacy['fraction_of_trajectory']:.0%} of the "
          f"trajectory, {legacy['post_baseline_snapshots']} left "
          f"-> too_large={legacy['too_large']}")
    if bw["clamped"]:
        print(f"\n  CLAMPED: {bw['requested_baseline_w']} snapshots were asked "
              f"for and only {bw['baseline_w']} fit. The specification does not "
              "match this trajectory length at all -- shorten the window or "
              "lengthen the horizon before reading anything below.")
    if bw["too_large"]:
        print("\n  WARNING: this window still exceeds "
              f"{detect.MAX_BASELINE_FRACTION:.0%} of the run. Every recall, lead "
              "and paired n below is measuring the window rather than the signal. "
              "Fix the cadence or the window; do not read the frontier through it.")
    board["baseline_window"] = bw
    cfg = detect.AlarmConfig(statistic=a.statistic, k_sigma=a.k_sigma,
                             baseline_w=bw["baseline_w"])
    label = "event"
    y = sl.label(label)
    print(f"\nslate: n={sl.n}  T={sl.horizon}  stride={sl.snap_stride}  "
          f"eligible={int((sl.tau_star >= 0).sum())}")
    json.dump({"probe": p, "baseline_window": bw},
              open(out / "probe.json", "w"), indent=2, default=str)

    # ------------------------------------------------- 2. mechanism orientation
    _p("STEP 2  direction from the calm-pool mechanism, not from the AUROC")
    mt = mechanism.mechanism_table(sl, cfg, label)
    cols = ["signal", "declared_higher_is_alarm", "calm_slope_vs_density",
            "calm_r2", "within_trajectory_sign_consistency",
            "mechanism_implies_higher_is_alarm", "verdict",
            "auroc_as_declared", "auroc_flipped"]
    with pd.option_context("display.width", 240, "display.max_rows", 200):
        print(mt[cols].to_string(index=False))
    mt.to_csv(out / "mechanism_orientation.csv", index=False)
    contra = mt.attrs.get("contradicted", [])
    board["mechanism"] = mt.to_dict(orient="records")
    board["contradicted"] = contra
    print(f"\n  CONTRADICTS ({len(contra)}): {contra}")
    print("  The verdict column is a function of the label-free columns only. The "
          "two AUROC columns are printed so the disagreement is visible and are "
          "NOT what decides it -- an AUROC below chance is the same evidence read "
          "twice, never evidence about direction.")
    print(f"  UNDETERMINED: {mt.attrs.get('undetermined', [])} -- the calm "
          f"relationship is too weak (R2 < {mechanism.MIN_R2}) or inconsistent "
          f"within trajectories (< {mechanism.MIN_SIGN_CONSISTENCY:.0%}); the "
          "declaration stands untouched.")
    if a.apply_mechanism_orientation:
        flipped = mechanism.apply_mechanism_orientation(sl, mt)
        print(f"\n  APPLIED: re-oriented {flipped}. This is a disclosed "
              "methodological change. Report it beside the mechanism table that "
              "justified it. `sl.raw` is untouched, so every audit still "
              "recomputes against the series as stored.")
        board["orientation_applied"] = flipped
    else:
        print("\n  NOT APPLIED (default). Re-run with "
              "--apply-mechanism-orientation to adopt it.")
        board["orientation_applied"] = []

    # ------------------------------------------- 3. the primary channel contest
    _p("STEP 3  which channel is primary? Out-of-fold, over density.")
    rows = []
    for nm in CANDIDATE_PRIMARIES:
        if nm not in sl.scores or not np.isfinite(sl.scores[nm]).any():
            continue
        r = enhance.delta_auc_over_density(sl, cfg, nm, label=label)
        from geomherd.statistics import auroc_with_bootstrap_ci
        solo = auroc_with_bootstrap_ci(detect.peak_statistic(sl.scores[nm], cfg),
                                       y.astype(int), n_boot=a.n_boot)
        rows.append({"signal": nm, "auroc_alone": solo["auroc"],
                     "ci_lo": solo["ci"][0], "ci_hi": solo["ci"][1],
                     "auroc_density_only": r["auroc_density_only"],
                     "auroc_density_plus": r["auroc_density_plus_curvature"],
                     "delta_auc_out_of_fold": r["delta_auc"],
                     "earns_its_place": r["curvature_earns_its_place"]})
    pc = pd.DataFrame(rows).sort_values("delta_auc_out_of_fold", ascending=False)
    with pd.option_context("display.width", 240):
        print(pc.to_string(index=False))
    pc.to_csv(out / "primary_channel.csv", index=False)
    board["primary_channel"] = rows
    if len(pc):
        best = pc.iloc[0]
        ours = str(best["signal"])
        print(f"\n  primary by out-of-fold increment over density: {ours!r} "
              f"(delta {best['delta_auc_out_of_fold']:+.4f})")
        losers = pc[~pc["earns_its_place"].astype(bool)]["signal"].tolist()
        if losers:
            print(f"  adds nothing over density: {losers}")
            print("  A channel that does not survive its own control is not the "
                  "channel the paper leads with, however good its solo AUROC "
                  "looks. Density is in every one of these models already.")
    else:
        ours = "kappa_pos_mean"

    # ---------------------------------------------------- 4. frontier headline
    _p("STEP 4  the matched false-alarm frontier -- the headline figure")
    ft = frontier.matched_far_frontier(sl, cfg, tuple(a.budgets), label)
    show = ["signal", "budget", "far_realised", "recall",
            "censored_mean_lead_steps", "conditional_median_lead_steps"]
    top = (ft.sort_values(["budget", "censored_mean_lead_steps"],
                          ascending=[True, False])
             .groupby("budget").head(8))
    with pd.option_context("display.width", 240, "display.max_rows", 200):
        print(top[show].to_string(index=False))
    print("\n  (top 8 per budget shown; frontier.csv holds every row)")
    ft.to_csv(out / "frontier.csv", index=False)

    rec = ft.groupby("budget")["recall"].max()
    print("\n  best recall by budget: "
          + ", ".join(f"{b:.2f}->{v:.3f}" for b, v in rec.items()))
    if float(rec.max()) < 0.2:
        print("  Recall is still low everywhere. That caps every paired n at "
              "recall x n_eligible, so the paired tests below cannot reach "
              "significance whatever the effect size. The fix is seeds and "
              "cadence, never a looser threshold.")

    price = [s for s in orient.PRICE_GRAPH_SIGNALS if s in sl.scores]
    dom = []
    for b in a.budgets:
        row = ft[ft["budget"] == b]
        if row.empty or ours not in set(row["signal"]):
            continue
        mine = float(row.loc[row["signal"] == ours,
                             "censored_mean_lead_steps"].iloc[0])
        pv = row[row["signal"].isin(price)]["censored_mean_lead_steps"]
        dom.append({"budget": b, "ours": mine,
                    "best_price_graph": float(pv.max()) if len(pv) else np.nan,
                    "dominates": bool(len(pv) and mine > float(pv.max()))})
    dd = pd.DataFrame(dom)
    if len(dd):
        print()
        print(dd.to_string(index=False))
        board["frontier_dominance"] = dom
        if dd["dominates"].all():
            print("  => dominates every price-graph comparator at every budget.")
        elif dd["dominates"].any():
            print("  => the frontiers CROSS. The honest claim is regime-specific, "
                  "stated exactly that way, and the figure is published either way.")
        else:
            print("  => does not dominate at any budget. That is a finding. "
                  "Re-centre on the within-trajectory ordering, which is immune "
                  "to this comparison; do not re-tune.")

    # ------------------------------------------------------- 5. paired, powered
    _p(f"STEP 5  paired advantage at the recall-side budget {a.paired_budget}")
    wanted = price + ["csad_cck", "lsv", "aa_mi", "veff", "density"]
    pa = frontier.paired_at_budget(sl, ours, cfg, a.paired_budget,
                                   others=[o for o in wanted if o in sl.scores],
                                   label=label)
    if len(pa):
        pcols = ["other", "n_paired", "cofire_bound", "n_exceeds_bound",
                 "median_advantage_steps", "p_raw", "p_holm", "p_floor", "reachable"]
        with pd.option_context("display.width", 240):
            print(pa[[c for c in pcols if c in pa.columns]].to_string(index=False))
        pa.to_csv(out / "paired_at_budget.csv", index=False)
        board["paired"] = pa.to_dict(orient="records")
        if "reachable" in pa and not pa["reachable"].any():
            n_needed = 8
            print(f"\n  NOTHING IS REACHABLE. The exact sign-flip p-floor is 2^-n, "
                  f"so below n_paired ~ {n_needed} no effect size can reach 0.05 "
                  "after Holm. Every row here is UNDERPOWERED, not null. "
                  "The fix is n: more seeds, and a cadence that leaves room to "
                  "fire. At the measured rebuild cost this is minutes of compute.")

    # -------------------------------------------------------- 6. audit + board
    _p("STEP 6  audit and scoreboard")
    ta = audit.trajectory_audit(sl)
    ta.to_csv(out / "trajectory_audit.csv", index=False)
    rep = audit.paired_set_report(sl, label=label)
    json.dump(rep, open(out / "paired_set_report.json", "w"), indent=2, default=str)
    print(f"  trajectory_audit.csv: {len(ta)} rows, "
          f"{rep['n_eligible']} eligible for pairing")
    print(f"  baseline window     : {bw['baseline_w']} snapshots "
          f"({bw['fraction_of_trajectory']:.0%}), was 35 ({legacy['fraction_of_trajectory']:.0%})")
    print(f"  contradicted        : {contra}")
    print(f"  primary channel     : {ours}")
    json.dump(board, open(out / "scoreboard.json", "w"), indent=2, default=str)
    print(f"\n  wrote {out}/ (probe, mechanism_orientation, primary_channel, "
          "frontier, paired_at_budget, trajectory_audit, paired_set_report, "
          "scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


