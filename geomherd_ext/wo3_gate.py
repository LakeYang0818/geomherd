
"""WO-3 — everything the EXISTING cache can already support. No rebuild.

    python -m geomherd_ext.wo3_gate --cache cache/traces --out results/wo3
    python -m geomherd_ext.wo3_gate --cache cache/traces --hash 943b3ec4cfed3bde
    python -m geomherd_ext.wo3_gate --cache cache/traces --statistic cusum   # legacy detector

Read-only with respect to the repository: nothing under `geomherd/` is touched,
no cache is written, no macro is emitted. It writes CSVs and one JSON into
`--out` and prints a scoreboard.

Every improvement is reported as a **delta against the legacy configuration**
computed on the same trajectories in the same run, because "we got a better
number" is only meaningful next to the number it replaced. The four changes,
each isolated so its contribution is attributable:

    1. orientation   every signal scored in its declared direction, not all "up"
    2. label         scored against the realised event, not the sweep parameter
    3. detector      GLR (shift-size agnostic) instead of a fixed-k CUSUM
    4. signal        density-residualised channels, and rank fusion across them

None of these is a tuning knob. Orientation and label are corrections; GLR
removes a hyperparameter rather than adding one; residualisation is a control
that can only make the number worse if curvature is really just density; and
rank fusion has no fitted parameters at all.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.statistics import auroc_with_bootstrap_ci

from . import adapter, detect, enhance, frontier, orient

FUSION_CANDIDATES = {
    "cohesion only": ["kappa_pos_mean"],
    "cohesion + mass": ["kappa_pos_mean", "kappa_pos_mass"],
    "cohesion + bridge(frac)": ["kappa_pos_mean", "beta_minus"],
    "cohesion + bridge(depth)": ["kappa_pos_mean", "kappa_neg_mean"],
    "full geometry": ["kappa_pos_mean", "kappa_pos_mass", "beta_minus",
                      "kappa_neg_mean", "kappa_bar"],
    "geometry + flow": ["kappa_pos_mean", "kappa_pos_mass", "beta_minus",
                        "kappa_neg_mean", "tau_sing"],
    "density-controlled": ["kappa_pos_mean_resid", "kappa_pos_mass_resid",
                           "beta_minus_resid"],
    "density (control)": ["density"],
}


def _p(title: str) -> None:
    print()
    print("=" * 92)
    print(title)
    print("=" * 92)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default=None,
                    help="content hash; default = the tranche with most traces")
    ap.add_argument("--out", default="results/wo3")
    ap.add_argument("--ours", default="kappa_pos_mean")
    ap.add_argument("--baseline-w", type=int, default=35)
    ap.add_argument("--k-sigma", type=float, default=0.5,
                    help="only used by --statistic cusum")
    ap.add_argument("--statistic", default="glr", choices=["glr", "cusum"])
    ap.add_argument("--budgets", type=float, nargs="*",
                    default=[0.05, 0.10, 0.20, 0.25])
    ap.add_argument("--paired-budget", type=float, default=0.10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-ragged", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_new = detect.AlarmConfig(statistic=a.statistic, k_sigma=a.k_sigma,
                                 baseline_w=a.baseline_w)
    cfg_legacy = detect.AlarmConfig(statistic="cusum", k_sigma=a.k_sigma,
                                    baseline_w=a.baseline_w)
    scoreboard: dict = {"config": vars(a)}

    # ------------------------------------------------------------- 1. probe
    _p("STEP 1  cache probe")
    p = adapter.probe(a.cache, a.hash)
    print(adapter.format_probe(p))
    json.dump(p, open(out / "probe.json", "w"), indent=2, default=str)

    sl = adapter.load_slate(a.cache, a.hash, strict_length=not a.allow_ragged)
    if sl.stride_warning:
        print("WARNING: " + sl.stride_warning)
    print(f"\nslate: n={sl.n}  T={sl.horizon}  stride={sl.snap_stride}  "
          f"signals={len(sl.scores)}")

    # ------------------------------------------------------------- 2. labels
    _p("STEP 2  which label are we scoring against?")
    la = frontier.label_audit(sl)
    print(la.to_string(index=False))
    rate = la.attrs["subcritical_event_rate"]
    print(f"\n  subcritical event rate    {rate:.3f}")
    print(f"  parameter-positive        {la.attrs['n_parameter_positive']}")
    print(f"  event-positive            {la.attrs['n_event_positive']}")
    label = "event"
    if rate > 0.05:
        print("  => subcritical trajectories DO coordinate. An alarm before a "
              "subcritical event is a TRUE positive, so the reported FAR is "
              "inflated by exactly this excess. Scoring against the EVENT label.")
    else:
        print("  => labels agree. Then a paired set larger than the "
              "supercritical count cannot exist -- every reported n must "
              "reproduce or be withdrawn.")
    la.to_csv(out / "label_audit.csv", index=False)
    scoreboard["labels"] = {k: la.attrs[k] for k in la.attrs}

    # -------------------------------------------------------- 3. orientation
    _p("STEP 3  orientation: is any comparator being scored backwards?")
    ori = orient.orientation_audit(
        sl.raw, sl.label(label), lambda X: detect.peak_statistic(X, cfg_new))
    cols = ["signal", "declared_higher_is_alarm", "auroc_as_declared",
            "auroc_under_legacy_all_up", "legacy_penalty", "auroc_flipped", "REVIEW"]
    with pd.option_context("display.width", 200):
        print(ori[cols].to_string(index=False))
    ori.to_csv(out / "orientation_audit.csv", index=False)
    hurt = ori[ori["legacy_penalty"] > 0.02]
    if len(hurt):
        print(f"\n  {len(hurt)} signal(s) were UNDERSTATED by scoring everything "
              f"'up': {list(hurt['signal'])}")
        print("  These are comparators, so the legacy configuration was unfair to "
              "them. Fixing it makes the head-to-head harder and defensible.")
    flagged = list(ori.loc[ori.REVIEW, "signal"])
    if flagged:
        print(f"  REVIEW {flagged}: better with the sign flipped than as declared "
              "-- settle the convention before writing 'we beat this baseline'.")
    scoreboard["orientation"] = ori.to_dict(orient="records")

    # ----------------------------------------------------- 4. density control
    _p("STEP 4  does curvature survive a density control?")
    laws = enhance.add_residuals(sl, baseline_w=a.baseline_w)
    for s, law in laws.items():
        print(f"  calm law  {s:<18} = {law.a:+.4f} {law.b:+.4f}*density   "
              f"R2={law.r2:.3f}  (n={law.n_points}, pre-baseline only)")
    dcs = []
    for s in ("kappa_pos_mean", "kappa_pos_mass", "beta_minus"):
        if s in sl.scores:
            dcs.append(enhance.delta_auc_over_density(sl, cfg_new, s, label=label))
    dc = pd.DataFrame(dcs)
    if len(dc):
        print()
        print(dc[["signal", "auroc_density_only", "auroc_density_plus_curvature",
                  "delta_auc", "curvature_earns_its_place"]].to_string(index=False))
        dc.to_csv(out / "density_control.csv", index=False)
        scoreboard["density_control"] = dcs
    print("\n  Read this as: given density, does curvature add anything? Scored "
          "out-of-fold by seed block, so the increment cannot be fitted.")

    # ------------------------------------------------------- 5. discrimination
    _p("STEP 5  discrimination -- legacy vs improved, same trajectories")
    d_leg = frontier.discrimination_table(sl, cfg_legacy, "parameter", a.n_boot)
    d_new = frontier.discrimination_table(sl, cfg_new, label, a.n_boot)
    comp = (d_leg[["signal", "auroc_parameter"]]
            .merge(d_new[["signal", f"auroc_{label}", "ci_lo", "ci_hi"]], on="signal")
            .rename(columns={"auroc_parameter": "legacy_cusum_param_label",
                             f"auroc_{label}": "improved"}))
    comp["delta"] = comp["improved"] - comp["legacy_cusum_param_label"]
    comp = comp.sort_values("improved", ascending=False)
    with pd.option_context("display.width", 200):
        print(comp.to_string(index=False))
    comp.to_csv(out / "discrimination_before_after.csv", index=False)
    d_new.to_csv(out / "discrimination.csv", index=False)
    scoreboard["discrimination"] = comp.to_dict(orient="records")

    # ------------------------------------------------------------ 6. fusion
    _p("STEP 6  fusion -- does watching several channels beat watching one?")
    fr = enhance.fusion_report(sl, cfg_new, FUSION_CANDIDATES, label, a.n_boot)
    print(fr.to_string(index=False))
    fr.to_csv(out / "fusion.csv", index=False)
    best = fr.iloc[0] if len(fr) else None
    solo = fr[fr["combination"] == "cohesion only"]
    if best is not None and len(solo):
        gain = float(best["auroc"]) - float(solo["auroc"].iloc[0])
        print(f"\n  best = {best['combination']!r} at AUROC {best['auroc']:.3f}; "
              f"{gain:+.3f} over the single cohesion channel")
        if gain <= 0.005:
            print("  A fusion that does not beat its best part is a complication, "
                  "not a contribution -- keep the single channel.")
    scoreboard["fusion"] = fr.to_dict(orient="records")

    fused = enhance.add_fused(
        sl, ["kappa_pos_mean", "kappa_pos_mass", "beta_minus", "kappa_neg_mean"],
        cfg_new)
    if fused:
        print(f"  fused series added from {fused} -> 'geomherd_fused' "
              "(enters the frontier below with a real alarm time)")

    # ---------------------------------------------------------- 7. frontier
    _p("STEP 7  matched false-alarm frontier -- the headline comparison")
    fr_tab = frontier.matched_far_frontier(sl, cfg_new, tuple(a.budgets), label)
    show = ["signal", "budget", "far_realised", "recall",
            "censored_mean_lead_steps", "conditional_median_lead_steps",
            "km_median_time_to_alarm_snap", "far_per_1000_steps"]
    with pd.option_context("display.width", 240, "display.max_rows", 200):
        print(fr_tab.sort_values(["budget", "censored_mean_lead_steps"],
                                 ascending=[True, False])[show].to_string(index=False))
    fr_tab.to_csv(out / "frontier.csv", index=False)

    print("\n  Read the two lead columns together. A large gap between the "
          "conditional median and the censored mean means the detector is rarely "
          "firing and the conditional number was never a performance measure.")

    dom = []
    price = [s for s in orient.PRICE_GRAPH_SIGNALS if s in sl.scores]
    for b in a.budgets:
        row = fr_tab[fr_tab["budget"] == b]
        if row.empty or a.ours not in set(row["signal"]):
            continue
        ours = float(row.loc[row["signal"] == a.ours,
                             "censored_mean_lead_steps"].iloc[0])
        pv = row[row["signal"].isin(price)]["censored_mean_lead_steps"]
        dom.append({"budget": b, "ours": ours,
                    "best_price_graph": float(pv.max()) if len(pv) else np.nan,
                    "dominates": bool(len(pv) and ours > float(pv.max()))})
    ddf = pd.DataFrame(dom)
    if len(ddf):
        print()
        print(ddf.to_string(index=False))
        scoreboard["frontier_dominance"] = dom
        if ddf["dominates"].all():
            print("  => dominates every price-graph comparator at every budget.")
        elif ddf["dominates"].any():
            print("  => dominates at some budgets and not others. The frontiers "
                  "CROSS: the honest claim is regime-specific, stated exactly "
                  "that way, and the frontier figure is published either way.")
        else:
            print("  => does not dominate at any budget. That is a finding. Do "
                  "not re-tune -- report it and re-centre on the within-"
                  "trajectory ordering, which is immune to this comparison.")

    # ------------------------------------------------------------ 8. paired
    _p(f"STEP 8  paired advantage at a matched FAR budget of {a.paired_budget}")
    pa = frontier.paired_at_budget(sl, a.ours, cfg_new, a.paired_budget,
                                   others=price + ["csad_cck", "lsv", "aa_mi",
                                                   "density"],
                                   label=label)
    pcols = ["other", "n_paired", "cofire_bound", "n_exceeds_bound",
             "recall_ours", "recall_other", "median_advantage_steps",
             "p_raw", "p_holm", "p_floor", "reachable"]
    with pd.option_context("display.width", 240):
        print(pa[[c for c in pcols if c in pa.columns]].to_string(index=False))
    pa.to_csv(out / "paired_at_budget.csv", index=False)
    if "n_exceeds_bound" in pa and pa["n_exceeds_bound"].any():
        bad = list(pa.loc[pa["n_exceeds_bound"], "other"])
        print(f"\n  IMPOSSIBLE n against {bad}: n_paired exceeds the maximum the "
              "two recalls permit. Withdraw the row until it prints.")
    if "reachable" in pa and not pa["reachable"].all():
        thin = list(pa.loc[~pa["reachable"], "other"])
        print(f"  UNDERPOWERED against {thin}: the exact sign-flip p-floor times "
              "the family size already exceeds 0.05, so no effect size can reach "
              "significance here. The fix is n -- more seeds, or a budget where "
              "more trajectories co-fire. Never rhetoric.")
    scoreboard["paired"] = pa.to_dict(orient="records")

    # --------------------------------------------------------- 9. scoreboard
    _p("SCOREBOARD  what moved, and why")
    ours_row = comp[comp["signal"] == a.ours]
    if len(ours_row):
        r = ours_row.iloc[0]
        print(f"  {a.ours}: score-AUROC {r['legacy_cusum_param_label']:.3f} "
              f"(legacy: all-up CUSUM, parameter label)  ->  {r['improved']:.3f} "
              f"({a.statistic.upper()}, {label} label)   delta {r['delta']:+.3f}")
    if len(fr):
        print(f"  best channel set: {fr.iloc[0]['combination']!r} "
              f"AUROC {fr.iloc[0]['auroc']:.3f} "
              f"[{fr.iloc[0]['ci_lo']:.3f}, {fr.iloc[0]['ci_hi']:.3f}]")
    for row in dcs:
        print(f"  density control ({row['signal']}): "
              f"{row['auroc_density_only']:.3f} -> "
              f"{row['auroc_density_plus_curvature']:.3f} "
              f"(delta {row['delta_auc']:+.3f}, out-of-fold)")
    if p["missing_reported"]:
        print(f"\n  STILL BLOCKED ON A REBUILD: {p['missing_reported']} are not in "
              "this cache. kappa_neg_mean is the statistic the contagion channel "
              "is scored on and tau_sing is computed nowhere in the pipeline; "
              "both land together in WO-4 so the geometry pass runs once.")
    json.dump(scoreboard, open(out / "scoreboard.json", "w"), indent=2, default=str)
    print(f"\n  wrote {out}/  "
          "(probe, label_audit, orientation_audit, density_control, "
          "discrimination_before_after, fusion, frontier, paired_at_budget, "
          "scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


