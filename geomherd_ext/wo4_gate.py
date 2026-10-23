
"""WO-4 -- the one expensive rebuild, and the gate that reads it.

    python -m geomherd_ext.rebuild_cli --config experiments/E01_lead_time_cws/config.yaml
    python -m geomherd_ext.wo4_gate --cache cache/traces --out results/wo4
    python -m geomherd_ext.wo4_gate --cache cache/traces --old 943b3ec4cfed3bde

Read-only. It writes CSVs and one JSON into `--out` and prints a scoreboard; it
never touches a cache.

Four questions, each answerable only after the rebuild:

    1. dyad guard   was the separation partly a fragmentation artifact (M-7)?
    2. bridge depth does kappa_neg_mean reproduce the contagion claim?
    3. flow         does tau_sing carry anything, or is it censored everywhere?
    4. before/after did the rebuild help, on the SAME (sweep, seed) pairs?

Step 1 carries a falsifier that stops the run rather than reporting around it:
if `dyad_edge_share` is higher on supercritical than on subcritical trajectories
the mask is removing the wrong edges, and every guarded number below it would be
measuring the mistake.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.pipelines.schema import GUARDED_OF

from . import adapter, audit, detect, enhance, frontier, orient, rebuild

FUSION_CANDIDATES = {
    "cohesion only": ["kappa_pos_mean"],
    "cohesion (guarded)": ["kappa_pos_mean_guarded"],
    "cohesion + mass": ["kappa_pos_mean", "kappa_pos_mass"],
    "cohesion + bridge(frac)": ["kappa_pos_mean", "beta_minus"],
    "cohesion + bridge(depth)": ["kappa_pos_mean", "kappa_neg_mean"],
    "bridge only (depth)": ["kappa_neg_mean"],
    "bridge only (mass)": ["kappa_neg_mass"],
    "flow only": ["tau_sing", "neck_margin"],
    "full geometry": ["kappa_pos_mean", "kappa_pos_mass", "beta_minus",
                      "kappa_neg_mean", "kappa_bar"],
    "full geometry (guarded)": ["kappa_pos_mean_guarded", "kappa_pos_mass_guarded",
                                "beta_minus_guarded", "kappa_neg_mean_guarded",
                                "kappa_bar_guarded"],
    "geometry + flow": ["kappa_pos_mean", "kappa_pos_mass", "beta_minus",
                        "kappa_neg_mean", "tau_sing", "neck_margin"],
    "density-controlled": ["kappa_pos_mean_resid", "kappa_pos_mass_resid",
                           "beta_minus_resid"],
    "density (control)": ["density"],
}

RESIDUAL_TARGETS = ("kappa_pos_mean", "kappa_pos_mass", "beta_minus",
                    "kappa_neg_mean", "kappa_pos_mean_guarded")


def _p(title: str) -> None:
    print()
    print("=" * 92)
    print(title)
    print("=" * 92)


def _auroc_row(sl, cfg, name, y, n_boot):
    from geomherd.statistics import auroc_with_bootstrap_ci
    if name not in sl.scores or not np.isfinite(sl.scores[name]).any():
        return None
    peaks = detect.peak_statistic(sl.scores[name], cfg)
    r = auroc_with_bootstrap_ci(peaks, y, n_boot=n_boot)
    return {"signal": name, "auroc": r["auroc"],
            "ci_lo": r["ci"][0], "ci_hi": r["ci"][1]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default=None,
                    help="the REBUILT tranche; default = the one with most signals")
    ap.add_argument("--old", default=None,
                    help="the pre-rebuild tranche for the before/after; "
                         "default = the largest tranche that is not --hash")
    ap.add_argument("--out", default="results/wo4")
    ap.add_argument("--ours", default="kappa_pos_mean")
    ap.add_argument("--baseline-w", type=int, default=35)
    ap.add_argument("--k-sigma", type=float, default=0.5)
    ap.add_argument("--statistic", default="glr", choices=["glr", "cusum"])
    ap.add_argument("--budgets", type=float, nargs="*",
                    default=[0.05, 0.10, 0.20, 0.25])
    ap.add_argument("--paired-budget", type=float, default=0.10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-ragged", action="store_true")
    ap.add_argument("--dyad-materiality", type=float, default=0.01,
                    help="below this dyad edge share the guard is a no-op and the "
                         "falsifier does not apply -- comparing dust is not a test")
    ap.add_argument("--no-stop-on-falsifier", action="store_true",
                    help="report the dyad falsifier instead of exiting on it")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = detect.AlarmConfig(statistic=a.statistic, k_sigma=a.k_sigma,
                             baseline_w=a.baseline_w)
    board: dict = {"config": vars(a)}

    # ------------------------------------------------------------- 1. tranches
    _p("STEP 1  which tranche is the rebuild, and which is the 'before'?")
    counts = adapter.list_hashes(a.cache)
    print(f"tranches on disk: {counts}")
    probes = {}
    for h in counts:
        try:
            probes[h] = adapter.probe(a.cache, h)
        except Exception as exc:  # a half-written tranche must not stop the gate
            print(f"  {h}: unreadable ({type(exc).__name__})")
    if not probes:
        print("no readable tranche. Run the rebuild first.")
        return 2
    new_hash = a.hash or max(probes, key=lambda h: len(probes[h]["signal_keys"]))
    others = [h for h in probes if h != new_hash]
    old_hash = a.old or (max(others, key=lambda h: probes[h]["n_traces"])
                         if others else None)
    for h, pr in probes.items():
        tag = "REBUILT" if h == new_hash else ("BEFORE" if h == old_hash else "")
        print(f"  {h}  {pr['n_traces']:>5} traces  {len(pr['signal_keys']):>3} signals  "
              f"schema={pr.get('signal_schema')}  {tag}")
    p = probes[new_hash]
    print()
    print(adapter.format_probe(p))
    json.dump({"probes": probes, "new_hash": new_hash, "old_hash": old_hash},
              open(out / "probe.json", "w"), indent=2, default=str)

    missing = p["missing_reported"]
    if missing:
        print(f"\n  STILL MISSING after the rebuild: {missing}")
        print("  The rebuild did not land. Check that the config's signal schema "
              "matches geomherd/pipelines/schema.py and that build_cache wrote to "
              "the tranche this gate is reading.")
        return 3
    print("\n  every reported signal is present: the WO-3 blocker is closed.")

    sl = adapter.load_slate(a.cache, new_hash, strict_length=not a.allow_ragged)
    if sl.stride_warning:
        print("WARNING: " + sl.stride_warning)
    la = frontier.label_audit(sl)
    label = "event" if la.attrs["subcritical_event_rate"] > 0.05 else "event"
    y = sl.label(label)
    print(f"slate: n={sl.n}  T={sl.horizon}  stride={sl.snap_stride}  "
          f"signals={len(sl.scores)}  label={label}")

    # ------------------------------------------------------------ 2. dyad guard
    _p("STEP 2  the dyad guard (M-7): was the separation a fragmentation artifact?")
    rows = []
    for nm in ("dyad_edge_share", "dyad_node_share", "n_components",
               "largest_component_frac", "density"):
        if nm not in sl.raw:
            continue
        X = sl.raw[nm]
        rows.append({"signal": nm,
                     "mean_supercritical": float(np.nanmean(X[sl.parameter_label])),
                     "mean_subcritical": float(np.nanmean(X[~sl.parameter_label])),
                     "mean_event": float(np.nanmean(X[y])) if y.any() else np.nan,
                     "mean_no_event": float(np.nanmean(X[~y])) if (~y).any() else np.nan})
    st = pd.DataFrame(rows)
    print(st.to_string(index=False))
    st.to_csv(out / "structure_by_regime.csv", index=False)

    falsified = False
    if "dyad_edge_share" in sl.raw:
        des = st[st["signal"] == "dyad_edge_share"].iloc[0]
        sup, sub = float(des["mean_supercritical"]), float(des["mean_subcritical"])
        print(f"\n  dyad edge share   subcritical {sub:.5f}   supercritical {sup:.5f}"
              f"   (materiality floor {a.dyad_materiality})")
        if max(sup, sub) < a.dyad_materiality:
            print("  => the guard is a NO-OP on this substrate: isolated dyads are "
                  "below the materiality floor on both sides, so M-7 explains "
                  "nothing here and the guarded and unguarded numbers will agree. "
                  "That is a clean negative result and it is worth stating -- the "
                  "artifact is real on fragmented graphs and simply absent on this "
                  "one. Comparing the two sides below the floor is comparing noise, "
                  "so the falsifier does not apply.")
        elif sup > sub:
            falsified = True
            print("  => FALSIFIER: dyads are MORE common on supercritical runs, and "
                  "materially so. The mask is removing the wrong edges. Re-derive it "
                  "before reading any guarded number below -- they would be "
                  "measuring the mistake.")
        else:
            print("  => as predicted: fragmentation sits on the subcritical side, "
                  "so an unguarded kappa+ was being inflated by non-coordinating "
                  "pairs exactly where it should have read calm.")
    board["structure_by_regime"] = rows
    board["dyad_falsifier_tripped"] = bool(falsified)
    board["dyad_materiality"] = float(a.dyad_materiality)
    if falsified and not a.no_stop_on_falsifier:
        json.dump(board, open(out / "scoreboard.json", "w"), indent=2, default=str)
        return 4

    grows = []
    for g, u in sorted(GUARDED_OF.items()):
        ru, rg = (_auroc_row(sl, cfg, u, y, a.n_boot),
                  _auroc_row(sl, cfg, g, y, a.n_boot))
        if ru and rg:
            grows.append({"channel": u, "auroc_unguarded": ru["auroc"],
                          "auroc_guarded": rg["auroc"],
                          "delta": rg["auroc"] - ru["auroc"],
                          "guarded_ci_lo": rg["ci_lo"], "guarded_ci_hi": rg["ci_hi"]})
    gd = pd.DataFrame(grows)
    if len(gd):
        print()
        print(gd.to_string(index=False))
        gd.to_csv(out / "dyad_guard_before_after.csv", index=False)
        board["dyad_guard"] = grows
        worst = gd.loc[gd["delta"].idxmin()]
        best = gd.loc[gd["delta"].idxmax()]
        print(f"\n  guard moves discrimination by {best['delta']:+.3f} at best "
              f"({best['channel']}) and {worst['delta']:+.3f} at worst "
              f"({worst['channel']}).")
        print("  Report this whichever way it moves. A guard that lowers AUROC has "
              "told you the unguarded number was partly an artifact, which is a "
              "finding, not a regression.")

    # ---------------------------------------------------------- 3. bridge depth
    _p("STEP 3  the bridge channel: depth vs fraction")
    brows = [r for r in (_auroc_row(sl, cfg, nm, y, a.n_boot)
                         for nm in ("kappa_neg_mean", "kappa_neg_mass", "beta_minus",
                                    "kappa_neg_mean_guarded", "kappa_pos_mean"))
             if r]
    bd = pd.DataFrame(brows)
    print(bd.to_string(index=False))
    bd.to_csv(out / "bridge_channel.csv", index=False)
    board["bridge_channel"] = brows
    if "kappa_neg_mean" in set(bd["signal"]) and "beta_minus" in set(bd["signal"]):
        dep = float(bd.loc[bd["signal"] == "kappa_neg_mean", "auroc"].iloc[0])
        fra = float(bd.loc[bd["signal"] == "beta_minus", "auroc"].iloc[0])
        print(f"\n  depth {dep:.3f} vs fraction {fra:.3f}. The contagion claim is "
              "scored on the DEPTH, and this is the first cache that can compute it.")
        print("  Note the orientation: the depth is lower-is-alarming, so an upward "
              "CUSUM on it fires on the recovery. That is why it read as useless "
              "before the orientation table existed.")

    # ------------------------------------------------------------------ 4. flow
    _p("STEP 4  discrete Ricci flow: does tau_sing carry anything?")
    frows = []
    for nm in ("tau_sing", "neck_margin", "tau_sing_censored"):
        if nm not in sl.raw:
            continue
        X = sl.raw[nm]
        r = _auroc_row(sl, cfg, nm, y, a.n_boot)
        frows.append({"signal": nm,
                      "auroc": (r or {}).get("auroc", np.nan),
                      "mean": float(np.nanmean(X)),
                      "sd_within_trajectory": float(np.nanmean(np.nanstd(X, axis=1))),
                      "frac_constant_rows": float(np.mean(np.nanstd(X, axis=1) == 0.0)),
                      "frac_nan": float(np.mean(~np.isfinite(X)))})
    fd = pd.DataFrame(frows)
    print(fd.to_string(index=False))
    fd.to_csv(out / "flow_channel.csv", index=False)
    board["flow_channel"] = frows
    if "tau_sing_censored" in sl.raw:
        cens = float(np.nanmean(sl.raw["tau_sing_censored"]))
        print(f"\n  tau_sing censoring rate {cens:.3f}")
        if cens > 0.95:
            print("  => the flow essentially never pinches within max_iter, so "
                  "tau_sing is a constant and cannot detect anything. That is a "
                  "real result about contribution 3: either raise max_iter, or "
                  "read neck_margin, which is uncensored by construction. Do not "
                  "quote tau_sing as a detector on this evidence.")
        elif cens < 0.05:
            print("  => the flow pinches on essentially every snapshot, so tau_sing "
                  "is saturated at the low end. neck_margin is the informative one.")
        else:
            print("  => a usable mix of pinched and censored snapshots; tau_sing is "
                  "a live channel and enters the frontier below.")

    # --------------------------------------------------- 5. metric consistency
    _p("STEP 5  metric consistency (M-6), from the same geometry pass")
    if "frac_direct_is_shortest" in sl.raw:
        X = sl.raw["frac_direct_is_shortest"]
        mrows = [{"pool": "all", "frac_direct_is_shortest": float(np.nanmean(X))},
                 {"pool": "supercritical",
                  "frac_direct_is_shortest": float(np.nanmean(X[sl.parameter_label]))},
                 {"pool": "subcritical",
                  "frac_direct_is_shortest": float(np.nanmean(X[~sl.parameter_label]))}]
        md = pd.DataFrame(mrows)
        print(md.to_string(index=False))
        md.to_csv(out / "metric_consistency.csv", index=False)
        board["metric_consistency"] = mrows
        overall = mrows[0]["frac_direct_is_shortest"]
        print(f"\n  {overall:.3f} of edges have the direct edge AS the geodesic.")
        if overall >= 0.99:
            print("  => the numerator and denominator agree; |kappa| is faithful and "
                  "the effect sizes stand as measured.")
        else:
            print("  => under d = w a strong edge is a LONG edge, so a two-hop detour "
                  "can be cheaper. Where it is, the denominator exceeds the true "
                  "geodesic and |kappa| is INFLATED. Treat the effect sizes as an "
                  "upper bound and report the split by regime, which is the number "
                  "that says whether the defect is concentrated where the signal is "
                  "claimed.")
    else:
        print("  not persisted in this tranche.")

    # --------------------------------------------------- 6. audit and tripwire
    _p("STEP 6  trajectory audit and the reported-n tripwire (A5 / INT-2)")
    ta = audit.trajectory_audit(sl)
    ta.to_csv(out / "trajectory_audit.csv", index=False)
    print(f"  wrote trajectory_audit.csv: {len(ta)} rows, "
          f"{ta.attrs['n_parameter_positive']} parameter-positive, "
          f"{ta.attrs['n_event_positive']} event-positive, "
          f"{ta.attrs['n_disagree']} disagree")
    rep = audit.paired_set_report(sl, label=label)
    print(f"  eligible for pairing (tau* exists): {rep['n_eligible']}")
    print(f"  no paired n can exceed {rep['max_possible_paired_n']} whatever the "
          "recalls; the frontier rows below carry their own tighter ceiling.")
    json.dump(rep, open(out / "paired_set_report.json", "w"), indent=2, default=str)
    board["paired_set"] = rep

    # ------------------------------------------------ 7. density control, fusion
    _p("STEP 7  density control and fusion, with the new channels")
    laws = enhance.add_residuals(sl, signals=RESIDUAL_TARGETS,
                                 baseline_w=a.baseline_w)
    for s_, law in laws.items():
        print(f"  calm law  {s_:<26} = {law.a:+.4f} {law.b:+.4f}*density   "
              f"R2={law.r2:.3f}  (n={law.n_points}, pre-baseline only)")
    dcs = [enhance.delta_auc_over_density(sl, cfg, s_, label=label)
           for s_ in RESIDUAL_TARGETS if s_ in sl.scores]
    dc = pd.DataFrame(dcs)
    if len(dc):
        print()
        print(dc[["signal", "auroc_density_only", "auroc_density_plus_curvature",
                  "delta_auc", "curvature_earns_its_place"]].to_string(index=False))
        dc.to_csv(out / "density_control.csv", index=False)
        board["density_control"] = dcs

    fr = enhance.fusion_report(sl, cfg, FUSION_CANDIDATES, label, a.n_boot)
    print()
    print(fr.to_string(index=False))
    fr.to_csv(out / "fusion.csv", index=False)
    board["fusion"] = fr.to_dict(orient="records")
    solo = fr[fr["combination"] == "cohesion only"]
    if len(fr) and len(solo):
        gain = float(fr.iloc[0]["auroc"]) - float(solo["auroc"].iloc[0])
        print(f"\n  best = {fr.iloc[0]['combination']!r} at {fr.iloc[0]['auroc']:.3f}; "
              f"{gain:+.3f} over the single cohesion channel")
        if gain <= 0.005:
            print("  A fusion that does not beat its best part is a complication, "
                  "not a contribution -- keep the single channel.")

    enhance.add_fused(sl, ["kappa_pos_mean_guarded", "kappa_pos_mass_guarded",
                           "beta_minus_guarded", "kappa_neg_mean_guarded"], cfg,
                      name="geomherd_fused_guarded")

    # ------------------------------------------------------------- 8. frontier
    _p("STEP 8  matched false-alarm frontier, post-rebuild")
    ft = frontier.matched_far_frontier(sl, cfg, tuple(a.budgets), label)
    show = ["signal", "budget", "far_realised", "recall",
            "censored_mean_lead_steps", "conditional_median_lead_steps",
            "km_median_time_to_alarm_snap"]
    with pd.option_context("display.width", 240, "display.max_rows", 400):
        print(ft.sort_values(["budget", "censored_mean_lead_steps"],
                             ascending=[True, False])[show].to_string(index=False))
    ft.to_csv(out / "frontier.csv", index=False)
    price = [s for s in orient.PRICE_GRAPH_SIGNALS if s in sl.scores]
    wanted = price + ["csad_cck", "lsv", "aa_mi", "veff", "density"]
    pa = frontier.paired_at_budget(sl, a.ours, cfg, a.paired_budget,
                                   others=[o for o in wanted if o in sl.scores],
                                   label=label)
    absent = [o for o in wanted if o not in sl.scores]
    if absent:
        print(f"\n  not scored, absent from this tranche: {absent}")
        print("  A comparator missing from the cache has not been beaten; it has "
              "not been run. Rebuild with it enabled before any head-to-head "
              "sentence names it.")
        board["comparators_absent"] = absent
    if len(pa):
        pcols = ["other", "n_paired", "cofire_bound", "n_exceeds_bound",
                 "median_advantage_steps", "p_raw", "p_holm", "p_floor", "reachable"]
        print()
        with pd.option_context("display.width", 240):
            print(pa[[c for c in pcols if c in pa.columns]].to_string(index=False))
        pa.to_csv(out / "paired_at_budget.csv", index=False)
        board["paired"] = pa.to_dict(orient="records")

    # ------------------------------------------------------- 9. before / after
    _p("STEP 9  before / after, on the SAME (sweep, seed) pairs")
    if old_hash is None:
        print("  no prior tranche on disk, so there is nothing to compare against. "
              "This is the expected state on a first build.")
    else:
        old_sl, new_sl, info = rebuild.load_pair(a.cache, old_hash, new_hash)
        print(f"  paired {info['n_paired']} trajectories "
              f"({info['n_only_a']} only in {old_hash}, "
              f"{info['n_only_b']} only in {new_hash}); "
              f"horizon truncated to {info['aligned_T']} snapshots")
        print("  Pairing is by (sweep_value, seed). A positional pairing would look "
              "right and silently compare unrelated runs.")
        if info["n_paired"] == 0:
            print("  no shared trajectories -- the two tranches are different "
                  "configurations, not before and after.")
        else:
            yb = new_sl.label(label).astype(int)
            comp = []
            for nm in sorted(set(old_sl.scores) & set(new_sl.scores)):
                ro_ = _auroc_row(old_sl, cfg, nm, yb, min(a.n_boot, 500))
                rn_ = _auroc_row(new_sl, cfg, nm, yb, min(a.n_boot, 500))
                if ro_ and rn_:
                    comp.append({"signal": nm, "before": ro_["auroc"],
                                 "after": rn_["auroc"],
                                 "delta": rn_["auroc"] - ro_["auroc"]})
            cd = pd.DataFrame(comp).sort_values("delta", ascending=False)
            print()
            print(cd.to_string(index=False))
            cd.to_csv(out / "before_after.csv", index=False)
            board["before_after"] = comp
            moved = cd[cd["delta"].abs() > 1e-9]
            print(f"\n  {len(moved)} of {len(cd)} shared channels moved.")
            print("  A channel that did NOT move is the control: the kernel fix is "
                  "inert on this substrate because the null action never occurs, so "
                  "an unchanged unguarded number is evidence the rebuild changed "
                  "only what it was supposed to change.")

    # ---------------------------------------------------------- 10. scoreboard
    _p("SCOREBOARD  what the rebuild bought")
    print(f"  tranche          : {new_hash}  ({p['n_traces']} traces, "
          f"{len(p['signal_keys'])} signals)")
    print(f"  newly available  : kappa_neg_mean, kappa_neg_mass, tau_sing, "
          "neck_margin, dyad_edge_share, frac_direct_is_shortest, "
          f"{len(GUARDED_OF)} guarded twins")
    if len(bd):
        best_b = bd.iloc[bd["auroc"].astype(float).idxmax()]
        print(f"  best channel     : {best_b['signal']} at AUROC {best_b['auroc']:.3f}")
    if len(fr):
        print(f"  best combination : {fr.iloc[0]['combination']!r} "
              f"{fr.iloc[0]['auroc']:.3f} "
              f"[{fr.iloc[0]['ci_lo']:.3f}, {fr.iloc[0]['ci_hi']:.3f}]")
    json.dump(board, open(out / "scoreboard.json", "w"), indent=2, default=str)
    print(f"\n  wrote {out}/ (probe, structure_by_regime, dyad_guard_before_after, "
          "bridge_channel, flow_channel, metric_consistency, trajectory_audit, "
          "paired_set_report, density_control, fusion, frontier, "
          "paired_at_budget, before_after, scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


