#!/usr/bin/env python3
"""Emit every number and table body the camera-ready paper reads.

    python scripts/camera_ready_analyses.py      # frozen panels -> results_camera_ready/
    python scripts/emit_camera_ready.py          # -> paper/auto/*.tex + SOURCES.json
    python scripts/check_macros_fresh.py --auto paper/auto --results .

One file of macros, ``paper/auto/cr_macros.tex``, so the paper cannot mix sources.
Each macro is read from a frozen result file and the file is fingerprinted in
``SOURCES.json``; the freshness check refuses a build if any of them changed.

Sources, in the order the paper uses them
  design + headline   results_rb1/before_after/E02_lead_time_cws_recall
  analyses            results_camera_ready/ (scripts/camera_ready_analyses.py)
  same-event (rebut)  results_submission_2026-07/E12_agent_vs_price_lag
  CSAD sign test      results_submission_2026-07/E07_augmented_cck
  ablation tranche    results_submission_2026-07/E06_ablations
  per-snapshot test   results_rb1/rb1_gate
  local runs          results_camera_ready_runs/{one_minus_w,neg_log_w,chance_adjusted,
                      calibration} and results_camera_ready/frontier_submission_design.csv.
                      Until they exist the corresponding macros print a FIXME
                      (bold in the PDF, a warning in the log).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
BA = "results_rb1/before_after/E02_lead_time_cws_recall"
CR = "results_camera_ready"
RUNS = "results_camera_ready_runs"
SUB = "results_submission_2026-07"

READ: list[str] = []          # every file a macro came from, for SOURCES.json


def rd(rel: str):
    READ.append(rel)
    p = ROOT / rel
    if not p.exists():
        return None
    if p.suffix == ".json":
        return json.loads(p.read_text())
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix in (".yaml", ".yml"):
        return yaml.safe_load(p.read_text())
    return p.read_text()


def f3(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return f"{x:.{d}f}"


def i0(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return str(int(round(float(x))))


def ci(lo, hi, d=3):
    if lo is None or hi is None:
        return None
    f = (lambda v: f"{v:.{d}f}") if d else (lambda v: str(int(round(v))))
    return f"[{f(lo)},\\,{f(hi)}]"


def pexact(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m}\\times10^{{{int(e)}}}"
    return f"{p:.3f}"


def binom_p(k, n):
    from scipy.stats import binomtest
    return float(binomtest(int(k), int(n), 0.5).pvalue)


def build() -> tuple[dict, dict]:
    M: dict[str, str | None] = {}
    T: dict[str, str] = {}

    # ---------------------------------------------------------------- design
    cfg = rd(f"{BA}/config_used.yaml")
    s, ar = cfg["substrate"], cfg["alarm_rule"]
    summ = rd(f"{BA}/summary.json")
    M.update({
        "nAgents": i0(s["n_agents"]), "nAssets": i0(s["n_assets"]),
        "nActions": i0(2 * s["n_assets"]), "horizon": i0(s["horizon"]),
        "kappaGrid": "\\{" + ", ".join(f"{v:g}" for v in s["sweep_values"]) + "\\}",
        "kappaLevels": i0(len(s["sweep_values"])), "seedsCWS": i0(s["n_seeds"]),
        "thetaEvent": f"{s['theta_event']:g}",
        "thresholdW": f"{ar['agent_graph']['threshold']:g}",
        "graphWindow": i0(ar["agent_graph"]["window"]), "snapEvery": i0(ar["snap_every"]),
        "overlapPct": i0(100 * (1 - ar["snap_every"] / ar["agent_graph"]["window"])),
        "baselineW": i0(ar["cusum"]["baseline_window"]),
        "alphaLazy": f"{ar['curvature']['alpha']:g}",
        "kRecall": f"{summ['operating_point']['k_sigma']:g}",
        "hRecall": f"{summ['operating_point']['h_sigma']:g}",
        "kendallWindow": i0(ar["kendall_tau"]["tau_window"]),
        "kendallThresh": f"{ar['kendall_tau']['tau_thresh']:g}",
        "nBoot": i0(cfg["statistics"]["n_bootstrap"]),
        "nTrajectories": i0(summ["n_trajectories"]), "nSupercritical": i0(summ["n_supercritical"]),
        "nSubcritical": i0(summ["n_trajectories"] - summ["n_supercritical"]),
        "nEvents": i0(summ["n_events"]),
    })
    meta = rd(f"{BA}/run_meta.json")
    M["baGit"] = meta["git"][:7]
    M["baGeomHash"] = meta["geometry_hash"]

    # ------------------------------------------------------------- headline
    cr = rd(f"{CR}/summary.json")
    disc = {r["signal"]: r for r in cr["discrimination"]}
    tag = {"kappa_bar": "Kb", "kappa_bar_hop": "Hop", "kappa_pos_mean": "Kpos",
           "kappa_pos_mass": "Kmass", "beta_minus": "Bm", "density": "Dens",
           "order_param": "Oracle", "act_collision": "Coll", "aa_mi": "Aami",
           "sandhu": "Sandhu", "srinivasan": "Srin", "lap_csad": "Lap", "jiang": "Jiang",
           "samal_forman": "Forman", "orc_corr_mean": "OrcMean", "csad_cck": "Csad",
           "lsv": "Lsv", "scheffer": "Scheffer"}
    for sig, t in tag.items():
        r = disc.get(sig)
        if not r:
            continue
        M[f"auc{t}"] = f3(r["auroc_whole_run"])
        M[f"auc{t}CI"] = ci(r["auroc_whole_run_lo"], r["auroc_whole_run_hi"])
        M[f"aucPre{t}"] = f3(r["auroc_pre_event"])
        M[f"aucPre{t}CI"] = ci(r["auroc_pre_event_lo"], r["auroc_pre_event_hi"])
        M[f"recall{t}"] = f3(r["recall"])
        M[f"far{t}"] = f3(r["far"])
        M[f"prec{t}"] = f3(r["precision"])
        M[f"fone{t}"] = f3(r["f1"])
        M[f"bacc{t}"] = f3(r["balanced_accuracy"])
        M[f"lead{t}"] = i0(r["median_lead"])
        M[f"lead{t}CI"] = ci(r["lead_lo"], r["lead_hi"], 0)
        M[f"auprcPre{t}"] = f3(r["auprc_pre_event"])
    price_pre = [disc[k]["auroc_pre_event"] for k in ("sandhu", "srinivasan", "lap_csad") if k in disc]
    M["aucPrePriceMax"] = f3(max(price_pre))
    M["aucPrePriceMin"] = f3(min(price_pre))
    price_whole = [disc[k]["auroc_whole_run"] for k in ("sandhu", "srinivasan", "lap_csad") if k in disc]
    M["aucPriceMin"], M["aucPriceMax"] = f3(min(price_whole)), f3(max(price_whole))

    # matched FAR (recall, held out)
    mf = pd.DataFrame(cr["matched_far"])
    b10 = mf[mf.budget == 0.10].set_index("signal")
    for sig, t in list(tag.items()) + [("density+kappa_bar", "DensKb")]:
        if sig in b10.index:
            r = b10.loc[sig]
            M[f"mfRecall{t}"] = f3(r.recall, 2)
            M[f"mfRecall{t}CI"] = ci(r.recall_lo, r.recall_hi, 2)
            M[f"mfFar{t}"] = f3(r.far_realised, 2)
    pr = b10.loc[[k for k in ("sandhu", "srinivasan", "lap_csad", "jiang") if k in b10.index]]
    M["mfRecallPriceMax"] = f3(pr.recall.max(), 2)
    M["mfFarMin"], M["mfFarMax"] = f3(b10.far_realised.min(), 2), f3(b10.far_realised.max(), 2)
    M["mfNevents"], M["mfNneg"] = i0(b10.n_eval_events.iloc[0]), i0(b10.n_eval_negatives.iloc[0])

    # lead at matched FAR (local run)
    fr = rd(f"{CR}/frontier_submission_design.csv")
    if fr is not None:
        f10 = fr[fr.budget == 0.10].set_index("signal")
        for sig, t in (("kappa_bar", "Kb"), ("density", "Dens"), ("order_param", "Oracle")):
            if sig in f10.index:
                M[f"mfLead{t}"] = i0(f10.loc[sig, "censored_mean_lead_steps"])
        pr = f10.loc[[k for k in ("sandhu", "srinivasan", "lap_csad", "jiang") if k in f10.index]]
        M["mfLeadPriceMax"] = i0(pr.censored_mean_lead_steps.max()) if len(pr) else None
    else:
        for t in ("Kb", "Dens", "Oracle", "PriceMax"):
            M[f"mfLead{t}"] = None

    # density control
    dc = cr["density_control"]["kappa_bar"]
    M["densResidAuc"] = f3(dc["auroc_residual_on_density"])
    M["densIncrement"] = f"{dc['heldout_increment']:+.3f}"
    M["densAucOnly"] = f3(dc["heldout_auroc_density_only"])
    M["densAucPlus"] = f3(dc["heldout_auroc_density_plus_signal"])
    M["densCorr"] = f"{dc['corr_with_density']:.2f}"
    snap = {r["channel"]: r for r in cr["density_control"].get("rb1_per_snapshot", [])}
    if "kappa_bar" in snap:
        r = snap["kappa_bar"]
        M["snapDelta"], M["snapDeltaCI"] = f3(r["delta"]), ci(r["lo"], r["hi"])
        M["snapP"] = f3(r["p_holm"])
    act = {r["channel"]: r for r in cr["density_control"].get("rb1_per_snapshot_action", [])}
    if "kappa_bar" in act:
        r = act["kappa_bar"]
        M["snapActDelta"], M["snapActDeltaCI"] = f3(r["delta"]), ci(r["lo"], r["hi"])
        M["snapActSurvives"] = "yes" if r["survives"] else "no"

    # paired timing
    pt = pd.DataFrame(cr["paired_timing"])
    def pair(src, agent, comp):
        q = pt[(pt.source == src) & (pt.agent == agent) & (pt.comparator == comp)]
        return q.iloc[0] if len(q) else None
    for t, (src, agent, comp) in {
            "Rebut": ("E12 (rebuttal)", "kappa_bar", "earliest price-side alarm"),
            "Rep": ("before_after", "kappa_bar", "earliest price-side alarm"),
            "VsDens": ("before_after", "kappa_bar", "graph density"),
            "VsOracle": ("before_after", "kappa_bar", "order-parameter oracle"),
            "DensPrice": ("before_after", "density", "earliest price-side alarm")}.items():
        r = pair(src, agent, comp)
        if r is None:
            continue
        M[f"pair{t}N"] = i0(r.n_paired)
        M[f"pair{t}Lag"] = i0(r.median_lag)
        M[f"pair{t}CI"] = ci(r.ci_lo, r.ci_hi, 0)
        M[f"pair{t}First"] = i0(100 * r.frac_agent_first)
        M[f"pair{t}P"] = pexact(r.p_value)
        M[f"pair{t}Elig"] = i0(r.audit_n_eligible)
    bc = pd.DataFrame(cr["paired_by_coupling"])
    for src, t in (("E12 (rebuttal)", "Rebut"), ("before_after", "Rep")):
        q = bc[bc.source == src]
        if len(q):
            M[f"pair{t}ByKMin"], M[f"pair{t}ByKMax"] = i0(q.median_lag.min()), i0(q.median_lag.max())
    e12 = rd(f"{SUB}/E12_agent_vs_price_lag/per_trajectory_recall.csv")
    sv = sorted(e12.sweep_value.unique())
    nsnap = int(e12.n_snapshots.iloc[0])
    M["eTwelveGrid"] = "\\{" + ", ".join(f"{v:g}" for v in sv) + "\\}"
    M["eTwelveStride"] = i0((int(e12.horizon.iloc[0]) - ar["agent_graph"]["window"]) / (nsnap - 1))

    # CUSUM vs Shewhart
    sw = {r["detector"]: r for r in cr["shewhart_vs_cusum"]}
    c, z = sw["CUSUM (k=0.5)"], sw["Shewhart z-score"]
    M.update({"swDelayCusum": i0(c["median_delay"]), "swDelayShew": i0(z["median_delay"]),
              "swDetCusum": i0(100 * c["detected_after_cp"]), "swDetShew": i0(100 * z["detected_after_cp"]),
              "swSlope": f"{c['slope_per_step']:g}", "swPaths": i0(c["n_paths"])})

    # ---------------------------------------------------------- CSAD sign test
    e07 = rd(f"{SUB}/E07_augmented_cck/summary.json")
    k = round(e07["frac_negative"] * e07["n_seeds"])
    M.update({"gammaThreeMedian": f"{e07['gamma3_median']:.5f}",
              "gammaThreeFracNeg": f3(e07["frac_negative"]), "gammaThreeN": i0(e07["n_seeds"]),
              "gammaThreeBinomP": pexact(binom_p(k, e07["n_seeds"]))})

    # --------------------------------------------------- beta-minus mechanism
    mech = rd(f"{BA}/mechanism_disclosure.csv").set_index("signal").loc["beta_minus"]
    M["bmSlope"], M["bmRsq"] = f"{mech.calm_slope_vs_density:.2f}", f"{mech.calm_r2:.2f}"

    # ------------------------------------------------------------- ablation
    e06 = pd.DataFrame(rd(f"{SUB}/E06_ablations/summary.json")["rows"])
    e06 = e06[~e06.variant.isin(["A06_cosine_edges", "A10_coactive_kernel"])]
    kb = e06[e06.signal == "kappa_bar"].set_index("variant")
    de = e06[e06.signal == "density"].set_index("variant")
    head = kb.loc["A00_headline", "auroc_score"]
    abl = {"A00_headline": "Head", "A03_threshold_0.15": "WFifteen", "A04_threshold_0.35": "WThirtyFive",
           "A05_threshold_0.50": "WFifty", "A07_knn_sparsify": "Knn", "A01_window_50": "TFifty",
           "A02_window_200": "TTwoHundred", "A09_alpha_0.0": "AlphaZero", "A08_sinkhorn": "Sinkhorn"}
    for v, t in abl.items():
        M[f"abl{t}"] = f3(kb.loc[v, "auroc_score"])
        M[f"abl{t}Delta"] = f"{kb.loc[v, 'auroc_score'] - head:+.3f}"
        M[f"ablDens{t}"] = f3(de.loc[v, "auroc_score"])
    M["seedsAblation"] = "20"   # n_seeds // 4 in the code that produced this tranche (CHANGES F3)
    rows = []
    label = {"A00_headline": "Headline ($w_0{=}0.25$)",
             "A03_threshold_0.15": "Threshold $w_0{=}0.15$", "A04_threshold_0.35": "Threshold $w_0{=}0.35$",
             "A05_threshold_0.50": "Threshold $w_0{=}0.50$", "A07_knn_sparsify": "$k$-NN sparsification",
             "A01_window_50": "Window $T_w{=}50$", "A02_window_200": "Window $T_w{=}200$",
             "A09_alpha_0.0": "Lazy walk $\\alpha{=}0$", "A08_sinkhorn": "Sinkhorn transport"}
    for v, lab in label.items():
        a = kb.loc[v, "auroc_score"]
        d = "" if v == "A00_headline" else f"{a - head:+.3f}"
        rows.append(f"{lab} & {a:.3f} & {d} & {de.loc[v, 'auroc_score']:.3f} \\\\")
        if v == "A00_headline":
            rows.append("\\midrule")
    T["cr_ablation_table"] = "\n".join([
        "\\begin{tabular}{lccc}", "\\toprule",
        "\\textbf{Variant} & \\textbf{AUROC} $\\bar\\kappa$ & $\\Delta$ & \\textbf{AUROC} density \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])

    # ------------------------------------------------------- Vicsek (exploratory)
    e13 = rd(f"{SUB}/E13_vicsek_transfer/summary.json")
    r = next(x for x in e13["rows"] if x["signal"] == "kappa_bar")
    M["vicsekAuc"], M["vicsekAucCI"] = f3(r["auroc_score"], 2), ci(r["auroc_ci_lo"], r["auroc_ci_hi"], 2)

    # ------------------------------------------- supplement tables (analyses)
    T["cr_coupling_table"] = "\n".join(
        ["\\begin{tabular}{llcccc}", "\\toprule",
         "\\textbf{Run} & $\\kappa/\\kappa_c$ & $n$ & \\textbf{Median} & \\textbf{95\\% CI} & "
         "\\textbf{Agent first} \\\\", "\\midrule"]
        + [f"{'rebuttal' if q.source.startswith('E12') else 'headline'} & {q.kappa_over_kc:g} & "
           f"{int(q.n_paired)} & {q.median_lag:.0f} & [{q.ci_lo:.0f}, {q.ci_hi:.0f}] & "
           f"{100 * q.frac_agent_first:.0f}\\% \\\\" for q in bc.itertuples()]
        + ["\\bottomrule", "\\end{tabular}"])
    keep = ["kappa_bar", "kappa_bar_hop", "density", "density+kappa_bar", "act_collision",
            "order_param", "sandhu", "srinivasan", "lap_csad", "jiang", "lsv", "csad_cck"]
    lab = dict(SLATE)
    lab["density+kappa_bar"] = "Density $+\\,\\bar\\kappa$ (logistic)"
    mrows = []
    for sig in keep:
        q = mf[mf.signal == sig].sort_values("budget")
        if not len(q):
            continue
        cells = " & ".join(f"{r.recall:.2f} ({r.far_realised:.2f})" for r in q.itertuples())
        mrows.append(f"{lab.get(sig, sig)} & {cells} \\\\")
    T["cr_matched_far_table"] = "\n".join(
        ["\\begin{tabular}{lccc}", "\\toprule",
         "\\textbf{Detector} & " + " & ".join(f"FAR {b:.2f}" for b in sorted(mf.budget.unique()))
         + " \\\\", "\\midrule", *mrows, "\\bottomrule", "\\end{tabular}"])

    # ------------------------------------------------------ local runs (slots)
    for name, t, sig in (("one_minus_w", "OneMinusW", "kappa_bar_hop"),
                         ("neg_log_w", "NegLogW", "kappa_bar_hop"),
                         ("chance_adjusted", "Chance", "kappa_bar")):
        sm = rd(f"{RUNS}/{name}/E02_lead_time_cws_recall/summary.json")
        r = None
        if sm:
            r = next((x for x in sm["per_method"] if x["signal"] == sig), None)
        M[f"auc{t}"] = f3(r["auroc_score"]) if r else None
        M[f"aucPre{t}"] = f3(r.get("auroc_pre_event")) if r else None
        if name == "chance_adjusted":
            d = next((x for x in sm["per_method"] if x["signal"] == "density"), None) if sm else None
            M["aucPreDensChance"] = f3(d.get("auroc_pre_event")) if d else None

    # ------------------------------------------------------- detector slate
    T["cr_slate_table"] = _slate(disc, b10)
    T["cr_slate_full_table"] = _slate_full(disc)
    T["cr_calibration_table"], M["calibrationSource"] = _calibration()
    return M, T


SLATE = [("kappa_bar", "$\\bar\\kappa$ (ours)"), ("kappa_bar_hop", "$\\bar\\kappa$, hop metric"),
         ("kappa_pos_mean", "$\\bar\\kappa^{+}$ (positive edges)"),
         ("beta_minus", "$\\beta_{-}$ (negative-edge share)$^{\\dagger}$"),
         ("density", "Graph density"), ("act_collision", "Action collision"),
         ("order_param", "Order-param.\\ oracle"),
         ("sandhu", "PG: ORC, corr.\\ dist."), ("srinivasan", "PG: Ricci flow"),
         ("lap_csad", "PG: Lapl.\\ energy"), ("jiang", "Co-exceedance"),
         ("csad_cck", "CSAD (CCK)"), ("lsv", "LSV"), ("scheffer", "Scheffer CSD"),
         ("aa_mi", "AA-MI")]


def _slate(disc, b10) -> str:
    rows = []
    for sig, lab in SLATE:
        r = disc.get(sig)
        if not r:
            continue
        m = b10.loc[sig] if sig in b10.index else None
        rec = f"{m.recall:.2f}" if m is not None else "--"
        rows.append(f"{lab} & {r['auroc_pre_event']:.3f} & {r['auroc_whole_run']:.3f} & {rec} \\\\")
        if sig in ("beta_minus", "order_param"):
            rows.append("\\midrule")
    return "\n".join(["\\begin{tabular}{lccc}", "\\toprule",
                      "\\textbf{Detector} & \\textbf{Pre-event} & \\textbf{Whole run} & "
                      "\\textbf{Rec@FAR}$_{.10}$ \\\\", "\\midrule", *rows,
                      "\\bottomrule", "\\end{tabular}"])


def _slate_full(disc) -> str:
    rows = []
    for sig, lab in SLATE + [("samal_forman", "PG: Forman (submitted ``Sandhu'')"),
                             ("orc_corr_mean", "PG: ORC mean (submitted ``Srinivasan'')")]:
        r = disc.get(sig)
        if not r:
            continue
        lead = f"{r['median_lead']:.0f}" if r["median_lead"] == r["median_lead"] else "--"
        rows.append(f"{lab} & {r['recall']:.2f} & {r['far']:.2f} & {r['precision']:.2f} & "
                    f"{r['f1']:.2f} & {r['auprc_pre_event']:.3f} & {lead} \\\\")
    return "\n".join(["\\begin{tabular}{lcccccc}", "\\toprule",
                      "\\textbf{Detector} & \\textbf{Rec.} & \\textbf{FAR} & \\textbf{Prec.} & "
                      "\\textbf{F1} & \\textbf{AUPRC}$_{\\text{pre}}$ & \\textbf{Lead} \\\\",
                      "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])


def _calibration():
    cal = rd(f"{RUNS}/calibration/E05_calibration_sweep/summary.json")
    src = "the corrected code (local run)"
    if cal is None:
        cal = rd(f"{SUB}/E05_calibration_sweep/summary.json")
        src = "the submitted code version"
    rows = [f"{g['k_sigma']:.2f} & {g['h_sigma']:.1f} & {g['median_lead']:.0f} & {g['recall']:.2f} & "
            f"{g['far']:.2f} & {(g['recall'] + 1 - g['far']) / 2:.2f} \\\\" for g in cal["grid"]]
    return ("\n".join(["\\begin{tabular}{cccccc}", "\\toprule",
                       "$k_\\sigma$ & $h_\\sigma$ & \\textbf{Lead} & \\textbf{Recall} & \\textbf{FAR} & "
                       "\\textbf{Bal.\\ acc.} \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]),
            src)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", default="paper/auto")
    a = ap.parse_args(argv)
    auto = ROOT / a.auto
    auto.mkdir(parents=True, exist_ok=True)
    M, T = build()
    missing = sorted(k for k, v in M.items() if v is None)
    lines = ["% generated by scripts/emit_camera_ready.py -- do not edit by hand",
             "% every value is read from a frozen file fingerprinted in SOURCES.json",
             "\\providecommand{\\FIXME}[1]{\\textbf{[#1]}\\PackageWarning{geomherd}{FIXME: #1}}"]
    for k in sorted(M):
        v = M[k] if M[k] is not None else f"\\FIXME{{{k}}}"
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (auto / "cr_macros.tex").write_text("\n".join(lines) + "\n")
    for name, body in T.items():
        (auto / f"{name}.tex").write_text("% generated by scripts/emit_camera_ready.py\n" + body + "\n")
    files = {}
    for rel in sorted(set(READ)):
        p = ROOT / rel
        files[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    (auto / "SOURCES.json").write_text(json.dumps({"results_root": ".", "files": files}, indent=2))
    print(f"wrote {len(M)} macros and {len(T)} tables to {auto}")
    if missing:
        print(f"{len(missing)} macros await local runs (print as FIXME): {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
