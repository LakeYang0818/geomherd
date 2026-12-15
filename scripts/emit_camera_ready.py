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
  recomputed series   results_camera_ready/matched_far_lead.csv and metric_variants.csv
                      (scripts/camera_ready_geometry.py, which re-simulates the runs and
                      checks the recomputed scores against the frozen panel).
  The script stops with an error, and writes nothing, if any macro's source is
  missing, so a value can never be left blank in the paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
BA = "results_rb1/before_after/E02_lead_time_cws_recall"
CR = "results_camera_ready"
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
    """A p-value with its relation, for use as $p\\macro$: '=0.005', '=1.7\\times10^{-4}'.

    Permutation p-values at the resolution floor of their resamples (1e-5 here)
    are printed as '<10^{-4}' rather than as a value the test cannot resolve.
    """
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    if p < 1e-4:
        if p < 1e-10:   # exact tests (binomial) resolve far below the permutation floor
            m, e = f"{p:.1e}".split("e")
            return f"={m}\\times10^{{{int(e)}}}"
        return "<10^{-4}"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"={m}\\times10^{{{int(e)}}}"
    return f"={p:.3f}"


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
    pr = b10.loc[[k for k in ("sandhu", "srinivasan", "lap_csad") if k in b10.index]]
    M["mfRecallPriceMax"] = f3(pr.recall.max(), 2)
    bacc = (b10.recall + 1 - b10.far_realised) / 2      # balanced accuracy at the 0.10 budget
    M["mfBaccKb"], M["mfBaccDens"] = f3(bacc["kappa_bar"], 2), f3(bacc["density"], 2)
    M["mfBaccPriceMax"] = f3(bacc[pr.index].max(), 2)

    # second, pre-specified design (rb1: 25-step windows), 4 and 16 assets
    e22 = rd("results_rb1/E22_assets_scaling/assets_scaling.csv")
    e22s = rd("results_rb1/E22_assets_scaling/summary.json")
    if e22 is not None and e22s is not None:
        for na, w in ((4, "Four"), (16, "Sixteen")):     # TeX macro names cannot hold digits
            q = e22[e22.n_assets == na].set_index("signal")
            M[f"rbKbPre{w}"] = f3(q.loc["kappa_bar", "auroc_pre_event"])
            M[f"rbDensPre{w}"] = f3(q.loc["density", "auroc_pre_event"])
            M[f"rbPricePre{w}"] = f3(q.loc[["sandhu", "srinivasan", "lap_csad"], "auroc_pre_event"].max())
            M[f"rbFarKb{w}"] = f3(q.loc["kappa_bar", "far"], 2)
            lag = e22s["agent_vs_price_lag"][str(na)]["kappa_bar"]
            M[f"rbLagN{w}"] = i0(lag["n_paired"])
            M[f"rbLagMed{w}"] = i0(lag["median_lag"])
            M[f"rbLagFirst{w}"] = i0(round(100 * lag["frac_agent_first"]))
        thr = e22s.get("calibration", {}).get("16", {}).get("threshold")
        M["rbThreshSixteen"] = f3(thr)

    # submitted run at the precision-oriented point, for the change log
    e01 = rd(f"{SUB}/E01_lead_time_cws/summary.json")
    if e01 is not None:
        pm = {r["signal"]: r["auroc_score"] for r in e01["per_method"]}
        pg = [pm[k] for k in ("sandhu", "srinivasan") if k in pm]
        M["subPricePrecMin"], M["subPricePrecMax"] = f3(min(pg)), f3(max(pg))
        M["subKbPrec"] = f3(pm["kappa_bar"])
    cl = [disc[k]["auroc_pre_event"] for k in ("csad_cck", "lsv", "scheffer") if k in disc]
    M["aucPreClassicMin"], M["aucPreClassicMax"] = f3(min(cl), 2), f3(max(cl), 2)
    M["nPreScorable"] = i0(next(r for r in summ["per_method"]
                                if r["signal"] == "kappa_bar")["n_pre_event_scorable"])
    M["mfFarMin"], M["mfFarMax"] = f3(b10.far_realised.min(), 2), f3(b10.far_realised.max(), 2)
    M["mfNevents"], M["mfNneg"] = i0(b10.n_eval_events.iloc[0]), i0(b10.n_eval_negatives.iloc[0])

    # lead at matched FAR, from the recomputed series (scripts/camera_ready_geometry.py)
    fr = rd(f"{CR}/matched_far_lead.csv")
    if fr is not None:
        f10 = fr[fr.budget == 0.10].set_index("signal")
        for sig, t in (("kappa_bar", "Kb"), ("density", "Dens"), ("order_param", "Oracle")):
            if sig in f10.index:
                M[f"mfLead{t}"] = i0(f10.loc[sig, "censored_mean_lead_steps"])
                M[f"mfLeadMed{t}"] = i0(f10.loc[sig, "median_lead_detected"])
        pr = f10.loc[[k for k in ("sandhu", "srinivasan", "lap_csad") if k in f10.index]]
        M["mfLeadPriceMax"] = i0(pr.censored_mean_lead_steps.max()) if len(pr) else None
        chk = rd(f"{CR}/geometry/lead_score_pre_check.csv")
        if chk is not None:
            g = chk.groupby("signal").match.agg(["sum", "size"])
            M["leadNruns"] = i0(g.loc["kappa_bar", "size"])
            M["leadReproKb"] = i0(g.loc["kappa_bar", "sum"])
            M["leadReproSrin"] = i0(g.loc["srinivasan", "sum"])
            M["leadReproLsv"] = i0(g.loc["lsv", "sum"]) if "lsv" in g.index else None
            diff = fr[(fr.recall - fr.recall_frozen).abs() > 1e-9]
            for q in diff.itertuples():  # documented in the appendix (Ricci flow at 0.05)
                print(f"note: recomputed recall {q.recall:.3f} vs frozen {q.recall_frozen:.3f} "
                      f"for {q.signal} at budget {q.budget:.2f}")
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
    dk = cr["density_control"]["kappa_pos_mean"]
    M["densResidAucKpos"] = f3(dk["auroc_residual_on_density"])
    M["densIncrementKpos"] = f"{dk['heldout_increment']:+.3f}"
    snap = {r["channel"]: r for r in cr["density_control"].get("rb1_per_snapshot", [])}
    if "kappa_bar" in snap:
        r = snap["kappa_bar"]
        M["snapDelta"], M["snapDeltaCI"] = f3(r["delta"]), ci(r["lo"], r["hi"])
        M["snapP"] = f3(r["p_holm"])
    if "kappa_pos_mean" in snap:
        r = snap["kappa_pos_mean"]
        M["snapKposDelta"], M["snapKposDeltaCI"] = f3(r["delta"]), ci(r["lo"], r["hi"])
    act = {r["channel"]: r for r in cr["density_control"].get("rb1_per_snapshot_action", [])}
    if "kappa_bar" in act:
        r = act["kappa_bar"]
        M["snapActDelta"], M["snapActDeltaCI"] = f3(r["delta"]), ci(r["lo"], r["hi"])
        M["snapActSurvives"] = "yes" if r["survives"] else "no"
        M["snapActP"] = f3(r["p_holm"])
    if "kappa_pos_mean" in act:
        r = act["kappa_pos_mean"]
        M["snapKposActDelta"], M["snapKposActDeltaCI"] = f3(r["delta"]), ci(r["lo"], r["hi"])

    # alignment at a lower order-parameter threshold (scripts/lower_threshold_timing.py)
    lt = rd(f"{CR}/lower_threshold_timing.json")
    for r in (lt or {}).get("rows", []):
        t = ("Kb" if r["signal"] == "kappa_bar" else "Dens") + \
            ("Three" if abs(r["theta_low"] - 0.3) < 1e-9 else "Four")
        M[f"low{t}Lag"], M[f"low{t}First"] = i0(r["median_lead_steps"]), i0(100 * r["frac_first"])
        M[f"low{t}N"], M[f"low{t}P"] = i0(r["n"]), pexact(r["p_signflip"])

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
    # same-event lead over each comparator separately (scripts/paired_by_comparator.py)
    pc = rd(f"{CR}/paired_by_comparator.csv").set_index("comparator")
    tag = {"srinivasan": "Srin", "sandhu": "Sandhu", "lap_csad": "Lap", "jiang": "Jiang",
           "lsv": "Lsv", "csad_cck": "Csad"}
    for sig, t in tag.items():
        r = pc.loc[sig]
        M[f"pc{t}N"], M[f"pc{t}Lag"] = i0(r.n_paired), i0(r.median_lag)
        M[f"pc{t}CI"], M[f"pc{t}First"] = ci(r.ci_lo, r.ci_hi, 0), i0(100 * r.frac_agent_first)
        M[f"pc{t}Holm"] = pexact(r.p_holm)
    pg = pc.loc[["srinivasan", "sandhu", "lap_csad"]]
    M["pcPriceNMin"], M["pcPriceNMax"] = i0(pg.n_paired.min()), i0(pg.n_paired.max())
    M["pcPriceHolmMax"] = pexact(pg.p_holm.max())

    def num(v):
        v = int(round(float(v)))
        return f"${v:+d}$" if v else "0"

    def prow(label, lag, lo, hi, first, n, p):
        cell = "--" if lo is None else f"$[{int(round(lo))}, {int(round(hi))}]$"
        pp = p.lstrip("=") if p.startswith("=") else p
        return f"{label} & {num(lag)} & {cell} & {100 * first:.0f}\\% & {n} & ${pp}$ \\\\"
    rows = []
    for src, lab in (("E12 (rebuttal)", "Price side, stride 20"),
                     ("before_after", "Price side, main")):
        r = pair(src, "kappa_bar", "earliest price-side alarm")
        rows.append(prow(lab, r.median_lag, r.ci_lo, r.ci_hi, r.frac_agent_first, int(r.n_paired),
                         pexact(r.p_value)))
    rows.append("\\midrule")
    for sig, lab in (("srinivasan", "PG: Ricci flow"), ("sandhu", "PG: ORC"),
                     ("lap_csad", "PG: Lapl.\\ energy"), ("jiang", "Co-exceedance"),
                     ("lsv", "LSV"), ("csad_cck", "CSAD (CCK)")):
        r = pc.loc[sig]
        rows.append(prow(lab, r.median_lag, r.ci_lo, r.ci_hi, r.frac_agent_first, int(r.n_paired),
                         pexact(r.p_holm)))
    rows.append("\\midrule")
    for comp, lab in (("graph density", "Graph density"), ("order-parameter oracle", "Order-param.\\ CUSUM")):
        r = pair("before_after", "kappa_bar", comp)
        rows.append(prow(lab, r.median_lag, r.ci_lo, r.ci_hi, r.frac_agent_first, int(r.n_paired),
                         pexact(r.p_value)))
    for r in sorted((lt or {}).get("rows", []), key=lambda r: -r["theta_low"]):
        if r["signal"] == "kappa_bar":
            rows.append(prow(f"$V_a$ crossing {r['theta_low']:.1f}", r["median_lead_steps"], None, None,
                             r["frac_first"], int(r["n"]), pexact(r["p_signflip"])))
    T["cr_paired_table"] = "\n".join(
        ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
         "\\textbf{Comparator} & \\textbf{Lead} & \\textbf{95\\% CI} & \\textbf{First} & $n_{\\text{p}}$ & $p$ \\\\",
         "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])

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

    e20 = rd(f"{SUB}/E20_afr3_vs_orc/summary.json")
    r = next(x for x in e20["rows"] if x["curvature"] == "kappa_bar")
    M["submittedAuc"], M["submittedLead"] = f3(r["auroc_score"]), i0(r["median_lead"])
    M["submittedRecall"], M["submittedFar"] = f3(r["recall"]), f3(r["far"])
    # the submitted run's operating-point sweep holds the same recall-point cell and the
    # precision-oriented point quoted in the main text
    cal = rd(f"{SUB}/E05_calibration_sweep/summary.json")["grid"]
    cell = {(g["k_sigma"], g["h_sigma"]): g for g in cal}
    rc, pc_ = cell[(0.5, 2.0)], cell[(2.0, 4.0)]
    if (round(rc["median_lead"]) != round(r["median_lead"]) or abs(rc["recall"] - r["recall"]) > 1e-9
            or abs(rc["far"] - r["far"]) > 1e-9):
        raise SystemExit("E05 (0.5, 2.0) cell and E20 summary disagree")
    M["submittedPrecLead"] = i0(pc_["median_lead"])
    M["submittedPrecRecall"], M["submittedPrecFar"] = f3(pc_["recall"], 2), f3(pc_["far"], 2)
    M["kendallBaseline"] = i0(ar["kendall_tau"]["baseline_window"])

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
        d = "" if v == "A00_headline" else f"${a - head:+.3f}$"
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

    # ------------------------------------- contagion channel (submitted run, E09)
    e09 = rd(f"{SUB}/E09_beta_minus_contagion/summary.json")
    bs = next(x for x in e09["summaries"] if x["signal"] == "beta_minus")
    bd = next(x for x in e09["discrimination"] if x["signal"] == "beta_minus")
    M["bmChanLead"] = i0(bs["median_lead"])
    M["bmChanRecall"], M["bmChanFar"] = f3(bs["recall"], 2), f3(bs["far"], 2)
    M["bmChanAuc"] = f3(bd["auroc_score"])

    # ----------------- restored Figure 3: V_eff on CWS and the submitted Vicsek protocol
    rs = rd(f"{CR}/restored_summary.json")
    rd(f"{CR}/veff_xcorr.csv")
    vp = rd(f"{CR}/vicsek_protocol.csv")
    xv = rs["veff_xcorr"]
    M["veffN"] = i0(xv["n_runs"])
    for tag, key in (("", "level"), ("Diff", "diff")):
        q = xv[key]
        M[f"veff{tag}Rzero"] = f"{q['r_lag0']:.2f}"
        M[f"veff{tag}RzeroCI"] = ci(*q["r_lag0_ci"], 2)
        M[f"veff{tag}PeakLag"] = i0(q["peak_lag_steps"])
        M[f"veff{tag}PeakR"] = f"{q['peak_r']:.2f}"
        M[f"veff{tag}FracNeg"] = i0(100 * q["frac_runs_negative_lag0"])
    vi = rs["vicsek"]
    names = {0.5: "A", 1.0: "B", 1.6: "C", 2.0: "D", 2.5: "E"}
    for q in vi["per_eta"]:
        t = names[round(q["eta_rad"], 1)]
        M[f"vicMed{t}"] = f"{q['median']:.2f}"
        M[f"vicMed{t}CI"] = ci(*q["ci"], 2)
        M[f"vicEvents{t}"] = i0(q["event_share"] * q["n"])
    M["vicRuns"] = i0(vi["n_runs"])
    M["vicSeeds"] = i0(len(vp[vp.eta_rad == vp.eta_rad.iloc[0]]))
    M["vicRho"] = f"{vi['spearman_rho']:.2f}"
    M["vicRhoP"] = pexact(vi["spearman_perm_p"])
    M["vicEtaC"] = f"{vi['eta_c_code_rad']:.2f}"
    M["vicPseudo"] = i0(vi["pseudo_event_t"])

    # ------------------------------------------- supplement tables (analyses)
    T["cr_coupling_table"] = "\n".join(
        ["\\begin{tabular}{llcccc}", "\\toprule",
         "\\textbf{Run} & $\\kappa/\\kappa_c$ & $n$ & \\textbf{Median} & \\textbf{95\\% CI} & "
         "\\textbf{Agent first} \\\\", "\\midrule"]
        + [f"{'stride-20' if q.source.startswith('E12') else 'headline'} & {q.kappa_over_kc:g} & "
           f"{int(q.n_paired)} & {q.median_lag:.0f} & [{q.ci_lo:.0f}, {q.ci_hi:.0f}] & "
           f"{100 * q.frac_agent_first:.0f}\\% \\\\" for q in bc.itertuples()]
        + ["\\bottomrule", "\\end{tabular}"])
    keep = ["kappa_bar", "kappa_bar_hop", "density", "density+kappa_bar", "act_collision",
            "order_param", "sandhu", "srinivasan", "lap_csad", "jiang", "lsv", "csad_cck",
            "scheffer", "aa_mi"]
    lab = dict(SLATE)
    lab["density+kappa_bar"] = "Density $+\\,\\bar\\kappa_{OR}$ (logistic)$^{\\ast}$"
    ld = rd(f"{CR}/matched_far_lead.csv")
    ld10 = ld[ld.budget == 0.10].set_index("signal") if ld is not None else None
    mrows = []
    for sig in keep:
        q = mf[mf.signal == sig].sort_values("budget")
        if not len(q):
            continue
        cells = " & ".join(f"{r.recall:.2f} ({r.far_realised:.2f})" for r in q.itertuples())
        lead = (f"{ld10.loc[sig, 'censored_mean_lead_steps']:.0f}"
                if ld10 is not None and sig in ld10.index else "n/a")
        mrows.append(f"{lab.get(sig, sig)} & {cells} & {lead} \\\\")
    T["cr_matched_far_table"] = "\n".join(
        ["\\begin{tabular}{lcccc}", "\\toprule",
         "\\textbf{Detector} & " + " & ".join(f"FAR {b:.2f}" for b in sorted(mf.budget.unique()))
         + " & Lead$_{.10}$ \\\\", "\\midrule", *mrows, "\\bottomrule", "\\end{tabular}"])

    # ------------------------------------------- metric and chance variants
    # Pre-event AUROC on all scorable runs, from scripts/camera_ready_geometry.py.
    mv = rd(f"{CR}/metric_variants.csv")
    tags = {"kappa_one_minus_w": "OneMinusW", "kappa_neg_log_w": "NegLogW",
            "kappa_chance": "Chance", "density_chance": "DensChance"}
    for sig, t in tags.items():
        r = mv[mv.signal == sig] if mv is not None else []
        if len(r):
            r = r.iloc[0]
            M[f"aucPre{t}"] = f3(r.auroc_pre_event)
            M[f"aucPre{t}CI"] = ci(r.ci_lo, r.ci_hi)
        else:
            M[f"aucPre{t}"] = M[f"aucPre{t}CI"] = None
    if mv is not None and len(mv):
        M["nVariantRuns"] = i0(mv.n.iloc[0])
        chk = rd(f"{CR}/geometry/variants_meta.json")
        if chk:
            M["variantDensReproduced"] = i0(chk["density_score_pre_reproduced"])
            M["variantFlatBaseline"] = i0(chk.get("flat_baseline_chance", 0))
            M["densChanceMean"] = f"{chk['mean_density_chance_pre_event']:.3f}"
            M["densBinaryMean"] = f"{chk['mean_density_pre_event']:.2f}"
            cc = chk["corr_kbar_frozen"]
            M["corrOneMinusW"] = f"{cc['kappa_one_minus_w']:.2f}"
            M["corrNegLogW"] = f"{cc['kappa_neg_log_w']:.2f}"
            M["corrChance"] = f"{cc['kappa_chance']:.2f}"
    else:
        for k in ("nVariantRuns", "variantDensReproduced", "variantFlatBaseline", "densChanceMean",
                  "densBinaryMean", "corrOneMinusW", "corrNegLogW", "corrChance"):
            M[k] = None

    # ------------------------------------------------------- detector slate
    T["cr_slate_table"] = _slate(disc, b10)
    T["cr_slate_full_table"] = _slate_full(disc)
    T["cr_calibration_table"] = _calibration()
    return M, T


SLATE = [("kappa_bar", "$\\bar\\kappa_{OR}$ (ours)"), ("kappa_bar_hop", "$\\bar\\kappa_{OR}$, hop"),
         ("kappa_pos_mean", "$\\bar\\kappa_{OR}^{+}$"),
         ("density", "Graph density"), ("act_collision", "Action collision"),
         ("order_param", "Order-param.\\ oracle"),
         ("sandhu", "PG: ORC"), ("srinivasan", "PG: Ricci flow"),
         ("lap_csad", "PG: Lapl.\\ energy"), ("jiang", "Co-exceedance"),
         ("csad_cck", "CSAD (CCK)"), ("lsv", "LSV"), ("scheffer", "Scheffer CSD"),
         ("aa_mi", "AA-MI")]


def _slate(disc, b10) -> str:
    """Table 3 (rerun of the main design): AUROC before the event and over the whole run,
    and held-out recall at a false-alarm budget of 0.10."""
    rows = []
    for sig, lab in SLATE:
        r = disc.get(sig)
        if not r:
            continue
        m = b10.loc[sig] if sig in b10.index else None
        rec = f"{m.recall:.2f}" if m is not None else "--"
        rows.append(f"{lab} & {r['auroc_pre_event']:.3f} & {r['auroc_whole_run']:.3f} & {rec} \\\\")
        if sig in ("kappa_pos_mean", "order_param"):
            rows.append("\\midrule")
    return "\n".join(["\\begin{tabular}{@{}lccc@{}}", "\\toprule",
                      "& \\multicolumn{2}{c}{\\textbf{AUROC}} & \\\\", "\\cmidrule(lr){2-3}",
                      "\\textbf{Detector} & \\textbf{Pre-event} & \\textbf{Whole run} & "
                      "\\textbf{Recall}$_{.10}$ \\\\", "\\midrule", *rows,
                      "\\bottomrule", "\\end{tabular}"])


def _slate_full(disc) -> str:
    rows = []
    for sig, lab in SLATE + [("beta_minus", "$\\beta_{-}$ (negative-edge share)$^{\\dagger}$"),
                             ("samal_forman", "PG: Forman (submitted ``Sandhu'')"),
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
    """Operating-point sweep of the submitted code version (E05); see the appendix caption."""
    cal = rd(f"{SUB}/E05_calibration_sweep/summary.json")
    rows = [f"{g['k_sigma']:.2f} & {g['h_sigma']:.1f} & {g['median_lead']:.0f} & {g['recall']:.2f} & "
            f"{g['far']:.2f} & {(g['recall'] + 1 - g['far']) / 2:.2f} \\\\" for g in cal["grid"]]
    return "\n".join(["\\begin{tabular}{cccccc}", "\\toprule",
                      "$k_\\sigma$ & $h_\\sigma$ & \\textbf{Lead} & \\textbf{Recall} & \\textbf{FAR} & "
                      "\\textbf{Bal.\\ acc.} \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", default="paper/auto", help="macros and SOURCES.json")
    ap.add_argument("--tables", default="paper/tables", help="generated tables")
    a = ap.parse_args(argv)
    auto = ROOT / a.auto
    tables = ROOT / a.tables
    auto.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    M, T = build()
    missing = sorted(k for k, v in M.items() if v is None)
    if missing:
        raise SystemExit(f"{len(missing)} macros have no source; nothing written: {', '.join(missing)}")
    lines = ["% generated by scripts/emit_camera_ready.py -- do not edit by hand",
             "% every value is read from a frozen file fingerprinted in SOURCES.json"]
    for k in sorted(M):
        v = M[k]
        if re.match(r"^[+-]\d", v):        # signed numbers need a math minus in running text
            v = f"\\ensuremath{{{v}}}"
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (auto / "cr_macros.tex").write_text("\n".join(lines) + "\n")
    for name, body in T.items():
        (tables / f"{name}.tex").write_text("% generated by scripts/emit_camera_ready.py\n" + body + "\n")
    files = {}
    for rel in sorted(set(READ)):
        p = ROOT / rel
        files[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    (auto / "SOURCES.json").write_text(json.dumps({"results_root": ".", "files": files}, indent=2))
    print(f"wrote {len(M)} macros to {auto} and {len(T)} tables to {tables}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
