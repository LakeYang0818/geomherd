
#!/usr/bin/env python3
"""Emit the manuscript's ``auto/*.tex`` macro files from regenerated results.

This closes the gap the golden source calls F7: the experiment runners write
``results/E*/summary.json`` but nothing turned those into the ``\\input{auto/...}``
macro files the manuscript reads, so a successful run never overrode the stale
``\\providecommand`` fallbacks in ``main_Arxiv.tex``. Running this after the
experiment slate makes prose numbers equal to emitted macros by construction.

Every macro is written through ``geomherd.macros.emit.emit_macros`` so each file
carries its ``.provenance.json`` sidecar; the release check fails on any macro
without one.

Design choices worth stating (the non-obvious *why*):

* The headline operating point for the abstract is the recall-oriented point
  (E02), not the precision point (E01). Both are pre-registered; the abstract
  reports the recall point because that is where the paired comparison is
  adequately powered.
* AUROC is always taken from ``auroc_score`` (the continuous max-CUSUM
  excursion over fitted sigma), never from ``auroc_binarised``. Reporting the
  binarised alarm AUROC at a sparse operating point is exactly the arithmetic
  artefact that produced the discredited 0.48 number.
* Paired p-values are the Holm-adjusted sign-flip permutation p (``p_holm``),
  reported for every baseline including the ones that do not reach 0.05.
"""

from __future__ import annotations

import argparse
import re
import json
import math
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geomherd.macros.emit import emit_macros


def _load(results: Path, exp_dir: str) -> dict | None:
    p = results / exp_dir / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _row(summary: dict, signal: str) -> dict:
    rows = summary.get("per_method") or summary.get("rows") or []
    hit = [r for r in rows if r.get("signal") == signal]
    return hit[0] if hit else {}


def _paired(summary: dict, baseline: str) -> dict:
    for r in summary.get("paired_vs_baselines", []):
        if r.get("baseline") == baseline:
            return r
    return {}


def _ci(lo, hi, digits: int = 0) -> str:
    def f(x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "n/a"
        return str(int(round(x))) if abs(x) >= 100 else f"{x:.{digits}f}"
    return f"[{f(lo)},\\,{f(hi)}]\\xspace"


def _i(x) -> str:
    """Integer-valued macro (counts, whole-step leads) as a bare int string.

    emit_macros.fmt renders 47.0 as '47.000'; counts must read as '47'. Passing
    a str makes fmt return it verbatim.
    """
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return str(int(round(x)))


def _sig(x, digits: int = 5) -> str:
    """Small-magnitude value that fmt would flatten to -0.000 (e.g. gamma3)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def _p_str(p) -> str:
    """Format a p-value the way the tables read: small ones as < 10^-k."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "n/a\\xspace"
    if p < 1e-4:
        return "\\ensuremath{<10^{-4}}\\xspace"
    if p < 1e-3:
        return "\\ensuremath{<10^{-3}}\\xspace"
    return f"{p:.3f}\\xspace"


#: Set by --allow-unreportable. Off by default: a lead the runway guard marks as
#: length bias is not a number the paper may print.
ALLOW_UNREPORTABLE = False


def _config_macros(results: Path) -> dict:
    """Design values read from the run record, never typed into the paper.

    [REBUTTAL FIX] w0, the kappa grid, the seed counts and the CUSUM baseline
    were hand-typed or came from a stale macro and disagreed with the code.
    """
    import yaml
    out = {}
    cu = results / "E02_lead_time_cws_recall" / "config_used.yaml"
    if cu.exists():
        c = yaml.safe_load(cu.read_text()) or {}
        sub = c.get("substrate", {}) or {}
        ar = c.get("alarm_rule", {}) or {}
        ag = ar.get("agent_graph", {}) or {}
        out.update({
            "thresholdW": f"{float(ag.get('threshold', float('nan'))):g}",
            "graphWindow": _i(ag.get("window")),
            "snapEvery": _i(ar.get("snap_every")),
            "baselineW": _i((ar.get("cusum", {}) or {}).get("baseline_window")),
            "seedsCWS": _i(sub.get("n_seeds")),
            "kappaLevels": _i(len(sub.get("sweep_values", []) or [])),
            "kappaGrid": "\\{" + ", ".join(f"{float(v):g}" for v in sub.get("sweep_values", [])) + "\\}",
            "nAgents": _i(sub.get("n_agents")),
            "nAssets": _i(sub.get("n_assets")),
        })
    e02 = _load(results, "E02_lead_time_cws_recall")
    if e02:
        out.update({"nTrajectories": _i(e02.get("n_trajectories")),
                    "nSupercritical": _i(e02.get("n_supercritical")),
                    "nSubcritical": _i((e02.get("n_trajectories") or 0)
                                       - (e02.get("n_supercritical") or 0)),
                    "nEvents": _i(e02.get("n_events"))})
    e06 = _load(results, "E06_ablations")
    if e06 and e06.get("n_seeds_per_level"):
        out["seedsAblation"] = ", ".join(str(v) for v in e06["n_seeds_per_level"])
    return out


def build_macros(results: Path) -> dict[str, dict]:
    """Return {auto_filename_stem: {macro_name: value_or_preformatted_string}}."""
    e01 = _load(results, "E01_lead_time_cws")
    e02 = _load(results, "E02_lead_time_cws_recall")
    e09 = _load(results, "E09_beta_minus_contagion")
    e12 = _load(results, "E12_agent_vs_price_lag")
    e07 = _load(results, "E07_augmented_cck")

    out: dict[str, dict] = {}
    cm = _config_macros(results)
    if cm:
        out["design_macros"] = cm

    # ---- Recall-oriented headline (abstract) : E02, kappa_bar --------------
    if e02:
        kb = _row(e02, "kappa_bar")
        lead_ok = bool(kb.get("lead_reportable", False)) or ALLOW_UNREPORTABLE
        if not lead_ok:
            print("  [guard] E02 kappa_bar lead is not reportable (runway or length "
                  "bias): leadKappaBarLoose emitted as n/a")
        out["headline_recall_macros"] = {
            "leadKappaBarLoose": _i(kb.get("median_lead")) if lead_ok else "n/a",
            "leadKappaBarLooseCI": (_ci(kb.get("lead_ci_lo"), kb.get("lead_ci_hi"))
                                    if lead_ok else "n/a"),
            "aurocKappaBarPreEvent": kb.get("auroc_pre_event"),
            "recallKappaBarLoose": kb.get("recall"),
            "farKappaBarLoose": kb.get("far"),
            "aurocKappaBarLoose": kb.get("auroc_score"),
            "aurocKappaBarLooseCI": _ci(kb.get("auroc_ci_lo"), kb.get("auroc_ci_hi"), 3),
        }
        # ---- Paired comparison at the recall OP : the powered C5 -----------
        pv = {}
        name = {"srinivasan": "Srin", "sandhu": "Sandhu", "lap_csad": "LapCSAD",
                "jiang": "Jiang", "csad_cck": "CSAD", "lsv": "LSV", "scheffer": "Scheffer"}
        for base, tag in name.items():
            r = _paired(e02, base)
            if not r:
                continue
            pv[f"diff{tag}Rc"] = _i(r.get("median_diff"))
            pv[f"diff{tag}RcCI"] = _ci(r.get("ci_lo"), r.get("ci_hi"))
            pv[f"diff{tag}RcNPairs"] = _i(r.get("n_paired"))
            pv[f"p{tag}Rc"] = _p_str(r.get("p_holm"))
            pv[f"p{tag}RcRaw"] = _p_str(r.get("p_value"))
            pv[f"sig{tag}Rc"] = "yes" if r.get("significant_holm") else "no"
        out["paired_recall_macros"] = pv

    # ---- Precision-oriented point (kept for the appendix) : E01 -----------
    if e01:
        kb = _row(e01, "kappa_bar")
        out["headline_precision_macros"] = {
            "leadKappaBarVd": _i(kb.get("median_lead")),
            "leadKappaBarVdCI": _ci(kb.get("lead_ci_lo"), kb.get("lead_ci_hi")),
            "recallKappaBarVd": kb.get("recall"),
            "farKappaBarVd": kb.get("far"),
            "aurocKappaBarVd": kb.get("auroc_score"),
            "aurocKappaBarVdCI": _ci(kb.get("auroc_ci_lo"), kb.get("auroc_ci_hi"), 3),
        }

    # ---- Same-event agent-vs-price lead : C4 (recall OP) : E12 ------------
    e12src = e12 or {}
    ops = e12src.get("operating_points", {})
    lag = (ops.get("recall", {}) or {}).get("kappa_bar", {})
    if not lag and e02:
        lag = e02.get("agent_vs_price_lag", {})
    if lag:
        out["agent_vs_price_lag_macros"] = {
            "agentLeadPriceSteps": _i(lag.get("median_lag")),
            "agentLeadPriceCI": _ci(lag.get("ci_lo"), lag.get("ci_hi")),
            "agentLeadPriceNPairs": _i(lag.get("n_paired")),
            "agentLeadPriceFracFirst": lag.get("frac_agent_first"),
            "agentLeadPriceP": _p_str(lag.get("p_value")),
        }

    # ---- beta-minus contagion : C3 : E09 ---------------------------------
    if e09:
        bm = _row(e09, "beta_minus")
        # recall/far can also live in the summaries list
        for s in e09.get("summaries", []):
            if s.get("signal") == "beta_minus":
                bm = s
                break
        out["beta_minus_macros"] = {
            "betaMinusRecall": bm.get("recall"),
            "betaMinusLead": _i(bm.get("median_lead")),
            "betaMinusLeadCI": _ci(bm.get("lead_ci_lo"), bm.get("lead_ci_hi")),
            "betaMinusFAR": bm.get("far"),
            "betaMinusNSub": _i(bm.get("n_subcritical")),
            "betaMinusNSuper": _i(bm.get("n_events")),
            "betaMinusTauNeg": "-0.1",
        }
        # [REBUTTAL FIX] No sign flips. The submitted emitter reported
        # max(a, 1 - a) here, which turned the below-chance FRACTION AUROC into
        # 0.898 and the paper then labelled it "bridge depth". The AUROC is now
        # emitted exactly as scored, in the direction the orientation table
        # declares, and the direction itself is emitted so the prose can say it.
        from geomherd.evaluation.orientation import direction_for
        for dsc in e09.get("discrimination", []):
            if dsc.get("signal") == "beta_minus" and dsc.get("auroc_score") is not None:
                a = dsc["auroc_score"]
                ci = dsc.get("auroc_ci") or [None, None]
                out["beta_minus_macros"]["betaMinusAUROC"] = f"{a:.3f}"
                out["beta_minus_macros"]["betaMinusDirection"] = (
                    "lower" if direction_for("beta_minus") == "down" else "higher")
                if all(x is not None for x in ci):
                    out["beta_minus_macros"]["betaMinusAUROCCI"] = _ci(ci[0], ci[1], 3)
                break

    # ---- augmented CCK sign consistency : C7 : E07 ------------------------
    if e07:
        out["cck_augmented_macros"] = {
            "gammaThreeMedian": _sig(e07.get("gamma3_median")),
            "gammaThreeFracNeg": e07.get("frac_negative"),
            "gammaThreeNSeeds": _i(e07.get("n_seeds")),
            "gammaThreeNSuper": _i(e07.get("n_supercritical")),
            "gammaThreeNSub": _i(e07.get("n_subcritical")),
            "betaTwoAugMedian": e07.get("beta2_median"),
        }

    return out


def _fnum(x, d=0, dash="\\textemdash"):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return dash
    if isinstance(x, (int, float)) and abs(x) >= 1e12:
        return "$\\infty$"
    return str(int(round(x))) if abs(x) >= 100 or d == 0 else f"{x:.{d}f}"


def write_tables(results: Path, auto: Path) -> list[str]:
    """Emit the three bare-\\input table bodies the manuscript expects.

    These are ``\\input`` without an ``\\IfFileExists`` guard, so the build
    breaks if they are absent. Generating them here from the regenerated
    summaries keeps the tables in lock-step with the macros and lets the paper
    compile straight after the experiment slate.
    """
    written = []

    # ---- Table: multi-axis detection profile (E01 per_method) ------------
    e01 = _load(results, "E01_lead_time_cws")
    if e01:
        order = [
            ("kappa_bar", "$\\bar\\kappa_{OR}^{+}$ (ours)"),
            ("kappa_pos_mass", "$\\bar\\kappa_{OR}^{+}$ mass (ours)"),
            ("beta_minus", "$\\beta_{-}$ contagion (ours)"),
            ("density", "Graph density"),
            ("aa_mi", "AA-MI (Tessera)"),
            ("srinivasan", "Srinivasan 2026"),
            ("sandhu", "Sandhu 2016"),
            ("lap_csad", "Lap-CSAD"),
            ("jiang", "Jiang 2023"),
            ("csad_cck", "CSAD (CCK)"),
            ("lsv", "LSV 1992"),
            ("scheffer", "Scheffer CSD"),
        ]
        by = {r.get("signal"): r for r in e01.get("per_method", [])}
        lines = [
            "% generated by scripts/emit_paper_macros.py::write_tables (E01)",
            "\\begin{tabular}{lccccc}", "\\toprule",
            "\\textbf{Detector} & \\textbf{Lead} & \\textbf{Recall} & "
            "\\textbf{FAR}$_{\\text{sub}}$ & \\textbf{ARL}$_0$ & \\textbf{AUROC} \\\\",
            "\\midrule",
        ]
        for sig, label in order:
            r = by.get(sig)
            if not r:
                continue
            lines.append(
                f"{label} & {_fnum(r.get('median_lead'))} & "
                f"{_fnum(r.get('recall'),2)} & {_fnum(r.get('far'),2)} & "
                f"{_fnum(r.get('arl0_snapshots'))} & "
                f"{_fnum(r.get('auroc_score'),3)} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        p = auto / "precision_recall_lead_table.tex"
        p.write_text("\n".join(lines) + "\n")
        _provenance(p, "E01_lead_time_cws")
        written.append("precision_recall_lead_table")

    # ---- Table: decomposed ablation (E06) --------------------------------
    # Focused form: one row per variant on the HEADLINE signal (kappa_bar),
    # annotated with what each row tests and its AUROC delta vs the headline.
    # The full 4-signal grid is deferred to the appendix. This is what makes
    # the design-validation logic legible at a glance instead of a 44-row dump.
    e06 = _load(results, "E06_ablations")
    if e06:
        # human-readable label + whether the row is a design *control* (expected
        # to degrade, proving the choice matters) or a *robustness* check
        # (expected to hold). Order tells the story: headline, then the two
        # consequential choices, then robustness, then the compute check.
        SPEC = [
            ("A00_headline",        "Headline (binary edges, threshold, exact-LP)", "ref"),
            ("A06_cosine_edges",    "Edge weight: cosine (vs binary)",              "control"),
            ("A05_threshold_0.50",  "Sparsify threshold $w_0{=}0.50$ (vs 0.25)",    "control"),
            ("A07_knn_sparsify",    "Sparsify: $k$-NN (vs threshold)",              "control"),
            ("A03_threshold_0.15",  "Sparsify threshold $w_0{=}0.15$",              "robust"),
            ("A04_threshold_0.35",  "Sparsify threshold $w_0{=}0.35$",              "robust"),
            ("A01_window_50",       "Window $T_w{=}50$ (vs 100)",                   "robust"),
            ("A02_window_200",      "Window $T_w{=}200$ (vs 100)",                  "robust"),
            ("A09_alpha_0.0",       "Lazy-walk $\\alpha{=}0$ (vs 0.5)",             "robust"),
            ("A08_sinkhorn",        "Transport: Sinkhorn (vs exact-LP)",            "robust"),
        ]
        by = {}
        for r in e06.get("rows", []):
            if r.get("signal") == "kappa_bar" and not r.get("error"):
                by[r.get("variant")] = r
        head = by.get("A00_headline", {})
        href = head.get("auroc_score")
        lines = [
            "% generated by scripts/emit_paper_macros.py::write_tables (E06)",
            "% headline signal (kappa_bar); full 4-signal grid in the appendix",
            "\\begin{tabular}{llcccc}", "\\toprule",
            "\\textbf{Ablated choice} & \\textbf{Role} & \\textbf{Lead} & "
            "\\textbf{Recall} & \\textbf{AUROC} & $\\Delta$\\textbf{AUROC} \\\\",
            "\\midrule",
        ]
        role_str = {"ref": "---", "control": "design", "robust": "robustness"}
        for var, label, role in SPEC:
            r = by.get(var)
            if not r:
                continue
            au = r.get("auroc_score")
            d = "" if (au is None or href is None or var == "A00_headline") \
                else f"{au - href:+.3f}"
            lines.append(
                f"{label} & {role_str[role]} & {_fnum(r.get('median_lead'))} & "
                f"{_fnum(r.get('recall'),2)} & {_fnum(au,3)} & {d} \\\\")
            if var == "A00_headline":
                lines.append("\\midrule")
        lines += ["\\bottomrule", "\\end{tabular}"]
        p = auto / "ablation_table.tex"
        p.write_text("\n".join(lines) + "\n")
        _provenance(p, "E06_ablations")
        written.append("ablation_table")

        # Full 4-signal grid for the appendix (all variants, all signals).
        glines = [
            "% generated by scripts/emit_paper_macros.py::write_tables (E06, full grid)",
            "\\begin{tabular}{llcccc}", "\\toprule",
            "\\textbf{Variant} & \\textbf{Signal} & \\textbf{Lead} & "
            "\\textbf{Recall} & \\textbf{FAR} & \\textbf{AUROC} \\\\", "\\midrule",
        ]
        for r in e06.get("rows", []):
            if r.get("error") or not r.get("signal"):
                continue
            var = str(r.get("variant", "")).replace("_", "\\_")
            sig = str(r.get("signal", "")).replace("_", "\\_")
            glines.append(
                f"{var} & {sig} & {_fnum(r.get('median_lead'))} & "
                f"{_fnum(r.get('recall'),2)} & {_fnum(r.get('far'),2)} & "
                f"{_fnum(r.get('auroc_score'),3)} \\\\")
        glines += ["\\bottomrule", "\\end{tabular}"]
        gp = auto / "ablation_table_full.tex"
        gp.write_text("\n".join(glines) + "\n")
        _provenance(gp, "E06_ablations")
        written.append("ablation_table_full")

    # ---- Table: calibration sweep (E05 grid) ----------------------------
    e05 = _load(results, "E05_calibration_sweep")
    if e05 and e05.get("grid"):
        lines = [
            "% generated by scripts/emit_paper_macros.py::write_tables (E05)",
            "\\begin{tabular}{cccccc}", "\\toprule",
            "$k_\\sigma$ & $h_\\sigma$ & \\textbf{Lead} & \\textbf{Recall} & "
            "\\textbf{FAR} & \\textbf{ARL}$_0$ \\\\", "\\midrule",
        ]
        for g in e05["grid"]:
            lines.append(
                f"{_fnum(g.get('k_sigma'),2)} & {_fnum(g.get('h_sigma'),1)} & "
                f"{_fnum(g.get('median_lead'))} & {_fnum(g.get('recall'),2)} & "
                f"{_fnum(g.get('far'),2)} & {_fnum(g.get('arl0'))} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        p = auto / "calibration_sweep_table.tex"
        p.write_text("\n".join(lines) + "\n")
        _provenance(p, "E05_calibration_sweep")
        written.append("calibration_sweep_table")

    return written


def _provenance(path: Path, exp: str) -> None:
    import json as _json
    from datetime import datetime, timezone
    path.with_suffix(".provenance.json").write_text(_json.dumps(
        {"source": f"scripts/emit_paper_macros.py::write_tables",
         "experiment": exp,
         "utc": datetime.now(timezone.utc).isoformat()}, indent=2))


SOURCE_FILES = (
    "E01_lead_time_cws/summary.json", "E02_lead_time_cws_recall/summary.json",
    "E02_lead_time_cws_recall/config_used.yaml", "E06_ablations/summary.json",
    "E07_augmented_cck/summary.json", "E09_beta_minus_contagion/summary.json",
    "E12_agent_vs_price_lag/summary.json",
)


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_source_fingerprints(results: Path, auto: Path) -> Path:
    rec = {}
    for rel in SOURCE_FILES:
        p = results / rel
        rec[rel] = _sha(p) if p.exists() else None
    out = auto / "SOURCES.json"
    out.write_text(json.dumps({"results_root": str(results), "files": rec}, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--auto", default="auto", help="output dir the manuscript \\inputs")
    ap.add_argument("--allow-unreportable", action="store_true",
                    help="emit leads the runway guard marks unreportable (diagnosis only)")
    args = ap.parse_args()
    global ALLOW_UNREPORTABLE
    ALLOW_UNREPORTABLE = bool(args.allow_unreportable)

    results = Path(args.results)
    auto = Path(args.auto)
    auto.mkdir(parents=True, exist_ok=True)

    e07 = _load(results, "E07_augmented_cck")
    groups = build_macros(results)
    if not groups:
        raise SystemExit("no summaries found under results/ - run the experiment slate first")

    # Macros that are integer-valued (counts and whole-step leads). The repo's
    # emit.fmt renders any |value|<100 with three decimals, so e.g. n_paired=47
    # would print as "47.000". We emit through emit_macros (to keep the
    # provenance sidecar authoritative) and then collapse ".000" tails on these
    # specific names so the tables read as integers.
    INT_MACROS = {
        "agentLeadPriceSteps", "agentLeadPriceNPairs", "betaMinusLead",
        "betaMinusNSub", "gammaThreeNSeeds", "leadKappaBarLoose",
        "leadKappaBarVd",
        # design macros read from config_used.yaml (rebuttal fix)
        "graphWindow", "snapEvery", "baselineW", "seedsCWS", "kappaLevels",
        "nAgents", "nAssets", "nTrajectories", "nSupercritical", "nSubcritical",
        "nEvents", "seedsAblation", "gammaThreeNSuper", "gammaThreeNSub",
    }
    #: Emitted verbatim: fmt would print the sparsification threshold as 0.250.
    RAW_MACROS = {"thresholdW"}
    INT_SUFFIXES = ("RcNPairs", "Rc")  # diff*Rc (whole steps) and *RcNPairs

    def _is_int_macro(name: str) -> bool:
        if name in INT_MACROS:
            return True
        return name.startswith("diff") and any(name.endswith(s) for s in INT_SUFFIXES)

    written = []
    for stem, macros in groups.items():
        path = auto / f"{stem}.tex"
        emit_macros(path, macros, source=f"scripts/emit_paper_macros.py::{stem}")
        # integer-cleanup pass, in-place, matching only the INT macros above
        text = path.read_text()
        for name in macros:
            if name in RAW_MACROS:
                text = re.sub(rf"(\\newcommand{{\\{name}}}{{)[^}}]*(}})",
                              lambda m, v=str(macros[name]): m.group(1) + v + m.group(2),
                              text)
            if _is_int_macro(name):
                text = re.sub(
                    rf"(\\newcommand{{\\{name}}}{{)(-?\d+)\.000(}})",
                    r"\1\2\3", text)
        # small-magnitude coefficients that fmt would flatten to (-)0.000: write
        # the full-precision value from the raw summary instead.
        if stem == "cck_augmented_macros" and e07:
            g3 = e07.get("gamma3_median")
            if g3 is not None:
                text = re.sub(
                    r"(\\newcommand{\\gammaThreeMedian}{)[^}]*(})",
                    rf"\g<1>{g3:.5f}\g<2>", text)
        # fixed sign threshold: keep one decimal, not fmt's three.
        text = text.replace(
            "\\newcommand{\\betaMinusTauNeg}{-0.100}",
            "\\newcommand{\\betaMinusTauNeg}{-0.1}")
        path.write_text(text)
        written.append(stem)

    # [REBUTTAL FIX] Fingerprint every result file the macros were read from, so
    # scripts/check_macros_fresh.py can refuse to build a PDF whose macros are
    # older than the results (the failure behind "361 paired trajectories").
    write_source_fingerprints(results, auto)
    print(f"wrote {len(written)} macro files to {auto}/:")
    for s in written:
        print(f"  auto/{s}.tex  (+ .provenance.json)")

    tables = write_tables(results, auto)
    print(f"wrote {len(tables)} table bodies to {auto}/:")
    for s in tables:
        print(f"  auto/{s}.tex  (+ .provenance.json)")


if __name__ == "__main__":
    main()



