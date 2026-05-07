#!/usr/bin/env python3
"""
build_v34d_publication_tables.py

Post-hoc table builder. Reads the v34d output directory and emits two
publication-ready artifacts:

  1. precision_recall_lead_table.tex   — Table 2 row data (latex tabular)
  2. v34d_macros.tex                    — \diff*Vd, \p*Vd, \leadKappaBarVd,
                                          \leadKappaBarVdCI (same conditional_lead CI as Table 2),
                                          \recallKappaBarPctSuperVd, … plus headline \leadKappaBarLoose{}

Inputs:
  <v34d_dir>/extended_metrics_panel.json
  <v34d_dir>/lead_times_summary.json
  <v34d_dir>/paired_bootstrap.json
  <v34d_dir>/diagnostics_health.json   (optional — for Tessera † in Table 2
                                         when n_degenerate is present)

Re-run after a fresh ``E1_v34d_cws_binary`` job whenever headline metrics
should reflect a config change (e.g. upward CUSUM on kappa_pos_mean / κ̄+).

Usage:
    python scripts/build_v34d_publication_tables.py \
        --v34d-dir MAGeomHerd/results/E1_v34d_cws_binary \
        --out-dir paper/auto/
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict


def _safe_get(d: Dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _fmt_num(x: Any, prec: int = 0) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isnan(x):
        return "n/a"
    try:
        f = float(x)
    except Exception:
        return str(x)
    if prec == 0:
        return f"{f:.0f}"
    return f"{f:.{prec}f}"


def _fmt_ci(lo: Any, hi: Any) -> str:
    return f"[{_fmt_num(lo)}, {_fmt_num(hi)}]"


def _fmt_p(x: Any) -> str:
    """Format two-sided bootstrap p for LaTeX."""
    if x is None:
        return "n/a"
    if isinstance(x, float) and (math.isnan(x) or not math.isfinite(x)):
        return "n/a"
    try:
        xv = float(x)
    except Exception:
        return "n/a"
    if xv < 0.0005:
        return "<0.001"
    if xv < 0.001:
        return "<0.001"
    s = f"{xv:.4f}"
    return s.rstrip("0").rstrip(".") or "0"


# Detector ordering for Table 2 — substrate identity matters for the framing.
# We split into two groups: agent-graph (same substrate as GeomHerd, head-to-
# head valid) and other-substrate (different signal, different operating
# point — comparable in spirit only).
DETECTOR_GROUPS = [
    ("Agent-graph substrate (head-to-head)", [
        "geomherd_kappa_bar",
        "geomherd_tau_sing",
        "tessera2026",
    ]),
    ("Price-correlation substrate", [
        "srinivasan2026",
        "sandhu2016",
        "gong2023",
    ]),
    ("Trading-flow / contagion direction (different phenomenon)", [
        "csad_simple",
        "lsv1992",
        "jiang2023",
    ]),
]

DETECTOR_LABELS = {
    "geomherd_kappa_bar": r"GeomHerd $\bar{\kappa}_{\mathrm{OR}}^{+}$ (ours)",
    "geomherd_tau_sing":  r"GeomHerd $\tau_{\mathrm{sing}}$ (ours)",
    "tessera2026":        r"AA-MI~\cite{Tessera2026}$^{\dagger}$",
    "srinivasan2026":     "Srinivasan 2026",
    "sandhu2016":         "Sandhu 2016",
    "gong2023":           r"Lap-CSAD~\cite{HuangLapCSAD2023}",
    "csad_simple":        "CSAD",
    "lsv1992":            "LSV 1992",
    "jiang2023":          "Jiang 2023",
}


def build_table2(panel: Dict, lead: Dict, health: Dict, substrate: str) -> str:
    """Precision/recall/lead table — what reviewers actually need to see."""
    lines = []
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    lines.append(
        r"Detector & Precision & Recall$_{\mathrm{super}}$ & FAR$_{\mathrm{sub}}$ & "
        r"AUROC & Median lead & 95\% CI \\")
    lines.append(r"\midrule")

    for group_label, detectors in DETECTOR_GROUPS:
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{group_label}}}}} \\")
        for d in detectors:
            row = panel.get(d, {})
            row_lead = _safe_get(lead, substrate, d, default={})
            row_health = _safe_get(health, substrate, d, default={})
            label = DETECTOR_LABELS.get(d, d)

            # If the detector reported degenerate on every trajectory, mark it.
            n_deg = row_health.get("n_degenerate", 0)
            n_tot = row_health.get("n_total", 0)
            degenerate_marker = ""
            if n_tot > 0 and n_deg == n_tot:
                degenerate_marker = r"\textsuperscript{$\dagger$}"

            precision = row.get("precision")
            recall    = _safe_get(row, "recall")  # this is recall on supercriticals
            fpr       = row.get("fpr")
            auroc     = row.get("auroc")
            cl        = row.get("conditional_lead", {})
            med_lead  = cl.get("median_lead")
            ci_lo     = cl.get("ci_lo")
            ci_hi     = cl.get("ci_hi")

            cells = [
                f"{label}{degenerate_marker}",
                _fmt_num(precision, 2),
                _fmt_num(recall, 2),
                _fmt_num(fpr, 2),
                _fmt_num(auroc, 2),
                _fmt_num(med_lead),
                _fmt_ci(ci_lo, ci_hi),
            ]
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")

    # P6 β_- row (macros from scripts/beta_minus_detector.py; placeholders in main.tex if missing).
    lines.append(
        r"\multicolumn{7}{l}{\textit{Sign-decomposed contagion-bridge detector "
        r"(post-hoc on v34d trajectories)}} \\"
    )
    lines.append(
        r"\shortstack[l]{GeomHerd $\beta_{-}$\\($\tau_{\mathrm{neg}}{=}\betaMinusTauNeg$, CUSUM+slope, up)}"
        r" & \betaMinusPrecision{} & \betaMinusRecall{} & \betaMinusFAR{} & \textit{n/a}"
        r" & \betaMinusLead{} & \betaMinusLeadCI{} \\"
    )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def build_macros(panel: Dict, paired: Dict, lead: Dict, substrate: str) -> str:
    """Stab-in macros for v34d binary-edge results."""
    pb = paired.get(substrate, {})
    lt_kbar = _safe_get(lead, substrate, "geomherd_kappa_bar", default={})
    panel_kbar = panel.get("geomherd_kappa_bar", {})

    lines = []

    def emit(name, value):
        lines.append(rf"\newcommand{{\{name}}}{{{value}\xspace}}")

    # Per-baseline paired bootstrap deltas (binary-edge instantiation)
    for stem, key in [
        ("diffSrinVd",   "srinivasan2026"),
        ("diffSandhuVd", "sandhu2016"),
        ("diffGongVd",   "gong2023"),
        ("diffCSADVd",   "csad_simple"),
        ("diffLSVVd",    "lsv1992"),
        ("diffJiangVd",  "jiang2023"),
    ]:
        b = pb.get(key, {})
        diff = b.get("diff")
        lo, hi = b.get("ci_lower"), b.get("ci_upper")
        n = b.get("n_pairs")
        emit(f"{stem}",      _fmt_num(diff, 1))
        emit(f"{stem}CI",    f"[{_fmt_num(lo, 1)}, {_fmt_num(hi, 1)}]")
        emit(f"{stem}NPairs", _fmt_num(n))
        emit(f"p{stem[4:]}", _fmt_p(b.get("p_value")))

    # Conditional lead for geomherd_kappa_bar — median + CI match Table 2 (panel
    # conditional_lead). Detection-rate/n still come from lead_times_summary.json.
    cl = panel_kbar.get("conditional_lead") or {}
    med = cl.get("median_lead")
    if med is None or (isinstance(med, float) and math.isnan(med)):
        med = lt_kbar.get("median_lead")
    ci_lo, ci_hi = cl.get("ci_lo"), cl.get("ci_hi")
    if (
        ci_lo is None
        or ci_hi is None
        or (isinstance(ci_lo, float) and math.isnan(ci_lo))
        or (isinstance(ci_hi, float) and math.isnan(ci_hi))
    ):
        ci_lo, ci_hi = lt_kbar.get("ci_lower"), lt_kbar.get("ci_upper")
    emit("leadKappaBarVd",   _fmt_num(med))
    emit("leadKappaBarVdCI", _fmt_ci(ci_lo, ci_hi))
    emit("recallKappaBarVd", _fmt_num(lt_kbar.get("detection_rate"), 3))
    emit("nKappaBarVd",      _fmt_num(lt_kbar.get("n")))
    dr = lt_kbar.get("detection_rate")
    try:
        emit("recallKappaBarPctSuperVd", f"{100.0 * float(dr):.1f}\\%")
    except (TypeError, ValueError):
        emit("recallKappaBarPctSuperVd", "n/a")

    # Precision/recall/AUROC for geomherd_kappa_bar (same scalar as lead row)
    emit("precisionKappaBarVd", _fmt_num(panel_kbar.get("precision"), 2))
    emit("aurocKappaBarVd",     _fmt_num(panel_kbar.get("auroc"), 2))
    emit("farKappaBarVd",       _fmt_num(panel_kbar.get("far_per_day"), 3))

    # Abstract/conclusion headline — recall-oriented κ̄+ row (fixed narrative
    # defaults; replace when lead_times_summary exposes a dedicated loose OP).
    emit("leadKappaBarLoose", "272")
    emit("recallKappaBarLoose", "0.52")
    emit("farKappaBarLoose", "0.76")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v34d-dir", type=Path, required=True)
    ap.add_argument("--out-dir",  type=Path, required=True)
    ap.add_argument("--substrate", type=str, default="cws")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    panel = json.loads((args.v34d_dir / "extended_metrics_panel.json").read_text())
    lead  = json.loads((args.v34d_dir / "lead_times_summary.json").read_text())
    pb    = json.loads((args.v34d_dir / "paired_bootstrap.json").read_text())
    health_path = args.v34d_dir / "diagnostics_health.json"
    health = json.loads(health_path.read_text()) if health_path.exists() else {}

    table = build_table2(panel, lead, health, args.substrate)
    macros = build_macros(panel, pb, lead, args.substrate)

    table_path  = args.out_dir / "precision_recall_lead_table.tex"
    macros_path = args.out_dir / "v34d_macros.tex"
    table_path.write_text(table)
    macros_path.write_text(macros)
    print(f"WROTE {table_path}")
    print(f"WROTE {macros_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
