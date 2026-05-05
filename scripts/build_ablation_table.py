#!/usr/bin/env python3
"""
build_ablation_table.py — reads ablation outputs and emits Table 3 LaTeX.

Reads:
  MAGeomHerd/results/E1_v34d_cws_binary/    (headline, top row)
  MAGeomHerd/results/ablations/<id>/         (one per ablation)

Each directory must contain:
  extended_metrics_panel.json   (precision, recall, AUROC, conditional_lead)
  lead_times_summary.json       (median lead with CI)

Emits:
  paper/auto/ablation_table.tex

Usage:
    python scripts/build_ablation_table.py \
        --headline-dir MAGeomHerd/results/E1_v34d_cws_binary \
        --ablations-root MAGeomHerd/results/ablations \
        --manifest MAGeomHerd/configs/ablations/_manifest.json \
        --out-file paper/auto/ablation_table.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict


def _load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"  WARN: failed to parse {path}: {e}")
        return None


def _fmt(x: Any, prec: int = 0) -> str:
    if x is None:
        return r"\textit{TBD}"
    if isinstance(x, float) and math.isnan(x):
        return r"\textit{n/a}"
    try:
        return f"{float(x):.{prec}f}"
    except Exception:
        return str(x)


def _row_metrics(panel: Dict, lead: Dict, substrate: str = "cws") -> Dict[str, str]:
    if panel is None or lead is None:
        return {"precision": r"\textit{TBD}", "recall": r"\textit{TBD}",
                "auroc": r"\textit{TBD}", "median_lead": r"\textit{TBD}",
                "ci": r"\textit{TBD}"}
    kbar = panel.get("geomherd_kappa_bar", {})
    cl = kbar.get("conditional_lead", {})
    lead_kbar = lead.get(substrate, {}).get("geomherd_kappa_bar", {})
    # Median lead and its CI must come from the same object: `conditional_lead`
    # in extended_metrics_panel.json. Mixing median from `conditional_lead` with
    # CI from lead_times_summary.json produced inconsistent rows (e.g. [10,407]
    # vs median 178 while ci_lo/ci_hi in the panel were [71,407]).
    ci_lo = cl.get("ci_lo")
    ci_hi = cl.get("ci_hi")
    if ci_lo is None or ci_hi is None:
        ci_lo = lead_kbar.get("ci_lower")
        ci_hi = lead_kbar.get("ci_upper")
    return {
        "precision":   _fmt(kbar.get("precision"), 2),
        "recall":      _fmt(kbar.get("recall"), 2),
        "auroc":       _fmt(kbar.get("auroc"), 2),
        "median_lead": _fmt(cl.get("median_lead"), 0),
        "ci":          (f"[{_fmt(ci_lo, 0)}, {_fmt(ci_hi, 0)}]"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--headline-dir",   type=Path, required=True)
    ap.add_argument("--ablations-root", type=Path, required=True)
    ap.add_argument("--manifest",       type=Path, required=True)
    ap.add_argument("--out-file",       type=Path, required=True)
    ap.add_argument("--substrate",      type=str, default="cws")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())

    h_panel = _load_json(args.headline_dir / "extended_metrics_panel.json")
    h_lead  = _load_json(args.headline_dir / "lead_times_summary.json")
    h_metrics = _row_metrics(h_panel, h_lead, args.substrate)

    sections: Dict[str, list] = {}
    for ab in manifest:
        ab_dir = args.ablations_root / ab["id"]
        panel = _load_json(ab_dir / "extended_metrics_panel.json")
        lead  = _load_json(ab_dir / "lead_times_summary.json")
        metrics = _row_metrics(panel, lead, args.substrate)
        complete = (panel is not None) and (lead is not None)
        sections.setdefault(ab["section"], []).append({
            "id": ab["id"], "label": ab["label"], "note": ab["note"],
            "metrics": metrics, "complete": complete,
        })
        status = "OK" if complete else "MISSING"
        print(f"  {ab['id']:25s} [{status:>7}]  {ab['label']}")

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"Configuration & Precision & Recall & AUROC & Med.\ lead & 95\% CI \\")
    lines.append(r"\midrule")
    lines.append(
        rf"\textbf{{Headline}} ($\bar{{\kappa}}_{{\mathrm{{OR}}}}^{{+}}$, "
        rf"$w_t$=binary, LP $W_1$, CUSUM, 80 seeds) & "
        rf"{h_metrics['precision']} & {h_metrics['recall']} & "
        rf"{h_metrics['auroc']} & {h_metrics['median_lead']} & {h_metrics['ci']} \\"
    )
    lines.append(r"\midrule")

    SECTION_ORDER = ["Detector", "Geometry", "Triplet"]
    for section in SECTION_ORDER:
        if section not in sections:
            continue
        lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{section} ablations}}}} \\")
        for ab in sections[section]:
            m = ab["metrics"]
            note_marker = ""
            if "REQUIRES" in ab["note"]:
                note_marker = r"\textsuperscript{$\ddagger$}"
            label = rf"$\to$ {ab['label']}{note_marker}"
            row = (f"{label} & {m['precision']} & {m['recall']} & "
                   f"{m['auroc']} & {m['median_lead']} & {m['ci']} \\\\")
            lines.append(row)
        lines.append(r"\addlinespace")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    args.out_file.write_text("\n".join(lines) + "\n")
    print(f"\nWROTE {args.out_file}")

    n_complete = sum(1 for s in sections.values() for ab in s if ab["complete"])
    n_total = sum(len(s) for s in sections.values())
    print(f"  {n_complete}/{n_total} ablation rows have data; remainder shown as TBD.")
    if h_panel is None:
        print("  WARN: headline directory is missing data — top row is TBD.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
