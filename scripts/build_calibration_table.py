#!/usr/bin/env python3
"""
build_calibration_table.py — assemble the (k_sigma, direction) sweep table
from existing calibration run directories.

Reads:
  MAGeomHerd/results/E1_v34c_cws_scale2_calib_k{1.0,1.5,2.0,2.5,3.0}_{up,down,abs}/
    lead_times_summary.json
    diagnostics_health.json
    paired_bootstrap.json   (optional)

For each (k_sigma, direction) pair, extracts:
  - κ̄_OR median lead, CI, n
  - κ̄_OR fire rate on supercriticals (recall), subcriticals (FAR)
  - paired Δ vs Srinivasan if available

Emits:
  paper/auto/calibration_sweep_table.tex

Pure post-hoc — no simulator needed.

Usage:
    python scripts/build_calibration_table.py \\
        --calib-root MAGeomHerd/results \\
        --calib-prefix E1_v34c_cws_scale2_calib \\
        --out-file paper/auto/calibration_sweep_table.tex
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"  WARN: parse failed for {path}: {e}")
        return None


def _fmt(x: Any, prec: int = 0) -> str:
    if x is None:
        return r"\textit{n/a}"
    if isinstance(x, float) and math.isnan(x):
        return r"\textit{n/a}"
    try:
        return f"{float(x):.{prec}f}"
    except Exception:
        return str(x)


def _fmt_ci(lo: Any, hi: Any) -> str:
    return f"[{_fmt(lo, 0)},{_fmt(hi, 0)}]"


def _row_for(
    calib_root: Path,
    prefix: str,
    k: float,
    direction: str,
    substrate: str = "cws",
) -> Dict[str, Any]:
    dirname = f"{prefix}_k{k:.1f}_{direction}"
    d = calib_root / dirname
    out: Dict[str, Any] = {
        "k": k,
        "direction": direction,
        "dirname": dirname,
        "found": d.exists(),
    }
    if not d.exists():
        return out

    lead = _load_json(d / "lead_times_summary.json") or {}
    health = _load_json(d / "diagnostics_health.json") or {}
    pb = _load_json(d / "paired_bootstrap.json") or {}

    lead_kbar = lead.get(substrate, {}).get("geomherd_kappa_bar", {})
    health_kbar = health.get(substrate, {}).get("geomherd_kappa_bar", {})
    pb_srin = pb.get(substrate, {}).get("srinivasan2026", {})

    out.update(
        {
            "median_lead": lead_kbar.get("median_lead"),
            "ci_lo": lead_kbar.get("ci_lower"),
            "ci_hi": lead_kbar.get("ci_upper"),
            "n": lead_kbar.get("n"),
            "fire_super": health_kbar.get("fire_rate_supercritical"),
            "fire_sub": health_kbar.get("fire_rate_subcritical"),
            "delta_srin": pb_srin.get("diff"),
            "delta_srin_lo": pb_srin.get("ci_lower"),
            "delta_srin_hi": pb_srin.get("ci_upper"),
        }
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--calib-root",
        type=Path,
        required=True,
        help="Parent dir holding the calib subdirs.",
    )
    ap.add_argument(
        "--calib-prefix",
        type=str,
        default="E1_v34c_cws_scale2_calib",
        help="Prefix before _k<value>_<direction>.",
    )
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--substrate", type=str, default="cws")
    ap.add_argument(
        "--k-values",
        type=float,
        nargs="+",
        default=[1.0, 1.5, 2.0, 2.5, 3.0],
    )
    ap.add_argument(
        "--directions",
        type=str,
        nargs="+",
        default=["up", "down", "abs"],
    )
    args = ap.parse_args()

    rows: List[Dict[str, Any]] = []
    for k in args.k_values:
        for d in args.directions:
            row = _row_for(args.calib_root, args.calib_prefix, k, d, args.substrate)
            rows.append(row)
            status = "OK" if row["found"] else "MISSING"
            label = f"k={k:.1f} dir={d}"
            print(f"  {label:18s} [{status:>7}]")

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append(r"\begin{tabular}{cccccccc}")
    lines.append(r"\toprule")
    lines.append(
        r"$k_\sigma$ & dir & Med.\ lead & 95\% CI & $n$ & "
        r"Recall$_{\mathrm{sup}}$ & FAR$_{\mathrm{sub}}$ & "
        r"$\Delta$ vs Srin \\"
    )
    lines.append(r"\midrule")

    for row in rows:
        if not row["found"]:
            lines.append(
                rf"{row['k']:.1f} & {row['direction']} & "
                rf"\multicolumn{{6}}{{c}}{{\textit{{run missing}}}} \\"
            )
            continue
        med = _fmt(row.get("median_lead"), 0)
        ci = _fmt_ci(row.get("ci_lo"), row.get("ci_hi"))
        n = _fmt(row.get("n"), 0)
        rec = _fmt(row.get("fire_super"), 2)
        far = _fmt(row.get("fire_sub"), 2)
        delta = _fmt(row.get("delta_srin"), 1)
        delta_ci = _fmt_ci(row.get("delta_srin_lo"), row.get("delta_srin_hi"))
        lines.append(
            rf"{row['k']:.1f} & {row['direction']} & {med} & {ci} & "
            rf"{n} & {rec} & {far} & {delta}\,{delta_ci} \\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    args.out_file.write_text("\n".join(lines) + "\n")
    print(f"\nWROTE {args.out_file}")
    n_found = sum(1 for r in rows if r["found"])
    print(f"  {n_found}/{len(rows)} cells have data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
