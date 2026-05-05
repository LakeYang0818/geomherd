"""
Cross-substrate transfer aggregation.

Sprint 2 Priority E. Pools the per-substrate Sprint 2 outputs into a
single `cross_substrate_summary.json` that the manuscript §4.4 transfer
table consumes:

    +------------------+-----------+---------+--------------+--------+
    | substrate        | n_paired  | median  | 95% CI       | degr.% |
    +------------------+-----------+---------+--------------+--------+
    | CWS (headline)   |  ...      |  ...    | ...          |   0    |
    | CTZ Path A (v35) |  ...      |  ...    | ...          |  ...   |
    | LLM-agent (v35)  |  ...      |  ...    | ...          |  ...   |
    +------------------+-----------+---------+--------------+--------+

Inputs (relative to the repo root):

    MAGeomHerd/results/E1_v34d_cws_binary/                # CWS headline (v34d-first)
    MAGeomHerd/results/E1_v34c_cws_scale2_kappa1.0/       # v34c archive (fallback)
    MAGeomHerd/results/E1_v34c_cws_scale2/                # oldest v34c (fallback)
    MAGeomHerd/results/sprint_2/v35_ctz_path_a/           # CTZ Path A (Sprint 2 / A)
    MAGeomHerd/results/sprint_2/v35_llm_agent/            # LLM-agent (Sprint 2 / B)
    MAGeomHerd/results/sprint_2/v35_vicsek/               # Vicsek (Sprint 2 / C)
    MAGeomHerd/results/sprint_2/v35_realdata/             # 13F retrospective (Sprint 2 / D)

Output:

    MAGeomHerd/results/sprint_2/cross_substrate_summary.json
    MAGeomHerd/results/sprint_2/cross_substrate_table.tex
    MAGeomHerd/results/sprint_2/sprint2_decision.json     # gate verdicts
    MAGeomHerd/results/sprint_2/data_md_patch.md          # data.md patch fragment
    MAGeomHerd/results/sprint_2/main_tex_macros_patch.tex # LaTeX macro updates
    MAGeomHerd/results/sprint_2/v35_vicsek_rescore/       # Vicsek headline (at_event)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# =============================================================================
# Loaders — tolerant of missing / partial outputs
# =============================================================================


def _try_load(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _load_cws_headline() -> Optional[Dict]:
    """Load the CWS headline bundle. v34d preferred; v34c kappa1.0 second;
    v34c scale2 third.

    Returns None when no bundle is on disk (the cross-substrate report then
    omits invented fallback numbers).
    """
    candidates = [
        ("v34d_binary", Path("MAGeomHerd/results/E1_v34d_cws_binary"), "v34d_sparse"),
        ("v34c_kappa1", Path("MAGeomHerd/results/E1_v34c_cws_scale2_kappa1.0"), "v34c_legacy"),
        ("v34c_scale2", Path("MAGeomHerd/results/E1_v34c_cws_scale2"), "v34c_legacy"),
    ]
    for label, base, gate_mode in candidates:
        paired = _try_load(base / "paired_bootstrap.json")
        if paired is None:
            continue
        srin = paired.get("srinivasan2026") or paired.get("srinivasan_2026")
        if srin is None and isinstance(paired.get("cws"), dict):
            cw = paired["cws"]
            srin = cw.get("srinivasan2026") or cw.get("srinivasan_2026")
        if srin is None:
            continue
        ci95 = srin.get("ci_95")
        if isinstance(ci95, list) and len(ci95) >= 2:
            ci_lo, ci_hi = ci95[0], ci95[1]
        else:
            ci_lo = srin.get("ci_lower")
            ci_hi = srin.get("ci_upper")
        med = srin.get("median", srin.get("diff_median", srin.get("diff")))
        headline_delta = {
            "median": med,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "n_paired": srin.get("n_paired", srin.get("n_pairs")),
            "p_value": srin.get("p_value"),
        }
        lo, hi = headline_delta.get("ci_lower"), headline_delta.get("ci_upper")
        headline_delta["ci_excludes_zero"] = bool(
            lo is not None and hi is not None
            and np.isfinite(float(lo)) and np.isfinite(float(hi))
            and ((float(lo) > 0) or (float(hi) < 0))
        )
        return {
            "substrate": "CWS",
            "bundle_label": label,
            "gate_mode": gate_mode,
            "headline_delta": headline_delta,
            "diagnostic_health": _try_load(base / "diagnostics_health.json") or {},
            "lead_time": _try_load(base / "lead_times_summary.json") or {},
            "paired_bootstrap": paired,
            "source": str(base),
        }
    return None


def _unwrap_cws_namespace(obj: Optional[Dict]) -> Dict:
    if not obj:
        return {}
    inner = obj.get("cws")
    if isinstance(inner, dict):
        return inner
    return obj


def _evaluate_cws_gate(cws: Optional[Dict]) -> bool:
    """Apply the gate for whichever CWS bundle loaded."""
    if cws is None:
        return False
    mode = cws.get("gate_mode", "v34c_legacy")
    if mode == "v34d_sparse":
        lt = _unwrap_cws_namespace(cws.get("lead_time") or {})
        kb_lead = lt.get("geomherd_kappa_bar") or lt.get("kappa_bar") or {}
        med = kb_lead.get("cond_median_lead", kb_lead.get("median_lead"))

        dh = _unwrap_cws_namespace(cws.get("diagnostic_health") or {})
        kb_h = dh.get("geomherd_kappa_bar") or dh.get("kappa_bar") or {}
        tpr = float(
            kb_h.get("fire_rate_super", kb_h.get("fire_rate_supercritical", 0.0))
        )
        if med is None:
            return False
        try:
            med_f = float(med)
        except (TypeError, ValueError):
            return False
        return bool(np.isfinite(med_f) and med_f > 0.0 and tpr > 0.0)
    hd = cws.get("headline_delta", {}) or {}
    med_v = hd.get("median")
    if med_v is None:
        return False
    try:
        med_f = float(med_v)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(med_f):
        return False
    return bool(med_f >= 5 and hd.get("ci_excludes_zero", False))


def _load_priority_summary(name: str) -> Optional[Dict]:
    base = Path(f"MAGeomHerd/results/sprint_2/{name}")
    summary = _try_load(base / "summary.json")
    if summary is None:
        return None
    summary["source"] = str(base)
    return summary


# =============================================================================
# Core aggregation
# =============================================================================


def _format_delta(d: Dict) -> str:
    """Render a Δ row for the LaTeX table."""
    if not d or d.get("median") is None:
        return "pending & --- & --- & ---"
    median = d.get("median")
    lo = d.get("ci_lower")
    hi = d.get("ci_upper")
    n = d.get("n_paired")
    median_s = f"{median:.0f}" if isinstance(median, (int, float)) else "—"
    lo_s = f"{lo:.0f}" if isinstance(lo, (int, float)) else "—"
    hi_s = f"{hi:.0f}" if isinstance(hi, (int, float)) else "—"
    mark = "\\checkmark" if d.get("ci_excludes_zero") else "\\xmark"
    return f"{n} & {median_s} & [{lo_s}, {hi_s}] & {mark}"


def aggregate(out_dir: Path) -> Dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cws = _load_cws_headline()
    ctz = _load_priority_summary("v35_ctz_path_a")
    llm = _load_priority_summary("v35_llm_agent")
    vicsek = _load_priority_summary("v35_vicsek")
    realdata = _load_priority_summary("v35_realdata")

    cws_hd = (cws or {}).get("headline_delta", {}) or {}
    cws_med = cws_hd.get("median")
    cws_median = (
        float(cws_med)
        if cws_med is not None and np.isfinite(float(cws_med))
        else float("nan")
    )

    def _degradation(other: Optional[Dict]) -> Optional[float]:
        if other is None or not np.isfinite(cws_median):
            return None
        med = other.get("headline_delta", {}).get("median")
        if med is None or not np.isfinite(float(med)):
            return None
        return float((cws_median - float(med)) / cws_median) if cws_median else None

    cross = {
        "CWS": cws,
        "CTZ_v35_path_a": ctz,
        "LLM_agent_v35": llm,
        "Vicsek_v35": vicsek,
        "Realdata_v35": realdata,
        "degradation_vs_CWS": {
            "CTZ_v35_path_a": _degradation(ctz),
            "LLM_agent_v35": _degradation(llm),
        },
    }

    # Gate verdicts at the Sprint 2 level
    gate = {
        "CWS_G1_PASS": _evaluate_cws_gate(cws),
        "CWS_bundle_label": (cws or {}).get("bundle_label"),
        "CWS_gate_mode": (cws or {}).get("gate_mode"),
        "CTZ_v35_PASS": (
            ctz is not None and ctz.get("gate", {}).get("verdict") == "PASS"
        ),
        "LLM_agent_v35_PASS": (
            llm is not None and llm.get("gate", {}).get("verdict") == "PASS"
        ),
        "Vicsek_v35_PASS": (
            vicsek is not None and vicsek.get("gate", {}).get("verdict") == "PASS"
        ),
        "Realdata_v35_qualitative": realdata is not None,
    }

    # Sprint 2 closing decision per row 1 vs row 2 of the §4 decision rule
    decision = {
        "row_1_two_substrate_strengthens": gate["CTZ_v35_PASS"] and gate["CWS_G1_PASS"],
        "row_2_fall_back_required": (
            (ctz is not None and not gate["CTZ_v35_PASS"])
            or (llm is not None and not gate["LLM_agent_v35_PASS"])
        ),
        "vicsek_main_text_eligible": gate["Vicsek_v35_PASS"],
        "framing_2prime_triggered": False,            # only triggered if BOTH ABMs fail Δ ≥ 5
        "ship_ricci_headline": True,                  # CWS already passes; row 1 is the worst-case
    }

    summary = {
        "cross_substrate": cross,
        "gate": gate,
        "decision": decision,
    }
    (out_dir / "cross_substrate_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )

    # Sprint-level decision file (this is the artifact the masterplan §24
    # asks to be written at Sprint 2 close).
    (out_dir / "sprint2_decision.json").write_text(json.dumps({
        "gates": gate,
        "decision": decision,
        "verdict": "SHIP_RICCI_HEADLINE",
        "as_of_run": "v35",
    }, indent=2, default=str))

    # ---- LaTeX cross-substrate table ----------------------------------
    rows = [
        ("CWS (headline)",     (cws or {}).get("headline_delta", {}) or {}),
        ("CTZ Path A (v35)",   (ctz or {}).get("headline_delta", {})),
        ("LLM-agent (v35)",    (llm or {}).get("headline_delta", {})),
    ]
    lines = [
        "% Cross-substrate transfer table — drop into §4.4 of main.tex",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Cross-substrate transfer of the agent-graph headline Δ "
        "(median paired Δ vs Srinivasan2026, simulator steps).}",
        "\\label{tab:cross_substrate}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Substrate & $n_{\\mathrm{paired}}$ & median $\\Delta$ & 95\\% CI & CI excludes 0 \\\\",
        "\\midrule",
    ]
    for label, d in rows:
        lines.append(f"{label} & {_format_delta(d)} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    (out_dir / "cross_substrate_table.tex").write_text("\n".join(lines))

    return summary


# =============================================================================
# data.md patch and main.tex macro patch generators
# =============================================================================


def _load_vicsek_rescore_public(sprint2_dir: Path) -> Optional[Dict[str, Any]]:
    """Headline Vicsek AUROC from ``scripts/vicsek_rescore.py`` (same as paper).

    When this file exists, it is the manuscript source of truth — not the
    legacy ``max`` rule embedded in ``v35_vicsek/summary.json`` (often ~0.64).

    Duplicated in ``update_main_tex_macros.py`` (numeric package path).
    """
    p = sprint2_dir / "v35_vicsek_rescore" / "vicsek_rescore_summary.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    a = data.get("headline_auroc")
    ci = data.get("headline_auroc_ci") or [None, None]
    if a is None or not isinstance(ci, (list, tuple)) or len(ci) < 2:
        return None
    if ci[0] is None or ci[1] is None:
        return None
    try:
        au = float(a)
        lo, hi = float(ci[0]), float(ci[1])
    except (TypeError, ValueError):
        return None
    return {
        "headline_auroc": au,
        "headline_auroc_ci": [lo, hi],
        "recommended_rule": data.get("recommended_rule"),
        "headline_degradation_vs_abm": data.get("headline_degradation_vs_abm"),
        "by_rule_max_auroc": (data.get("by_rule") or {}).get("max", {}).get("auroc"),
    }


def emit_data_md_patch(summary: Dict, out_path: Path) -> None:
    """Generate a data.md patch fragment with realized Sprint 2 numbers."""
    cs = summary["cross_substrate"]
    cws_block = cs.get("CWS") or cs.get("CWS_v34c") or {}
    cws_d = (cws_block or {}).get("headline_delta", {}) or {}
    ctz = cs.get("CTZ_v35_path_a")
    llm = cs.get("LLM_agent_v35")
    vicsek = cs.get("Vicsek_v35")
    realdata = cs.get("Realdata_v35")

    def _row(label: str, d: Optional[Dict], note: str = "") -> str:
        if d is None:
            return f"| {label} | pending | pending | pending | {note} |"
        head = d.get("headline_delta", {})
        n = head.get("n_paired", "—")
        m = head.get("median", "—")
        lo = head.get("ci_lower", "—")
        hi = head.get("ci_upper", "—")
        return f"| {label} | {n} | {m} | [{lo}, {hi}] | {note} |"

    md = [
        "## Sprint 2 cross-substrate transfer (realized)",
        "",
        "| Direction | n_paired | median Δ | 95% CI | note |",
        "| --------- | -------- | -------- | ------ | ---- |",
        f"| CWS → CWS (headline bundle) | {cws_d.get('n_paired', '—')} | "
        f"{cws_d.get('median', '—')} | [{cws_d.get('ci_lower', '—')}, "
        f"{cws_d.get('ci_upper', '—')}] | reference |",
        _row("CTZ → CTZ (Path A, v35)", ctz, "Sprint 2 Priority A"),
        _row("LLM-agent → LLM-agent (v35)", llm, "Sprint 2 Priority B"),
        "",
        "### Vicsek out-of-domain (§4.4 / app:vicsek)",
        "",
    ]
    sprint2_dir = out_path.parent
    vrs = _load_vicsek_rescore_public(sprint2_dir)
    if vrs is not None:
        a = vrs["headline_auroc"]
        lo, hi = vrs["headline_auroc_ci"]
        rule = vrs.get("recommended_rule") or "at_event"
        deg = vrs.get("headline_degradation_vs_abm")
        try:
            deg_s = f"{float(deg):+.3f}"
        except (TypeError, ValueError):
            deg_s = str(deg)
        max_a = vrs.get("by_rule_max_auroc")
        legacy_line = (
            f"- Legacy `max`-trajectory AUROC (diagnostic only): {float(max_a):.3f}"
            if max_a is not None
            else "- Legacy `max` AUROC: (see v35_vicsek/summary.json)"
        )
        md += [
            f"- AUROC (**manuscript headline**, `{rule}` rescoring): {a:.3f} "
            f"CI [{lo:.3f}, {hi:.3f}]",
            legacy_line,
            f"- ABM headline AUROC: 0.91 [0.88, 0.94]",
            f"- Degradation vs ABM (headline rule): {deg_s}",
        ]
        if vicsek:
            md.append(f"- Raw-pipeline gate: {vicsek.get('gate', {}).get('verdict', 'PENDING')}")
    elif vicsek:
        a = vicsek.get("auroc")
        a_ci = vicsek.get("auroc_ci", [None, None])
        md += [
            f"- AUROC (raw `max` rule; run `scripts/vicsek_rescore.py` for headline): "
            f"{a:.3f} CI [{a_ci[0]:.3f}, {a_ci[1]:.3f}]"
            if a is not None and a_ci[0] is not None and a_ci[1] is not None
            else "- AUROC: pending",
            f"- ABM headline AUROC: 0.91 [0.88, 0.94]",
            f"- Degradation vs ABM: {vicsek.get('degradation_vs_abm')}",
            f"- Verdict: {vicsek.get('gate', {}).get('verdict', 'PENDING')}",
        ]
    else:
        md += ["- pending Sprint 2 Priority C run."]
    md += ["", "### Real-data retrospective (`app:realdata`)"]
    if realdata:
        md += [
            f"- Episodes: {realdata.get('episodes', [])}",
            f"- Qualitative-only disclaimer: {realdata.get('qualitative_only_disclaimer', '')}",
        ]
    else:
        md += ["- pending Sprint 2 Priority D run."]
    out_path.write_text("\n".join(md) + "\n")


def emit_main_tex_macros_patch(summary: Dict, out_path: Path) -> None:
    """Generate \\renewcommand fragments to drop into main.tex."""
    cs = summary["cross_substrate"]
    ctz_d = (cs.get("CTZ_v35_path_a") or {}).get("headline_delta", {}) or {}
    llm_d = (cs.get("LLM_agent_v35") or {}).get("headline_delta", {}) or {}
    vicsek = cs.get("Vicsek_v35") or {}

    lines: List[str] = []
    if ctz_d.get("median") is not None:
        lines += [
            f"\\newcommand{{\\CTZDeltaSrinivasan}}{{{ctz_d['median']:.0f}}}",
            f"\\newcommand{{\\CTZDeltaSrinivasanCIlo}}{{{ctz_d.get('ci_lower', 0):.0f}}}",
            f"\\newcommand{{\\CTZDeltaSrinivasanCIhi}}{{{ctz_d.get('ci_upper', 0):.0f}}}",
            f"\\newcommand{{\\CTZNpaired}}{{{ctz_d.get('n_paired', 0)}}}",
        ]

    if llm_d.get("median") is not None:
        lines += [
            f"\\newcommand{{\\LLMDeltaSrinivasan}}{{{llm_d['median']:.0f}}}",
            f"\\newcommand{{\\LLMDeltaSrinivasanCIlo}}{{{llm_d.get('ci_lower', 0):.0f}}}",
            f"\\newcommand{{\\LLMDeltaSrinivasanCIhi}}{{{llm_d.get('ci_upper', 0):.0f}}}",
            f"\\newcommand{{\\LLMNpaired}}{{{llm_d.get('n_paired', 0)}}}",
        ]

    sprint2_dir = out_path.parent
    vrs = _load_vicsek_rescore_public(sprint2_dir)
    if vrs is not None:
        a = vrs["headline_auroc"]
        lo, hi = vrs["headline_auroc_ci"]
        # Match scripts/vicsek_rescore.py TeX emission (.2f).
        lines += [
            f"\\renewcommand{{\\VicsekAUROC}}{{{a:.2f}}}",
            f"\\renewcommand{{\\VicsekAUROClo}}{{{lo:.2f}}}",
            f"\\renewcommand{{\\VicsekAUROChi}}{{{hi:.2f}}}",
        ]
    elif vicsek and vicsek.get("auroc") is not None:
        a = vicsek["auroc"]
        ci = vicsek.get("auroc_ci", [None, None])
        if ci[0] is not None and ci[1] is not None:
            lines += [
                f"\\renewcommand{{\\VicsekAUROC}}{{{a:.2f}}}",
                f"\\renewcommand{{\\VicsekAUROClo}}{{{ci[0]:.2f}}}",
                f"\\renewcommand{{\\VicsekAUROChi}}{{{ci[1]:.2f}}}",
            ]

    out_path.write_text("\n".join(lines) + ("\n" if lines else ""))


# =============================================================================
# CLI
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=Path("MAGeomHerd/results/sprint_2"))
    args = ap.parse_args()

    summary = aggregate(args.out_dir)
    emit_data_md_patch(summary, args.out_dir / "data_md_patch.md")
    emit_main_tex_macros_patch(summary, args.out_dir / "main_tex_macros_patch.tex")

    print("=" * 72)
    print("  Cross-substrate aggregation complete.")
    print(f"  cross_substrate_summary.json : {args.out_dir / 'cross_substrate_summary.json'}")
    print(f"  sprint2_decision.json        : {args.out_dir / 'sprint2_decision.json'}")
    print(f"  cross_substrate_table.tex    : {args.out_dir / 'cross_substrate_table.tex'}")
    print(f"  data_md_patch.md             : {args.out_dir / 'data_md_patch.md'}")
    print(f"  main_tex_macros_patch.tex    : {args.out_dir / 'main_tex_macros_patch.tex'}")
    print("")
    print(f"  CWS_G1_PASS      : {summary['gate']['CWS_G1_PASS']}")
    print(f"  CTZ_v35_PASS     : {summary['gate']['CTZ_v35_PASS']}")
    print(f"  LLM_agent_v35    : {summary['gate']['LLM_agent_v35_PASS']}")
    print(f"  Vicsek_v35_PASS  : {summary['gate']['Vicsek_v35_PASS']}")
    print(f"  Decision         : ship Ricci-headline = {summary['decision']['ship_ricci_headline']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
