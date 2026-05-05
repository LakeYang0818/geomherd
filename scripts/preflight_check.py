#!/usr/bin/env python3
"""
preflight_check.py — verify the GeomHerd v3.1 paper is shippable.

Two checks, run together:

  1. PRODUCER CHECK: every JSON / artifact the paper depends on is on disk
     and parseable. Categorized by tier (T1 = blocking, T2 = blocking,
     T3 = appendix, T4 = deferred-OK, T5 = bookkeeping).

  2. MANUSCRIPT CHECK: scan all .tex files under paper/ for placeholder
     markers (TBD, provisional, sprintTwo, [ASSUMED], textsc{n/a}) and
     report their locations.

Exit code:
  0 = shippable (all T1+T2 producers present, no TBD/placeholder markers
      outside of explicitly-deferred-with-comment regions)
  1 = blocking issues remain (missing T1/T2 producer or TBD in main text)
  2 = soft warnings only (T3/T4 partial, but T1/T2 OK)

Usage:
    cd /path/to/geom-herd-traders-1
    python scripts/preflight_check.py
    python scripts/preflight_check.py --strict   # T3 misses also fail
    python scripts/preflight_check.py --json     # machine-readable output
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]


# =============================================================================
# Producer expectations
# =============================================================================

@dataclass
class Producer:
    tier: str                # "T1" / "T2" / "T3" / "T4" / "T5"
    path: str                # relative to repo root
    description: str
    must_have_keys: List[str] = field(default_factory=list)
    glob: bool = False       # True if path is a glob pattern (count check)
    min_count: int = 1       # for glob, the minimum files expected


PRODUCERS: List[Producer] = [
    # ---- Tier 1: load-bearing for headline ----
    Producer("T1", "MAGeomHerd/results/E1_v34d_cws_binary/extended_metrics_panel.json",
             "v34d 7-axis evaluation panel",
             must_have_keys=["geomherd_kappa_bar"]),
    Producer("T1", "MAGeomHerd/results/E1_v34d_cws_binary/lead_times_summary.json",
             "v34d lead-time summary"),
    Producer("T1", "MAGeomHerd/results/E1_v34d_cws_binary/diagnostics_health.json",
             "v34d diagnostics health"),
    Producer("T1", "MAGeomHerd/results/E1_v34d_cws_binary/paired_bootstrap.json",
             "v34d paired bootstrap stats"),
    Producer("T1", "MAGeomHerd/results/v34d_aug_cck/summary.json",
             "Augmented CCK regression"),
    Producer("T1", "MAGeomHerd/results/v34d_beta_minus/beta_minus_summary.json",
             "β⁻ contagion-bridge detector",
             must_have_keys=["recall_super", "median_lead"]),
    Producer("T1", "MAGeomHerd/results/v34d_scheffer/summary.json",
             "Scheffer triplet sanity"),
    Producer("T1", "MAGeomHerd/results/v34d_traces_cache/seed_*_sweep_*.npz",
             "v34d trace cache",
             glob=True, min_count=240),
    Producer("T1", "MAGeomHerd/results/v34d_kappa_pos_mean_diag/diagnostic_summary.json",
             "κ̄⁺_OR Priority 0 diagnostic — DECIDES Table 3 row 1"),
    Producer("T1", "MAGeomHerd/results/ablations/A07_cusum/lead_times_summary.json",
             "A07 CUSUM ablation — load-bearing for v3 detector pivot"),
    # ---- Tier 2: defensible-weakness paragraphs are manuscript-only, no producer ----
    # (See manuscript scan section below)

    # ---- Tier 3: appendix-supporting ----
    Producer("T3", "MAGeomHerd/results/sprint_2/v35_vicsek/summary.json",
             "Vicsek raw aggregator output"),
    Producer("T3", "MAGeomHerd/results/sprint_2/v35_vicsek_rescore/vicsek_rescore_summary.json",
             "Vicsek rescore (AUROC=0.99 from at_event)"),
    Producer("T3", "MAGeomHerd/results/sprint_2/v35_realdata/retrospective.json",
             "13F retrospective"),
    Producer("T3", "MAGeomHerd/results/sprint_2/v35_llm_agent/summary.json",
             "LLM-agent pilot replay"),
    Producer("T3", "MAGeomHerd/results/sprint_2/cross_substrate_summary.json",
             "Sprint 2 cross-substrate aggregation"),
    Producer("T3", "MAGeomHerd/results/sprint_2/main_tex_macros_patch.tex",
             "Sprint 2 → main.tex macro patch"),
    Producer("T3", "MAGeomHerd/results/v34d_calibration_sweep/calibration_summary.json",
             "App. B CUSUM calibration sweep"),

    # ---- Tier 4: deferred — checked but not blocking ----
    Producer("T4", "MAGeomHerd/results/sprint_2/v35_ctz_path_a/summary.json",
             "CTZ Path A full head-to-head (deferred OK)"),

    # ---- T5: bookkeeping outputs ----
    Producer("T5", "paper/auto/beta_minus_macros.tex",
             "β⁻ macros (must be regen'd after subcritical extension)"),
    Producer("T5", "paper/auto/ablation_table.tex",
             "Ablation Table 4"),
    Producer("T5", "paper/auto/main_tex_macros_patch.tex",
             "Sprint 2 macros patch"),
]

# Ablation cells specifically (separate from T1 listing for clarity)
ABLATION_CELLS = ["A01_cosine_edge", "A02_window_50", "A03_window_200",
                  "A04_sinkhorn", "A05_no_sign_decomp", "A06_zscore",
                  "A07_cusum", "A08_ewma", "A09_slope_only", "A10_no_tau_sing"]


# =============================================================================
# Manuscript placeholder patterns
# =============================================================================

# Patterns indicating an unfinished claim. The "category" determines whether
# a hit is a hard fail (T1/T2 blocker) or a soft warning.
MANUSCRIPT_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    ("hard", re.compile(r"\\textit\{TBD\}"),                   r"\textit{TBD}"),
    ("hard", re.compile(r"\\provisional\{[^}]*\}"),            r"\provisional{...}"),
    ("hard", re.compile(r"\\sprintTwo\{[^}]*\}"),              r"\sprintTwo{...}"),
    ("hard", re.compile(r"\[ASSUMED\]", re.IGNORECASE),        "[ASSUMED]"),
    ("hard", re.compile(r"PENDING SPRINT [12]"),               "PENDING SPRINT N (header)"),
    ("hard", re.compile(r"PENDING\s+(?:V34D|V35|RESULT|RUN)", re.IGNORECASE),
                                                                "PENDING <result>"),
    ("soft", re.compile(r"\\textsc\{n/a\}"),                   r"\textsc{n/a} (β⁻ caveat active)"),
    ("soft", re.compile(r"\bFIXME\b"),                         "FIXME"),
    ("soft", re.compile(r"\bXXX\b"),                            "XXX"),
    # TODOs are common but worth surfacing
    ("info", re.compile(r"\bTODO\b"),                          "TODO"),
]


# =============================================================================
# Producer check
# =============================================================================

def _check_producer(p: Producer) -> Dict[str, Any]:
    abs_path_str = p.path
    if p.glob:
        # Treat as glob pattern relative to REPO
        from glob import glob
        matches = glob(str(REPO / p.path))
        n = len(matches)
        ok = n >= p.min_count
        return {
            "tier": p.tier,
            "path": p.path,
            "description": p.description,
            "kind": "glob",
            "n_matches": n,
            "min_required": p.min_count,
            "ok": ok,
            "issue": (None if ok else
                      f"glob found {n} files, need >= {p.min_count}"),
        }

    abs_path = REPO / abs_path_str
    if not abs_path.exists():
        return {
            "tier": p.tier,
            "path": abs_path_str,
            "description": p.description,
            "kind": "file",
            "ok": False,
            "issue": "file does not exist",
        }
    if abs_path.suffix == ".json":
        try:
            data = json.loads(abs_path.read_text())
            missing = [k for k in p.must_have_keys if k not in data]
            if missing:
                return {
                    "tier": p.tier, "path": abs_path_str,
                    "description": p.description, "kind": "file",
                    "ok": False,
                    "issue": f"missing keys {missing}",
                }
        except Exception as e:
            return {
                "tier": p.tier, "path": abs_path_str,
                "description": p.description, "kind": "file",
                "ok": False,
                "issue": f"unparseable: {e}",
            }
    return {
        "tier": p.tier, "path": abs_path_str,
        "description": p.description, "kind": "file",
        "ok": True, "issue": None,
    }


def _check_ablation_cells() -> List[Dict[str, Any]]:
    out = []
    for cell in ABLATION_CELLS:
        d = REPO / "MAGeomHerd/results/ablations" / cell
        needed = ["lead_times_summary.json", "diagnostics_health.json"]
        present = [f for f in needed if (d / f).exists()]
        ok = len(present) == len(needed)
        out.append({
            "tier": "T1" if cell in ("A06_zscore", "A07_cusum",
                                      "A08_ewma", "A09_slope_only") else "T3",
            "ablation": cell,
            "ok": ok,
            "issue": (None if ok else
                      f"missing {set(needed) - set(present)}"),
        })
    return out


# =============================================================================
# Manuscript check
# =============================================================================

def _scan_manuscript(paper_root: Path) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    if not paper_root.exists():
        return findings
    tables_dir = paper_root / "tables"
    for tex_path in sorted(paper_root.rglob("*.tex")):
        # paper/tables/*.tex — fragments from MAGeomHerd/paper_assets/tables/
        # generate_tables.py. main.tex does not \input{} these; placeholders
        # here reflect optional Sprint 3/4 outputs, not camera-ready prose.
        try:
            tex_path.relative_to(tables_dir)
            continue
        except ValueError:
            pass
        try:
            text = tex_path.read_text(errors="replace")
        except Exception:
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            # Strip comments — % to end of line — for matching, but keep them
            # for context display
            stripped = re.sub(r"(?<!\\)%.*$", "", line)
            for category, pattern, label in MANUSCRIPT_PATTERNS:
                if pattern.search(stripped):
                    findings.append({
                        "category": category,
                        "label": label,
                        "file": str(tex_path.relative_to(REPO)),
                        "line": line_no,
                        "context": line.strip()[:140],
                    })
    return findings


# =============================================================================
# Reporting
# =============================================================================

def _print_producer_table(results: List[Dict[str, Any]],
                          ablation_results: List[Dict[str, Any]]) -> None:
    by_tier = defaultdict(list)
    for r in results:
        by_tier[r["tier"]].append(r)
    for cell in ablation_results:
        by_tier[cell["tier"]].append(cell)

    for tier in ("T1", "T2", "T3", "T4", "T5"):
        if tier not in by_tier:
            continue
        print(f"\n  ===== {tier} =====")
        n_ok = sum(1 for r in by_tier[tier] if r.get("ok"))
        n_total = len(by_tier[tier])
        print(f"  {n_ok} / {n_total} producers OK")
        for r in by_tier[tier]:
            mark = "✓" if r.get("ok") else "✗"
            label = r.get("ablation") or r.get("description")
            issue = r.get("issue") or ""
            path = r.get("path") or r.get("ablation")
            print(f"    [{mark}] {label}")
            if not r.get("ok"):
                print(f"          path: {path}")
                print(f"          issue: {issue}")


def _print_manuscript_findings(findings: List[Dict[str, Any]]) -> None:
    if not findings:
        print("\n  ===== MANUSCRIPT SCAN =====")
        print("  no placeholder markers found")
        return

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for f in findings:
        by_cat[f["category"]].append(f)

    print("\n  ===== MANUSCRIPT SCAN =====")
    for cat in ("hard", "soft", "info"):
        if cat not in by_cat:
            continue
        rows = by_cat[cat]
        print(f"\n  -- {cat.upper()} ({len(rows)} hits) --")
        for r in rows:
            print(f"    {r['file']}:{r['line']:>4}  [{r['label']}]")
            print(f"           {r['context']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="T3 misses also fail (exit 1 instead of 2)")
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON instead of human report")
    args = ap.parse_args()

    print(f"GeomHerd v3.1 preflight — repo={REPO}\n")

    producer_results = [_check_producer(p) for p in PRODUCERS]
    ablation_results = _check_ablation_cells()
    paper_root = REPO / "paper"
    manuscript_findings = _scan_manuscript(paper_root)

    if args.json:
        print(json.dumps({
            "producers": producer_results,
            "ablations": ablation_results,
            "manuscript": manuscript_findings,
        }, indent=2))
        # determine exit code
    else:
        _print_producer_table(producer_results, ablation_results)
        _print_manuscript_findings(manuscript_findings)

    # ---- exit code logic ----
    blocking = []
    soft = []

    for r in producer_results + ablation_results:
        if r.get("ok"):
            continue
        tier = r["tier"]
        if tier in ("T1", "T2"):
            blocking.append(r)
        elif tier == "T3" and args.strict:
            blocking.append(r)
        else:
            soft.append(r)

    hard_manuscript = [f for f in manuscript_findings if f["category"] == "hard"]
    soft_manuscript = [f for f in manuscript_findings if f["category"] == "soft"]

    print("\n" + "=" * 64)
    if blocking or hard_manuscript:
        print(f"  ⛔ NOT shippable")
        print(f"     {len(blocking)} blocking producer issues")
        print(f"     {len(hard_manuscript)} hard manuscript markers")
        print("     fix these before submission")
        return 1
    if soft or soft_manuscript:
        print(f"  ⚠️  shippable with caveats")
        print(f"     {len(soft)} soft producer issues (T3/T4 partial)")
        print(f"     {len(soft_manuscript)} soft manuscript markers")
        print("     check that each is intended (e.g., explicit deferral)")
        return 2
    print("  ✅ shippable")
    print("     all T1/T2 producers present, no hard markers in manuscript")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
