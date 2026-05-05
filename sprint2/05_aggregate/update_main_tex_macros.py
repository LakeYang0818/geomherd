"""
Idempotent in-place updater for the macro block in `paper/main.tex`.

Sprint 2 closure step 3 of 3. Consumes:

    MAGeomHerd/results/sprint_2/cross_substrate_summary.json

and rewrites individually-named `\\newcommand{\\NAME}{value}` lines so the
manuscript's number sheet matches realized Sprint 2 outputs:

    Vicsek (G4):
        \\VicsekAUROC,   \\VicsekAUROClo,   \\VicsekAUROChi
    CTZ Path A (Sprint 2 / A) — appended only:
        \\CTZDeltaSrinivasan, …CIlo, …CIhi, \\CTZNpaired
    LLM-agent (Sprint 2 / B) — appended only:
        \\LLMDeltaSrinivasan, …CIlo, …CIhi, \\LLMNpaired

Existing macros are rewritten in place by name match (regex on
`\\newcommand{\\NAME}{ ... }`). New macros (CTZ_*, LLM_*) are written into
a bounded sentinel block so re-runs replace exactly the prior block:

    % BEGIN SPRINT_2_REALIZED_MACROS
    ...
    % END   SPRINT_2_REALIZED_MACROS

The script is fully idempotent. It never touches prose, never reorders
existing macros, and never invents numbers — missing realized values
leave existing assumed values in place and emit a "pending" comment.

Usage
-----
    python sprint2/05_aggregate/update_main_tex_macros.py \\
        --main-tex paper/main.tex \\
        --summary MAGeomHerd/results/sprint_2/cross_substrate_summary.json

Vicsek AUROC values prefer ``v35_vicsek_rescore/vicsek_rescore_summary.json``
(headline ``at_event`` rule, same as ``paper/auto/vicsek_rescore_macros.tex``)
when present; otherwise falls back to raw ``Vicsek_v35`` in the summary JSON.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _load_vicsek_rescore_public(sprint2_dir: Path) -> Optional[Dict[str, Any]]:
    """Duplicate of ``E1b_cross_substrate._load_vicsek_rescore_public`` (numeric dir name)."""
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


SENTINEL_BEGIN = "% BEGIN SPRINT_2_REALIZED_MACROS"
SENTINEL_END = "% END   SPRINT_2_REALIZED_MACROS"


# =============================================================================
# Macro-line rewrite primitives
# =============================================================================


def _macro_pattern(name: str) -> re.Pattern:
    """Match \\newcommand, \\renewcommand, or \\providecommand for \\NAME.

    Argument body may contain one level of nested braces (e.g. ``\\textit{n/a}``).
    """
    return re.compile(
        r"(?:\\providecommand|\\newcommand|\\renewcommand)\{\\"
        + re.escape(name)
        + r"\}\{(?:[^{}]|\{[^}]*\})*\}"
    )


def _replace_macro(text: str, name: str, value: str) -> Tuple[str, bool]:
    """Replace a single named macro. Returns (new_text, replaced).

    A lambda replacement is used so backslashes in the LaTeX line
    (e.g. ``\\renewcommand``) are not interpreted by `re.sub`'s
    backreference template parser.
    """
    pat = _macro_pattern(name)
    new_line = f"\\renewcommand{{\\{name}}}{{{value}}}"
    text2, n = pat.subn(lambda _m, _r=new_line: _r, text, count=1)
    return text2, bool(n)


# =============================================================================
# Sentinel block management for new (CTZ/LLM) macros
# =============================================================================


def _strip_existing_block(text: str) -> str:
    """Remove the bounded SPRINT_2_REALIZED_MACROS block (and its bracketing
    whitespace) so re-insertion is strictly byte-idempotent across re-runs.

    Matches: an optional leading newline, the begin sentinel, any content
    up through the end sentinel, plus any trailing whitespace lines. The
    region collapses to a single ``\\n`` so the next insertion produces
    the same byte-string regardless of run count.
    """
    pat = re.compile(
        r"\n?" + re.escape(SENTINEL_BEGIN)
        + r".*?" + re.escape(SENTINEL_END) + r"\n*",
        re.DOTALL,
    )
    return pat.sub("\n", text)


def _find_macro_block_end_anchor(text: str) -> int:
    """Locate the offset just before \\title{...} so we splice above it."""
    m = re.search(r"^\\title\{", text, flags=re.MULTILINE)
    if m is None:
        # Fallback: end of the documented number-sheet region.
        m = re.search(
            r"^=======================================================+\n"
            r"^\\title\{",
            text, flags=re.MULTILINE,
        )
    if m is None:
        # Last resort: append at end of document preamble before \\begin{document}
        m = re.search(r"^\\begin\{document\}", text, flags=re.MULTILINE)
    if m is None:
        raise RuntimeError("Could not locate \\title{ or \\begin{document} "
                           "in main.tex; cannot place Sprint 2 macros safely.")
    return m.start()


def _build_sentinel_block(ctz: Optional[Dict], llm: Optional[Dict]) -> str:
    """Build the bounded `% BEGIN ... %` LaTeX block.

    The block contains no timestamp and no path-dependent metadata, so
    re-running the updater on the same `cross_substrate_summary.json`
    produces a byte-identical main.tex. Provenance is captured in the
    master `run.json` log instead.
    """
    lines = [
        SENTINEL_BEGIN,
    ]
    # CTZ
    if ctz and ctz.get("median") is not None:
        lines += [
            f"\\newcommand{{\\CTZDeltaSrinivasan}}"
            f"{{{ctz['median']:.0f}}}",
            f"\\newcommand{{\\CTZDeltaSrinivasanCIlo}}"
            f"{{{ctz.get('ci_lower', 0):.0f}}}",
            f"\\newcommand{{\\CTZDeltaSrinivasanCIhi}}"
            f"{{{ctz.get('ci_upper', 0):.0f}}}",
            f"\\newcommand{{\\CTZNpaired}}"
            f"{{{ctz.get('n_paired', 0)}}}",
        ]

    # LLM
    if llm and llm.get("median") is not None:
        lines += [
            f"\\newcommand{{\\LLMDeltaSrinivasan}}"
            f"{{{llm['median']:.0f}}}",
            f"\\newcommand{{\\LLMDeltaSrinivasanCIlo}}"
            f"{{{llm.get('ci_lower', 0):.0f}}}",
            f"\\newcommand{{\\LLMDeltaSrinivasanCIhi}}"
            f"{{{llm.get('ci_upper', 0):.0f}}}",
            f"\\newcommand{{\\LLMNpaired}}"
            f"{{{llm.get('n_paired', 0)}}}",
        ]

    lines.append(SENTINEL_END)
    return "\n".join(lines) + "\n"


# =============================================================================
# Driver
# =============================================================================


def update_main_tex(main_tex_path: Path, summary_json_path: Path,
                    dry_run: bool = False) -> Dict:
    if not main_tex_path.exists():
        raise FileNotFoundError(f"main.tex not found at {main_tex_path}")
    if not summary_json_path.exists():
        raise FileNotFoundError(
            f"cross_substrate_summary.json not found at {summary_json_path}. "
            "Run E1b_cross_substrate.py first."
        )

    summary = json.loads(summary_json_path.read_text())
    cs = summary.get("cross_substrate") or {}
    ctz_d = ((cs.get("CTZ_v35_path_a") or {}).get("headline_delta") or {})
    llm_d = ((cs.get("LLM_agent_v35") or {}).get("headline_delta") or {})
    vicsek = cs.get("Vicsek_v35") or {}

    sprint2_dir = summary_json_path.parent
    vrs = _load_vicsek_rescore_public(sprint2_dir)

    text = main_tex_path.read_text()
    report: Dict = {
        "main_tex": str(main_tex_path),
        "summary_json": str(summary_json_path),
        "macros_rewritten": [],
        "macros_skipped_pending": [],
        "sentinel_block_applied": False,
        "dry_run": dry_run,
    }

    # --- Vicsek: rewrite existing assumed macros -----------------------
    if vrs is not None:
        a = vrs["headline_auroc"]
        ci = vrs["headline_auroc_ci"]
        triples = [
            ("VicsekAUROC",   f"{a:.2f}"),
            ("VicsekAUROClo", f"{ci[0]:.2f}"),
            ("VicsekAUROChi", f"{ci[1]:.2f}"),
        ]
        for name, value in triples:
            text, replaced = _replace_macro(text, name, value)
            if replaced:
                report["macros_rewritten"].append(name)
            else:
                report["macros_skipped_pending"].append(
                    f"{name} (no existing definition matched)"
                )
    elif vicsek and vicsek.get("auroc") is not None:
        a = vicsek["auroc"]
        ci = vicsek.get("auroc_ci") or [None, None]
        triples = [
            ("VicsekAUROC",   f"{a:.2f}"),
            ("VicsekAUROClo", f"{ci[0]:.2f}" if ci[0] is not None else None),
            ("VicsekAUROChi", f"{ci[1]:.2f}" if ci[1] is not None else None),
        ]
        for name, value in triples:
            if value is None:
                report["macros_skipped_pending"].append(name)
                continue
            text, replaced = _replace_macro(text, name, value)
            if replaced:
                report["macros_rewritten"].append(name)
            else:
                report["macros_skipped_pending"].append(
                    f"{name} (no existing definition matched)"
                )
    else:
        report["macros_skipped_pending"] += [
            "VicsekAUROC", "VicsekAUROClo", "VicsekAUROChi"
        ]

    # --- CTZ + LLM: bounded sentinel block ----------------------------
    text = _strip_existing_block(text)
    block = _build_sentinel_block(ctz_d if ctz_d else None,
                                  llm_d if llm_d else None)
    anchor = _find_macro_block_end_anchor(text)
    text = text[:anchor] + block + "\n" + text[anchor:]
    report["sentinel_block_applied"] = True

    if not dry_run:
        main_tex_path.write_text(text)

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-tex", type=Path, required=True,
                    help="Path to paper/main.tex (rewritten in place).")
    ap.add_argument("--summary", type=Path,
                    default=Path("MAGeomHerd/results/sprint_2/"
                                 "cross_substrate_summary.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    report = update_main_tex(args.main_tex, args.summary, dry_run=args.dry_run)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
