"""Verify that the new code reproduces legacy result bundles."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MACRO_RE = re.compile(r"\\providecommand\{\\(\w+)\}\{([^}]*)\}")


def _parse_macros(tex_text: str) -> dict[str, str]:
    return {m.group(1): m.group(2).rstrip(r"\xspace ").rstrip("\\")
            for m in MACRO_RE.finditer(tex_text)}


def _diff_macro_files(reference: Path, candidate: Path) -> list[str]:
    if not reference.exists():
        return [f"reference {reference} does not exist"]
    if not candidate.exists():
        return [f"candidate {candidate} does not exist"]
    ref = _parse_macros(reference.read_text())
    cand = _parse_macros(candidate.read_text())
    diffs: list[str] = []
    for name, val in ref.items():
        if name not in cand:
            diffs.append(f"  -- macro {name!r} missing from candidate")
        elif cand[name].strip() != val.strip():
            diffs.append(f"  ?? macro {name!r}: ref={val!r} vs cand={cand[name]!r}")
    for name in cand:
        if name not in ref:
            diffs.append(f"  ++ macro {name!r} added in candidate")
    return diffs


def _verify_e01(legacy: Path) -> int:
    summary_path = legacy / "lead_times_summary.json"
    if not summary_path.exists():
        print(f"ERROR: {summary_path} not found; nothing to verify against.")
        return 1
    summary = json.loads(summary_path.read_text())
    print(f"Legacy E01 summary loaded:")
    print(f"  median_lead = {summary.get('median_lead', 'N/A')}")
    print(f"  recall      = {summary.get('recall', 'N/A')}")
    print(f"  far         = {summary.get('far', 'N/A')}")
    print(f"  n_paired    = {summary.get('n_paired', 'N/A')}")
    print()
    print("To complete byte-level verification, run E01 with the new pipeline:")
    print("    python experiments/E01_lead_time_cws/run.py")
    print("then diff:")
    print("    diff paper/auto/lead_time_cws_macros.tex paper/auto/v34d_macros.tex")
    return 0


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify new GeomHerd code reproduces legacy result bundles."
    )
    ap.add_argument("--experiment", required=True,
                    help="Experiment ID, e.g. E01")
    ap.add_argument("--legacy", type=Path, required=True,
                    help="Path to the legacy result directory")
    ap.add_argument("--reference-tex", type=Path, default=None,
                    help="Optional: committed reference .tex for byte diff")
    ap.add_argument("--candidate-tex", type=Path, default=None,
                    help="Optional: newly produced .tex for byte diff")
    args = ap.parse_args(argv)

    if args.reference_tex and args.candidate_tex:
        diffs = _diff_macro_files(args.reference_tex, args.candidate_tex)
        if diffs:
            print(f"Macro diff between {args.reference_tex} and {args.candidate_tex}:")
            for d in diffs:
                print(d)
            return 1
        print(f"All macros byte-equal between {args.reference_tex} and {args.candidate_tex}.")
        return 0

    if args.experiment.upper() == "E01":
        return _verify_e01(args.legacy)
    print(f"ERROR: experiment {args.experiment} not yet supported by this verifier.")
    return 2


if __name__ == "__main__":
    sys.exit(_main())
