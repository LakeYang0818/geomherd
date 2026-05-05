#!/usr/bin/env python3
"""Patch paper/auto/precision_recall_lead_table.tex so the β_- row uses \\betaMinusAUROC."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


_RE_BETAMINUS_ROW = re.compile(
    r"^(?P<lead>\s*GeomHerd\s*\$?\\beta_?[-{}]*\$?[^\n&]*)"
    r"(?P<body>(?:\s*&\s*[^&\n]+){2,})"  # skip prec, recall, FAR cells
    r"(?P<auroc_amp>\s*&\s*)"
    r"(?P<auroc_cell>\\textit\{n/a\}|n/a|\\betaMinusAUROC[^&\n]*)"
    r"(?P<rest>\s*&[^\n]*)$",
    re.MULTILINE,
)


def patch_file(path: Path) -> bool:
    if not path.exists():
        print(f"  ERROR: {path} doesn't exist; nothing to patch", file=sys.stderr)
        return False
    src = path.read_text()

    m = _RE_BETAMINUS_ROW.search(src)
    if not m:
        print(f"  WARNING: couldn't find β_- row pattern in {path}")
        print(f"  ({path.name} has {len(src.splitlines())} lines; "
              f"check that it includes a 'GeomHerd $\\beta_-$' row)")
        return False

    if "\\betaMinusAUROC" in m.group("auroc_cell"):
        print(f"  already patched: {path}")
        return True

    new_row = (
        m.group("lead")
        + m.group("body")
        + m.group("auroc_amp")
        + r"\betaMinusAUROC{}"
        + m.group("rest")
    )
    new_src = src[: m.start()] + new_row + src[m.end():]
    path.write_text(new_src)
    print(f"  patched β_- AUROC cell in {path.name}")
    print(f"    before: ...{m.group(0).strip()}")
    print(f"    after : ...{new_row.strip()}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    target = repo / "paper" / "auto" / "precision_recall_lead_table.tex"
    ok = patch_file(target)
    if ok:
        print()
        print("  Ensure paper/main.tex inputs auto/beta_minus_extras.tex "
              "(see paper/docs/final_stage_gap_closure.md).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
