#!/usr/bin/env python3
"""Scan paper/auto, paper/tables, and paper/tex for placeholder / TBD markers.

Does not inspect binary PNG/PDF. Run after regenerating tables:

  MPLBACKEND=Agg python MAGeomHerd/paper_assets/tables/generate_tables.py

(or generate_all_assets.py). Exit 1 if any forbidden pattern matches.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SCAN_ROOTS = [
    REPO / "paper" / "auto",
    REPO / "paper" / "tables",
    REPO / "paper" / "tex",
    REPO / "paper" / "main.tex",
]

FORBIDDEN = [
    (re.compile(r"\\textit\s*\{\s*TBD\s*\}", re.I), r"\textit{TBD}"),
    (re.compile(r"\bTBD\b"), "bare TBD"),
    (re.compile(r"\\sprintTwo\s*\{"), r"\sprintTwo{...}"),
    (re.compile(r"\[ASSUMED\]", re.I), "[ASSUMED]"),
    (re.compile(r"\\provisional\s*\{"), r"\provisional{...}"),
    (re.compile(r"\bFIXME\b"), "FIXME"),
    (re.compile(r"\bXXX\b"), "XXX"),
]

ALLOWLIST_SUBSTR = [
    # calibration grid uses literal "n/a" for infeasible cells (not a placeholder).
    "calibration_sweep_table.tex",
]


def scan_file(path: Path) -> list[tuple[int, str]]:
    hits = []
    rel = path.relative_to(REPO)
    if any(a in str(rel) for a in ALLOWLIST_SUBSTR):
        return hits
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return hits
    for i, line in enumerate(text.splitlines(), start=1):
        for rx, label in FORBIDDEN:
            if rx.search(line):
                hits.append((i, f"{label}: {line.strip()[:200]}"))
                break
    return hits


def main() -> int:
    files: list[Path] = []
    for root in SCAN_ROOTS:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.tex")))
    all_hits: list[tuple[Path, list[tuple[int, str]]]] = []
    for f in files:
        h = scan_file(f)
        if h:
            all_hits.append((f, h))

    if not all_hits:
        print("OK — no TBD / sprintTwo / ASSUMED / FIXME patterns in paper/auto, paper/tables, paper/tex, main.tex")
        print("(PNG figures are not scanned; regenerate via paper_assets if needed.)")
        return 0

    print("FOUND placeholder-like markers:\n")
    for f, hits in all_hits:
        print(f"  {f.relative_to(REPO)}")
        for ln, msg in hits:
            print(f"    L{ln}: {msg}")
        print()
    return 1


if __name__ == "__main__":
    sys.exit(main())
