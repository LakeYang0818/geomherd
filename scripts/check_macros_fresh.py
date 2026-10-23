#!/usr/bin/env python3
"""Refuse to build the paper when its macros are older than its results.

    python scripts/check_macros_fresh.py --auto auto --results results

Exit 0 only if every result file fingerprinted by emit_paper_macros.py still has
the same content. Run it from build.sh before pdflatex. The submitted PDF was
compiled from macros emitted before the corrected paired-set result was written;
this check would have stopped that build.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto", default="auto")
    ap.add_argument("--results", default=None,
                    help="defaults to the root recorded in auto/SOURCES.json")
    a = ap.parse_args(argv)
    src = Path(a.auto) / "SOURCES.json"
    if not src.exists():
        print(f"STALE: {src} missing; run scripts/emit_paper_macros.py first")
        return 1
    rec = json.loads(src.read_text())
    root = Path(a.results or rec.get("results_root", "results"))
    bad = []
    for rel, sha in rec["files"].items():
        p = root / rel
        now = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        if now != sha:
            bad.append((rel, sha, now))
    if bad:
        for rel, old, new in bad:
            print(f"STALE: {rel} changed since the macros were emitted "
                  f"({(old or 'absent')[:12]} -> {(new or 'absent')[:12]})")
        print("re-run scripts/emit_paper_macros.py before building the paper")
        return 1
    print(f"macros fresh: {len(rec['files'])} source files unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
