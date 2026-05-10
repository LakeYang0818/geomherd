"""Locate any LaTeX macro file lacking a provenance sidecar."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_placeholder_macros(paper_auto_dir: Path) -> list[Path]:
    if not paper_auto_dir.exists():
        return []
    missing: list[Path] = []
    for tex in paper_auto_dir.glob("*.tex"):
        if not tex.with_suffix(tex.suffix + ".provenance.json").exists():
            missing.append(tex)
    return missing


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify all paper/auto/*.tex have a provenance sidecar."
    )
    ap.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("paper/auto"),
        help="Directory containing the macro .tex files (default: paper/auto)",
    )
    args = ap.parse_args(argv)
    missing = find_placeholder_macros(args.path)
    if missing:
        print(f"Found {len(missing)} unprovenanced macro file(s):")
        for p in missing:
            print(f"  {p}")
        return 1
    print(f"All macro files in {args.path} have provenance sidecars.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
