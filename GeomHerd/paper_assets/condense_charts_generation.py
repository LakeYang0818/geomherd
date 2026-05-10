#!/usr/bin/env python3
"""Write condensed_charts_generation.txt — all active figure-generation Python in one file."""
from __future__ import annotations

from pathlib import Path


def _emit(paths: list[Path], repo: Path, out: Path, header: list[str]) -> None:
    lines: list[str] = [*header, ""]
    first = True
    for fp in paths:
        rel = fp.relative_to(repo).as_posix()
        body = fp.read_text(encoding="utf-8")
        if not first:
            lines.append(f"next filepath {rel}")
            lines.append("=" * 80)
            lines.append("")
        first = False
        lines.append(f"filepath {rel}")
        lines.append("file code")
        lines.append(body.rstrip("\n"))
        lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    driver = repo / "GeomHerd" / "paper_assets" / "generate_all_assets.py"
    fig_dir = repo / "GeomHerd" / "paper_assets" / "figures"
    bridge = repo / "scripts" / "bridge_data_for_figures.py"

    fig_scripts = sorted(fig_dir.glob("*.py"))

    paths: list[Path] = [driver]
    if bridge.is_file():
        paths.append(bridge)
    paths.extend(fig_scripts)

    header = [
        "# condensed_charts_generation.txt",
        "# Master driver + figure scripts under GeomHerd/paper_assets/figures/",
        "# + GeomHerd/paper_assets/figures/bridge_data_for_figures.py (data prep for some figures).",
        "# Excludes: archive/figures_legacy/ (legacy D-series drivers).",
        "# Format: filepath → file body → blank line → 'next' marker.",
    ]
    out = repo / "condensed_charts_generation.txt"
    _emit(paths, repo, out, header)
    print(f"Wrote {out} ({len(paths)} files)")


if __name__ == "__main__":
    main()
