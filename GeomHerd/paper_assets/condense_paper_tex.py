#!/usr/bin/env python3
"""Regenerate condensed_paper_tables_all.txt and condensed_paper_tex_all.txt from disk."""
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
    paper = repo / "paper"
    auto_dir = paper / "auto"
    tables_dir = paper / "tables"
    tex_dir = paper / "tex"
    closing_dir = paper / "closing"

    auto_tex = sorted(
        p for p in auto_dir.glob("*.tex") if p.suffix == ".tex" and not p.name.endswith(".bak")
    )
    tables_tex = sorted(tables_dir.glob("*.tex"))

    tex_preferred = [
        "abstract.tex",
        "introduction.tex",
        "method.tex",
        "empirical-study.tex",
        "related-work-short.tex",
        "related-work.tex",
        "conclusion.tex",
        "appendix.tex",
    ]
    tex_by_name = {p.name: p for p in tex_dir.glob("*.tex")}
    tex_paths: list[Path] = []
    for name in tex_preferred:
        if name in tex_by_name:
            tex_paths.append(tex_by_name.pop(name))
    for p in sorted(tex_by_name.values()):
        tex_paths.append(p)

    closing_tex = sorted(closing_dir.glob("*.tex")) if closing_dir.is_dir() else []

    tables_header = [
        "# condensed_paper_tables_all.txt",
        "# All .tex under paper/tables/** and paper/auto/**",
        "# Format: filepath → file body → blank line → 'next' marker.",
    ]
    _emit(auto_tex + tables_tex, repo, repo / "condensed_paper_tables_all.txt", tables_header)

    full_paths: list[Path] = [
        *auto_tex,
        *closing_tex,
        paper / "main.tex",
        paper / "neurips_2026.sty",
        *tables_tex,
        *tex_paths,
    ]
    full_header = [
        "# condensed_paper_tex_all.txt",
        "# paper/main.tex, paper/neurips_2026.sty, paper/tex/**.tex, paper/auto/**.tex, "
        "paper/tables/**.tex, paper/closing/**.tex",
        "# Excludes: paper/docs/**",
        "# Format: filepath → file body → blank line → 'next' marker.",
    ]
    _emit(full_paths, repo, repo / "condensed_paper_tex_all.txt", full_header)

    print(f"Wrote {repo / 'condensed_paper_tables_all.txt'} ({len(auto_tex) + len(tables_tex)} files)")
    print(f"Wrote {repo / 'condensed_paper_tex_all.txt'} ({len(full_paths)} files)")


if __name__ == "__main__":
    main()
