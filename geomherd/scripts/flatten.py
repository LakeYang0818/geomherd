
#!/usr/bin/env python3
r"""Flatten a multi-file LaTeX document into ONE self-contained .tex by
recursively inlining every ``\input{...}``.

AAAI requires the uploaded paper to be a single .tex file with no ``\input``
except the ``.bib`` (handled by ``\bibliography``). This turns the arxiv-style
multi-file working tree into that single file.

Assumptions (true for this repo): each ``\input{...}`` sits on its own line and
uses braces; ``\bibliography`` is left untouched. Commented-out inputs
(``% \input{...}``) are ignored.

Usage:
    python tools/flatten.py main.tex build/geomherd_main.tex
"""
import re
import sys
from pathlib import Path

INPUT_RE = re.compile(r"(?<!\\)\\input\s*\{([^}]+)\}")


def strip_comment(line: str) -> str:
    """Drop an unescaped ``% ...`` tail (keep ``\\%``)."""
    out, esc = [], False
    for ch in line:
        if ch == "%" and not esc:
            break
        out.append(ch)
        esc = (ch == "\\") and not esc
    return "".join(out)


def resolve(root: Path, name: str) -> Path:
    p = root / name
    if p.suffix != ".tex" and not p.exists():
        cand = root / (name + ".tex")
        if cand.exists():
            return cand
    if p.suffix == "" :
        cand = root / (name + ".tex")
        if cand.exists():
            return cand
    return p


def inline(path: Path, root: Path, seen: frozenset) -> str:
    path = path.resolve()
    if path in seen:
        raise RuntimeError(f"cyclic \\input at {path}")
    seen = seen | {path}
    pieces = []
    for raw in path.read_text().splitlines(keepends=True):
        m = INPUT_RE.search(strip_comment(raw))
        if m:
            target = resolve(root, m.group(1))
            if not target.exists():
                raise FileNotFoundError(f"\\input target not found: {target}")
            pieces.append(f"% >>> begin {target.name}\n")
            chunk = inline(target, root, seen)
            pieces.append(chunk if chunk.endswith("\n") else chunk + "\n")
            pieces.append(f"% <<< end {target.name}\n")
        else:
            pieces.append(raw)
    return "".join(pieces)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.parent.mkdir(parents=True, exist_ok=True)
    flat = inline(src, src.resolve().parent, frozenset())
    dst.write_text(flat)
    remaining = len(INPUT_RE.findall("".join(
        strip_comment(l) for l in flat.splitlines(keepends=True))))
    print(f"wrote {dst}  ({dst.stat().st_size} B); remaining \\input: {remaining}")
    if remaining:
        sys.exit("ERROR: some \\input remained un-inlined")


if __name__ == "__main__":
    main()



