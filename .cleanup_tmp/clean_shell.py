"""Aggressive comment cleaner for shell scripts.

Rules:
  * keep shebang line
  * keep first contiguous top comment block as a brief file description
    (drop any subsequent paragraphs of that block beyond the first paragraph)
  * keep `# shellcheck ...` and `# shfmt ...` directives anywhere
  * drop all other whole-line `#` comments outside heredocs
  * leave inline `# ...` and parameter expansions ${var#x} alone (avoid
    accidentally truncating expressions that contain `#`)
  * collapse 3+ consecutive blank lines to 2
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


HEREDOC_RE = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")
DIRECTIVE_RE = re.compile(r"^\s*#\s*(shellcheck|shfmt|bash:|fmt:)", re.IGNORECASE)


def clean(src: str) -> str:
    lines = src.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    if n > 0 and lines[0].startswith("#!"):
        out.append(lines[0])
        i = 1

    top_block: list[str] = []
    while i < n:
        s = lines[i]
        if s.strip() == "":
            break
        if not s.lstrip().startswith("#"):
            break
        top_block.append(s)
        i += 1
    if top_block:
        kept_top: list[str] = []
        for ln in top_block:
            if ln.strip() == "#":
                break
            kept_top.append(ln)
            if len(kept_top) >= 3:
                break
        out.extend(kept_top)

    in_heredoc: str | None = None
    while i < n:
        s = lines[i]
        if in_heredoc is not None:
            out.append(s)
            if s.strip() == in_heredoc or s.strip() == in_heredoc + ";":
                in_heredoc = None
            i += 1
            continue

        m = HEREDOC_RE.search(s)
        if m:
            out.append(s)
            in_heredoc = m.group(1)
            i += 1
            continue

        stripped = s.lstrip()
        if stripped.startswith("#") and not stripped.startswith("#!"):
            if DIRECTIVE_RE.match(s):
                out.append(s)
            i += 1
            continue

        out.append(s)
        i += 1

    cleaned: list[str] = []
    blank = 0
    for ln in out:
        ln_r = ln.rstrip()
        if ln_r == "":
            blank += 1
            if blank <= 2:
                cleaned.append("")
        else:
            blank = 0
            cleaned.append(ln_r)
    while cleaned and cleaned[-1] == "":
        cleaned.pop()
    cleaned.append("")
    return "\n".join(cleaned)


def main() -> int:
    files = [Path(p) for p in sys.argv[1:]]
    changed = 0
    total_b = total_a = 0
    for f in files:
        try:
            original = f.read_text(encoding="utf-8")
        except Exception as e:
            print(f"SKIP {f}: {e}", file=sys.stderr)
            continue
        cleaned = clean(original)
        total_b += len(original)
        total_a += len(cleaned)
        if cleaned != original:
            f.write_text(cleaned, encoding="utf-8")
            changed += 1
            print(f"OK {f}  Δ={len(cleaned) - len(original):+d} bytes")
    print(f"\n=== summary: {changed}/{len(files)} files changed; "
          f"size {total_b} -> {total_a} ({total_a - total_b:+d}) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
