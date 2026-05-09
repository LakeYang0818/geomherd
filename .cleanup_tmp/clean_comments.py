"""One-shot aggressive comment cleaner for Python files.

Removes # comments (preserving shebang, encoding, noqa, type:ignore, ruff/mypy/etc. pragmas).
Trims multi-paragraph module-top docstring to its first paragraph (brief file description).
Leaves function/class/method docstrings untouched.
Collapses 3+ consecutive blank lines to 2 and strips trailing whitespace.
"""
from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

DIRECTIVE_KEYWORDS = (
    "noqa", "type:", "type :", "pragma:", "pylint:", "mypy:", "ruff:",
    "isort:", "fmt:", "flake8:", "nosec", "yapf:", "coverage:", "black:",
)
ENCODING_RE = re.compile(r"coding[:=]\s*([-\w.]+)")


def is_special_comment(text: str, lineno: int) -> bool:
    if text.startswith("#!") and lineno <= 2:
        return True
    if lineno <= 2 and ENCODING_RE.search(text):
        return True
    body = text.lstrip("#").lstrip().lower()
    for kw in DIRECTIVE_KEYWORDS:
        if body.startswith(kw):
            return True
    return False


def remove_pound_comments(src: str) -> str:
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenizeError, IndentationError, SyntaxError):
        return src

    lines = src.splitlines(keepends=True)
    comments = [t for t in tokens if t.type == tokenize.COMMENT]
    comments.sort(key=lambda t: (t.start[0], t.start[1]), reverse=True)

    for tok in comments:
        text = tok.string
        line_no, col = tok.start
        if is_special_comment(text, line_no):
            continue
        if line_no - 1 >= len(lines):
            continue
        line = lines[line_no - 1]
        before = line[:col]
        if before.strip() == "":
            del lines[line_no - 1]
        else:
            new_line = before.rstrip()
            nl = "\n" if line.endswith("\n") else ""
            lines[line_no - 1] = new_line + nl

    return "".join(lines)


def trim_module_docstring(src: str) -> str:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    if not tree.body:
        return src
    first = tree.body[0]
    if not (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return src
    docstring = first.value.value
    paragraphs = re.split(r"\n\s*\n", docstring.strip())
    if len(paragraphs) <= 1 and len(docstring.strip().splitlines()) <= 4:
        return src
    new_doc = paragraphs[0].strip()
    new_doc = re.sub(r"\s+", " ", new_doc)
    if len(new_doc) > 240:
        m = re.match(r"(.+?[\.!?])\s", new_doc)
        if m:
            new_doc = m.group(1)
        else:
            new_doc = new_doc[:240].rsplit(" ", 1)[0] + "…"

    start_line = first.lineno
    end_line = first.end_lineno or first.lineno
    lines = src.splitlines(keepends=True)
    original_block = "".join(lines[start_line - 1: end_line])
    if '"""' in original_block:
        quote = '"""'
    elif "'''" in original_block:
        quote = "'''"
    else:
        quote = '"""'
    new_block = f"{quote}{new_doc}{quote}\n"
    new_src = "".join(lines[: start_line - 1]) + new_block + "".join(lines[end_line:])
    return new_src


def collapse_blank_and_strip(src: str) -> str:
    lines = src.splitlines(keepends=False)
    out: list[str] = []
    blank = 0
    for ln in lines:
        stripped = ln.rstrip()
        if stripped == "":
            blank += 1
            if blank <= 2:
                out.append("")
        else:
            blank = 0
            out.append(stripped)
    while out and out[-1] == "":
        out.pop()
    out.append("")
    return "\n".join(out)


def clean(src: str) -> str:
    src = remove_pound_comments(src)
    src = trim_module_docstring(src)
    src = collapse_blank_and_strip(src)
    return src


def process(path: Path, dry: bool = False) -> tuple[bool, int, int]:
    original = path.read_text(encoding="utf-8")
    cleaned = clean(original)
    try:
        ast.parse(cleaned)
    except SyntaxError as e:
        print(f"SKIP (broken AST after clean): {path}: {e}", file=sys.stderr)
        return False, len(original), len(original)
    if cleaned == original:
        return False, len(original), len(cleaned)
    if not dry:
        path.write_text(cleaned, encoding="utf-8")
    return True, len(original), len(cleaned)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    changed = 0
    total_before = 0
    total_after = 0
    for f in args.files:
        try:
            ch, before, after = process(f, dry=args.dry)
        except Exception as e:
            print(f"ERROR on {f}: {e}", file=sys.stderr)
            continue
        total_before += before
        total_after += after
        if ch:
            changed += 1
            delta = after - before
            print(f"{'DRY' if args.dry else 'OK'} {f}  Δ={delta:+d} bytes")
    print(f"\n=== summary: {changed}/{len(args.files)} files changed; "
          f"size {total_before} -> {total_after} ({total_after - total_before:+d}) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
