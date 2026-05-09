"""Cross-check vulture candidates against actual repo references.

For every candidate (file:line type name (conf%)), grep all .py files for
the name (excluding the defining file). Only candidates with 0 external
references are reported as plausibly-dead. Skip dunder methods and
`forward` (PyTorch convention).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(".").resolve()
VULTURE_PATH = Path(".cleanup_tmp/vulture60_final.txt")

SKIP_NAMES = {
    "forward", "__init__", "__call__", "__repr__", "__str__", "__eq__",
    "__hash__", "__len__", "__getitem__", "__setitem__", "__iter__",
    "__enter__", "__exit__", "main", "run", "setUp", "tearDown",
}

CANDIDATE_RE = re.compile(
    r"^(?P<file>[^:]+):(?P<line>\d+):\s+unused\s+(?P<kind>\w+)\s+'(?P<name>[^']+)'\s+\((?P<conf>\d+)% confidence\)"
)

PY_FILES = [
    Path(p.strip()) for p in Path(".cleanup_tmp/py_files.txt").read_text().splitlines()
    if p.strip()
]


_FILE_CACHE: dict[Path, str] = {}


def _load(p: Path) -> str:
    if p not in _FILE_CACHE:
        try:
            _FILE_CACHE[p] = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            _FILE_CACHE[p] = ""
    return _FILE_CACHE[p]


def grep_repo(name: str) -> list[tuple[Path, int, str]]:
    pat = re.compile(rf"\b{re.escape(name)}\b")
    out: list[tuple[Path, int, str]] = []
    for p in PY_FILES:
        text = _load(p)
        if name not in text:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                out.append((p, i, line))
    return out


def is_definition_line(content: str, name: str) -> bool:
    return bool(re.match(rf"\s*(def|class|async\s+def)\s+{re.escape(name)}\b", content))


def main() -> int:
    cands = []
    for raw in VULTURE_PATH.read_text().splitlines():
        m = CANDIDATE_RE.match(raw)
        if not m:
            continue
        cands.append({
            "file": m.group("file"),
            "line": int(m.group("line")),
            "kind": m.group("kind"),
            "name": m.group("name"),
            "conf": int(m.group("conf")),
        })

    print(f"Total vulture candidates: {len(cands)}")
    confirmed = []
    excluded = []
    for c in cands:
        kind = c["kind"]
        name = c["name"]
        if kind in {"function", "class", "method"} and name in SKIP_NAMES:
            excluded.append((c, "skip-name"))
            continue
        if name.startswith("__") and name.endswith("__"):
            excluded.append((c, "dunder"))
            continue
        hits = grep_repo(name)
        own_file = Path(c["file"]).resolve()
        external = [h for h in hits if h[0].resolve() != own_file]
        external_nondef = [h for h in external if not is_definition_line(h[2], name)]
        if not external_nondef:
            confirmed.append((c, len(external)))
        else:
            excluded.append((c, f"used in {len(external_nondef)} other place(s)"))

    print(f"Confirmed dead (no external usage): {len(confirmed)}")
    print(f"Excluded as live: {len(excluded)}")
    print()
    print("=== CONFIRMED DEAD ===")
    for c, _ext in confirmed:
        print(f"  [{c['conf']}%] {c['file']}:{c['line']}  {c['kind']:9s} '{c['name']}'")
    print()
    print("=== EXCLUDED (ext-uses or skip) ===")
    for c, reason in excluded:
        print(f"  [{c['conf']}%] {c['file']}:{c['line']}  {c['kind']:9s} '{c['name']}'  -> {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
