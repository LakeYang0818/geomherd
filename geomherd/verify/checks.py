"""Release checks: placeholders, macro provenance, anonymisation.

Small, dependency-free versions of the checks `scripts/make_supplement.py` and
the data-integrity tests rely on. Each returns a list of offences; empty = pass.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["BANNED_LITERALS", "anonymisation_scan", "macros_have_provenance",
           "no_placeholders"]

#: Numbers the audit withdrew. Reappearing as literals means a stale value is
#: being typed instead of read from a macro.
BANNED_LITERALS = ("361", "68.1", "0.898", "453")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_HOME = re.compile(r"/(Users|home)/[A-Za-z0-9_.-]+")


def anonymisation_scan(root, extra=(), suffixes=(".py", ".md", ".yaml", ".json",
                                                  ".tex", ".txt", ".toml", ".sh")):
    """(path, match) for every e-mail, home path or extra string under `root`."""
    pats = [_EMAIL, _HOME] + [re.compile(re.escape(s), re.I) for s in extra if s]
    out = []
    for p in Path(root).rglob("*"):
        if not p.is_file() or p.suffix not in suffixes or "__pycache__" in p.parts:
            continue
        text = p.read_text(errors="ignore")
        for pat in pats:
            m = pat.search(text)
            if m:
                out.append((str(p), m.group(0)))
    return out


def macros_have_provenance(auto_dir) -> list[str]:
    """Macro files under `auto_dir` that lack a .provenance.json sidecar."""
    d = Path(auto_dir)
    if not d.exists():
        return [f"{d} does not exist"]
    return [str(p) for p in d.glob("*.tex")
            if not p.with_suffix(".provenance.json").exists()]


def no_placeholders(paths, banned=BANNED_LITERALS) -> list[tuple[str, str]]:
    """(path, literal) for each withdrawn number found as a bare literal."""
    out = []
    for p in map(Path, paths):
        if not p.exists():
            continue
        text = p.read_text(errors="ignore")
        for lit in banned:
            if re.search(rf"(?<![\d.]){re.escape(lit)}(?![\d])", text):
                out.append((str(p), lit))
    return out
