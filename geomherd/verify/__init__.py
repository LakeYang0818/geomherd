"""Release checks: no placeholders, no leaked identity, macros have provenance."""
from __future__ import annotations

import re
from pathlib import Path

BANNED_LITERALS = ("agentLeadPriceSteps=40", "TODO", "FIXME", "PLACEHOLDER")


def no_placeholders(root: str = ".") -> list[str]:
    bad = []
    for p in Path(root).rglob("*.py"):
        if any(x in p.parts for x in (".venv", "build", "__pycache__")) or p.name == "__init__.py" and "verify" in p.parts:
            continue
        t = p.read_text(errors="ignore")
        for b in BANNED_LITERALS:
            if b in t:
                bad.append(f"{p}: {b}")
    return bad


def macros_have_provenance(auto_dir: str = "paper/auto") -> list[str]:
    d = Path(auto_dir)
    if not d.exists():
        return []
    return [t.name for t in d.glob("*.tex") if not t.with_suffix(".provenance.json").exists()]


def anonymisation_scan(root: str = ".", extra_terms=()) -> list[str]:
    """Flag likely de-anonymising strings anywhere in the tree."""
    pats = [re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), re.compile(r"/Users/[a-zA-Z0-9_.-]+"),
            re.compile(r"/home/[a-zA-Z0-9_.-]+")]
    pats += [re.compile(re.escape(t), re.I) for t in extra_terms]
    hits = []
    for p in Path(root).rglob("*"):
        if not p.is_file() or p.suffix in (".npz", ".png", ".pdf", ".zip"):
            continue
        if any(x in p.parts for x in (".git", ".venv", "__pycache__", "cache")):
            continue
        try:
            t = p.read_text(errors="ignore")
        except Exception:
            continue
        for pat in pats:
            for m in pat.findall(t):
                hits.append(f"{p}: {m}")
    return hits


__all__ = ["no_placeholders", "macros_have_provenance", "anonymisation_scan"]

