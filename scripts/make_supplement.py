#!/usr/bin/env python3
"""Build the anonymised code-and-data supplement, and refuse an incomplete one.

    python scripts/make_supplement.py --out supplement.zip [--with-results results]

[REBUTTAL FIX] The AAAI-27 supplement shipped the library but no experiment
configs, runners, tests or README, so it could not reproduce the headline and its
defaults differed from the paper. This packer:

* includes the library, the audit layer, every experiments/E*/run.py and its
  config.yaml, the scripts, the tests, README, pyproject and requirements;
* fails if any registered experiment lacks a config.yaml;
* excludes caches, bytecode, macOS metadata and anything under results/ unless
  --with-results is given (then only summary-level files, never traces);
* scans every text file for e-mail addresses, home-directory paths, the git
  user name and e-mail, and any extra --ban strings, and fails on a hit.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INCLUDE_DIRS = ("geomherd", "geomherd_ext", "experiments", "scripts", "tests", "tools", "docs")
INCLUDE_FILES = ("README.md", "pyproject.toml", "requirements.txt", "LICENSE", "build.sh")
EXCLUDE_PARTS = {"__pycache__", ".DS_Store", "__MACOSX", ".git", "cache", ".pytest_cache"}
RESULT_SUFFIXES = (".json", ".csv", ".yaml", ".tex")
TEXT_SUFFIXES = (".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".csv",
                 ".tex", ".sh", ".cfg")


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def banned_patterns(extra) -> list[re.Pattern]:
    pats = [re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
            re.compile(r"/(Users|home)/[A-Za-z0-9_.-]+")]
    for s in [_git("config", "user.name"), _git("config", "user.email"), *extra]:
        if s:
            pats.append(re.compile(re.escape(s), re.IGNORECASE))
    return pats


def collect(with_results: Path | None) -> list[Path]:
    files = []
    for d in INCLUDE_DIRS:
        for p in (ROOT / d).rglob("*"):
            if p.is_file() and not (set(p.relative_to(ROOT).parts) & EXCLUDE_PARTS):
                files.append(p)
    files += [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]
    if with_results is not None:
        for p in with_results.rglob("*"):
            if p.is_file() and p.suffix in RESULT_SUFFIXES and "per_trajectory" not in p.name:
                files.append(p)
    return sorted(set(files))


def missing_configs() -> list[str]:
    from geomherd.experiments.registry import REGISTRY
    out = []
    for exp_id, target in REGISTRY.items():
        fn = target[1] if isinstance(target, (tuple, list)) else str(target)
        if str(fn).startswith("not_implemented"):
            continue  # placeholders (forecasting, real data) have nothing to configure
        if not (ROOT / "experiments" / exp_id / "config.yaml").exists():
            out.append(exp_id)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="supplement.zip")
    ap.add_argument("--with-results", default=None)
    ap.add_argument("--ban", nargs="*", default=[], help="extra strings that must not appear")
    ap.add_argument("--allow-missing-configs", action="store_true")
    a = ap.parse_args(argv)

    miss = missing_configs()
    if miss and not a.allow_missing_configs:
        print("REFUSED: these experiments have no config.yaml, so the supplement "
              "could not reproduce them:\n  " + "\n  ".join(miss))
        return 1

    res = Path(a.with_results) if a.with_results else None
    files = collect(res)
    pats = banned_patterns(a.ban)
    hits = []
    for p in files:
        if p.suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = p.read_text(errors="ignore")
        except Exception:
            continue
        for pat in pats:
            m = pat.search(text)
            if m and "example" not in m.group(0).lower():
                hits.append((p, m.group(0)))
    if hits:
        print("REFUSED: identifying strings found:")
        for p, s in hits[:40]:
            print(f"  {p.relative_to(ROOT) if ROOT in p.parents else p}: {s!r}")
        return 1

    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            arc = ("supplement/" + str(p.relative_to(ROOT))) if ROOT in p.parents else \
                  ("supplement/results/" + str(p.relative_to(res)))
            z.write(p, arc)
    print(f"wrote {a.out}: {len(files)} files, no identifying strings, "
          f"{'all' if not miss else 'NOT all'} experiments configured")
    return 0


if __name__ == "__main__":
    sys.exit(main())
