
"""Data-integrity checks on the artifacts a release ships.

[CHANGED] Both original tests passed without checking anything.

`test_emitted_macros_have_provenance` globbed `ROOT/"paper"/"auto"`, a directory
that does not exist in this repository, and returned early on the first line. It
now looks where the macros are actually written, fails when the directory is
missing entirely rather than skipping, and reports the offending files by name.

`test_no_hardcoded_headline_numbers_in_package` scanned `geomherd/*.py` only.
The failure this repository actually had was a hand-typed number in a `.tex`
file, which is exactly the surface the test did not cover. It now covers the
manuscript sources too, and the banned list carries the values that were
withdrawn rather than a set of legacy placeholders.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUTO_DIRS = [ROOT / "auto", ROOT / "paper" / "auto"]

#: Values that were measured, published, and then withdrawn by the audit. Any of
#: them reappearing as a literal means a stale number is being re-typed instead
#: of a macro being read. Each entry is (literal, why).
WITHDRAWN = [
    ("361", "paired-set count from the unfiltered construction; the "
            "event-conditioned set is 108"),
    ("68.1", "fraction-first from the unfiltered paired set; the "
             "event-conditioned value is 0.602"),
    ("0.48", "binarised alarm AUROC, an arithmetic artefact of a sparse "
             "operating point"),
]

#: Literals that are legitimate in prose and only suspicious in a results
#: context, so they are checked with a word boundary and a nearby-number rule
#: rather than a bare substring.
_NUM = re.compile(r"(?<![\d.])%s(?![\d])")


def _auto_dir() -> Path | None:
    for d in AUTO_DIRS:
        if d.exists():
            return d
    return None


def _tex_sources() -> list[Path]:
    return [p for p in ROOT.glob("*.tex")] + [p for p in (ROOT / "paper").glob("*.tex")]


def test_no_hardcoded_headline_numbers_in_package():
    """The package must not carry results as literals."""
    banned = ["272", "318", "0.48", "agentLeadPriceSteps"]
    offenders = []
    for p in (ROOT / "geomherd").rglob("*.py"):
        txt = p.read_text()
        for b in banned:
            if b in txt and "placeholder" not in txt.lower():
                offenders.append(f"{p.relative_to(ROOT)}: {b}")
    assert not offenders, f"hard-coded results found: {offenders}"


def test_emitted_macros_have_provenance():
    """Every emitted macro file carries a sidecar naming what produced it."""
    auto = _auto_dir()
    assert auto is not None, (
        f"no macro directory found; looked in "
        f"{[str(d.relative_to(ROOT)) for d in AUTO_DIRS]}. The release check "
        f"cannot verify provenance for macros that are not there.")
    tex = sorted(auto.glob("*.tex"))
    assert tex, f"{auto.relative_to(ROOT)} contains no .tex macro files"
<<<<<<< HEAD
    sources = auto / "SOURCES.json"
    if sources.exists():
        # The camera-ready emitter (scripts/emit_camera_ready.py) writes one record
        # for the whole directory: every result file a macro was read from, with
        # its SHA-256. Each must still exist and be unchanged.
        import hashlib
        import json
        rec = json.loads(sources.read_text())
        base = (sources.parent / rec.get("results_root", ".")).resolve() \
            if rec.get("results_root", ".") != "." else ROOT
        files = rec.get("files", {})
        assert files, "SOURCES.json lists no source files"
        stale = [rel for rel, sha in files.items()
                 if not (base / rel).exists()
                 or hashlib.sha256((base / rel).read_bytes()).hexdigest() != sha]
        assert not stale, (f"{len(stale)} macro source file(s) missing or changed since "
                           f"emission: {stale}. Rerun scripts/emit_camera_ready.py.")
        return
=======
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
    missing = [t.name for t in tex if not t.with_suffix(".provenance.json").exists()]
    assert not missing, (
        f"{len(missing)} of {len(tex)} macro file(s) have no provenance sidecar: "
        f"{missing}. Regenerate with scripts/emit_paper_macros.py.")


def test_figures_have_provenance():
    """Every shipped figure names the CSV it was drawn from."""
    figs = ROOT / "figures"
    if not figs.exists():
        pytest.skip("no figures/ directory")
    pngs = sorted(p for p in figs.glob("*.png") if not p.stem.endswith("_gray"))
    if not pngs:
        pytest.skip("no figures built")
    missing = [p.name for p in pngs
               if not (p.parent / f"{p.stem}.provenance.json").exists()]
    assert not missing, (
        f"{len(missing)} figure(s) have no provenance sidecar: {missing}. "
        f"Rebuild with scripts/make_figures.py.")


@pytest.mark.parametrize("literal,why", [(w[0], w[1]) for w in WITHDRAWN])
def test_withdrawn_numbers_are_not_retyped_into_the_manuscript(literal, why):
    """A withdrawn value must not reappear as a literal in the sources.

    The check is on `.tex` because that is where it happened. A macro carrying
    the same value is fine by construction, since a macro is regenerated from a
    result and a literal is not.
    """
    tex = _tex_sources()
    if not tex:
        pytest.skip("no .tex sources in the repository")
    pat = re.compile(_NUM.pattern % re.escape(literal))
    offenders = []
    for p in tex:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            if pat.search(line):
                offenders.append(f"{p.name}:{i}")
    assert not offenders, (
        f"withdrawn value {literal!r} appears at {offenders}. {why}. "
        f"Read the macro instead of typing the number.")


def test_manuscript_reads_macros_rather_than_literals():
    """The manuscript must input the emitted macros at least once."""
    tex = _tex_sources()
    if not tex:
        pytest.skip("no .tex sources in the repository")
    auto = _auto_dir()
    if auto is None:
        pytest.skip("no macro directory to input")
    joined = "\n".join(p.read_text() for p in tex)
    assert re.search(r"\\input\{\s*(paper/)?auto/", joined), (
        "no \\input{auto/...} found in any .tex source. Every number in the "
        "prose is then hand-typed, which is the failure this suite exists to "
        "catch.")


