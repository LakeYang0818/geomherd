"""Data integrity tests guarding against placeholder/fake-data leaks.

These tests are NON-OPTIONAL — they run on every commit. They protect
the public release from accidentally embedding hardcoded "magic numbers"
that look like real results but were never produced by an experiment.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_no_hardcoded_results_in_source() -> None:
    """The Sandhu-Forman fallback table from the legacy
    `G1_realdata_retrospective.py` (lines 28186-28191 of the legacy code
    dump) must not appear anywhere in the new source. Same for the
    submitted-paper placeholder `\\providecommand{\\agentLeadPriceSteps}{40}`.
    """
    forbidden_strings = [
        '"2008Q4": -2.85',
        "'2008Q4': -2.85",
        "agentLeadPriceSteps}{40",
    ]
    src = REPO_ROOT / "geomherd"
    if not src.exists():
        pytest.skip("geomherd/ source directory not present")
    failures: list[str] = []
    for path in src.rglob("*.py"):
        try:
            text = path.read_text()
        except (UnicodeDecodeError, PermissionError):
            continue
        for s in forbidden_strings:
            if s in text:
                failures.append(f"{path}: forbidden hardcoded value {s!r}")
    if failures:
        raise AssertionError(
            "Forbidden hardcoded result values found in source:\n  "
            + "\n  ".join(failures)
        )


def test_no_placeholder_macros_in_paper_auto() -> None:
    """Every ``\\providecommand`` line in ``paper/auto/*.tex`` must have
    a sibling ``.provenance.json``.
    """
    paper_auto = REPO_ROOT / "paper" / "auto"
    if not paper_auto.exists():
        pytest.skip("paper/auto/ not present (pre-experiment run)")
    failures: list[str] = []
    for tex in paper_auto.glob("*.tex"):
        provenance = tex.with_suffix(tex.suffix + ".provenance.json")
        if not provenance.exists():
            failures.append(f"{tex} has no {provenance.name}")
    if failures:
        raise AssertionError(
            "Macro files without provenance sidecars (placeholder risk):\n  "
            + "\n  ".join(failures)
        )


def test_no_synthetic_provenance_in_results() -> None:
    """Provenance manifests in ``results/`` must not declare
    ``data_provenance: synthetic`` -- that value is reserved for unit-test
    fixtures."""
    results = REPO_ROOT / "results"
    if not results.exists():
        pytest.skip("results/ not present (pre-experiment run)")
    import json
    failures: list[str] = []
    for prov in results.rglob("*.provenance.json"):
        try:
            data = json.loads(prov.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if data.get("data_provenance") == "synthetic":
            failures.append(str(prov))
    if failures:
        raise AssertionError(
            "Synthetic-provenance artifacts found in results/:\n  "
            + "\n  ".join(failures)
        )
