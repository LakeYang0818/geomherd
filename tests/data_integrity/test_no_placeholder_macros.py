"""Data integrity tests guarding against placeholder/fake-data leaks."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_no_hardcoded_results_in_source() -> None:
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
