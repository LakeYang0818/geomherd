import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_no_hardcoded_headline_numbers_in_package():
    """The legacy placeholder values must never reappear as literals."""
    banned = ["272", "318", "0.48", "agentLeadPriceSteps"]
    offenders = []
    for p in (ROOT / "geomherd").rglob("*.py"):
        txt = p.read_text()
        for b in banned:
            if b in txt and "placeholder" not in txt.lower():
                offenders.append(f"{p.relative_to(ROOT)}: {b}")
    assert not offenders, f"hard-coded results found: {offenders}"


def test_emitted_macros_have_provenance():
    auto = ROOT / "paper" / "auto"
    if not auto.exists():
        return
    for tex in auto.glob("*.tex"):
        assert tex.with_suffix(".provenance.json").exists(), f"{tex.name} has no provenance"
