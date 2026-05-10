"""Tests for geomherd.macros.compatibility."""

from __future__ import annotations

import json
from pathlib import Path

from geomherd.macros.compatibility import LEGACY_ALIAS_MAP, emit_legacy_aliases


def test_legacy_alias_map_has_v34d() -> None:
    assert "e01_macros.tex" in LEGACY_ALIAS_MAP
    assert "v34d_macros.tex" in LEGACY_ALIAS_MAP["e01_macros.tex"]


def test_emit_legacy_aliases_copies_files(tmp_path: Path) -> None:
    paper_auto = tmp_path / "paper_auto"
    paper_auto.mkdir()
    e01 = paper_auto / "e01_macros.tex"
    e01.write_text("\\providecommand{\\foo}{42\\xspace}\n")
    prov = paper_auto / "e01_macros.tex.provenance.json"
    prov.write_text(json.dumps({"experiment_id": "E01"}))

    rc = emit_legacy_aliases(paper_auto)
    assert rc == 0
    legacy = paper_auto / "v34d_macros.tex"
    assert legacy.exists()
    assert legacy.read_text() == e01.read_text()
    legacy_prov = paper_auto / "v34d_macros.tex.provenance.json"
    assert legacy_prov.exists()


def test_emit_legacy_aliases_skips_missing(tmp_path: Path) -> None:
    paper_auto = tmp_path / "paper_auto"
    paper_auto.mkdir()
    rc = emit_legacy_aliases(paper_auto)
    assert rc == 0
