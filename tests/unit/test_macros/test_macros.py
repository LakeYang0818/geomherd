"""Tests for geomherd.macros."""

from __future__ import annotations

import json
from pathlib import Path

from geomherd.macros import MacroEntry, Provenance, emit, emit_many, write_provenance


class TestMacroEmit:
    def test_emits_macro_and_provenance(self, tmp_path: Path) -> None:
        out_file = tmp_path / "macros.tex"
        sidecar = emit(
            name="leadKappaBar", value=178, fmt="0",
            out_file=out_file,
            experiment_id="E01",
        )
        assert out_file.exists()
        assert sidecar.exists()
        content = out_file.read_text()
        assert "\\providecommand{\\leadKappaBar}{178\\xspace}" in content
        prov = json.loads(sidecar.read_text())
        assert prov["experiment_id"] == "E01"

    def test_append_adds_lines(self, tmp_path: Path) -> None:
        out_file = tmp_path / "macros.tex"
        emit(name="A", value=1, out_file=out_file, experiment_id="E01")
        emit(name="B", value=2, out_file=out_file, experiment_id="E01")
        content = out_file.read_text()
        assert "\\providecommand{\\A}" in content
        assert "\\providecommand{\\B}" in content

    def test_emit_many_writes_one_provenance(self, tmp_path: Path) -> None:
        out_file = tmp_path / "many.tex"
        sidecar = emit_many(
            [MacroEntry("X", 1, "0"), MacroEntry("Y", 2.5, ".2f")],
            out_file=out_file,
            experiment_id="E07",
        )
        content = out_file.read_text()
        assert "\\X" in content and "\\Y" in content
        assert "2.50" in content
        prov = json.loads(sidecar.read_text())
        assert prov["experiment_id"] == "E07"

    def test_format_spec_works(self, tmp_path: Path) -> None:
        out_file = tmp_path / "macros.tex"
        emit(name="pi", value=3.14159, fmt=".2f", out_file=out_file, experiment_id="E01")
        content = out_file.read_text()
        assert "3.14" in content
        assert "3.14159" not in content


class TestProvenance:
    def test_provenance_to_dict(self) -> None:
        p = Provenance(experiment_id="E12", data_provenance="abm_simulation")
        d = p.to_dict()
        assert d["experiment_id"] == "E12"
        assert d["data_provenance"] == "abm_simulation"
        assert "produced_at" in d

    def test_input_dependency_recorded(self, tmp_path: Path) -> None:
        f = tmp_path / "input.json"
        f.write_text('{"x": 1}')
        p = Provenance(experiment_id="E01")
        p.add_input(f)
        assert len(p.input_dependencies) == 1
        assert p.input_dependencies[0]["hash"].startswith("sha256:")

    def test_write_provenance_creates_sidecar(self, tmp_path: Path) -> None:
        target = tmp_path / "out.tex"
        target.write_text("dummy")
        p = Provenance(experiment_id="E04")
        sidecar = write_provenance(p, target)
        assert sidecar == tmp_path / "out.tex.provenance.json"
        assert sidecar.exists()
        d = json.loads(sidecar.read_text())
        assert d["experiment_id"] == "E04"
