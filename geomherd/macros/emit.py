"""LaTeX macro emitter with mandatory provenance."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from geomherd.macros.provenance import Provenance, write_provenance


@dataclass
class MacroEntry:

    name: str
    value: float | int | str
    fmt: str = ""
    note: str | None = None


def _format(value: float | int | str, fmt: str) -> str:
    if isinstance(value, str):
        return value
    if not fmt:
        return str(value)
    return f"{value:{fmt}}"


def emit(
    name: str,
    value: float | int | str,
    fmt: str = "",
    *,
    out_file: str | Path,
    experiment_id: str,
    producer_input: str | Iterable[str] | None = None,
    config_path: str | None = None,
    data_provenance: str = "derived",
    append: bool = True,
) -> Path:
    return emit_many(
        [MacroEntry(name=name, value=value, fmt=fmt)],
        out_file=out_file,
        experiment_id=experiment_id,
        producer_input=producer_input,
        config_path=config_path,
        data_provenance=data_provenance,
        append=append,
    )


def emit_many(
    entries: Iterable[MacroEntry],
    *,
    out_file: str | Path,
    experiment_id: str,
    producer_input: str | Iterable[str] | None = None,
    config_path: str | None = None,
    data_provenance: str = "derived",
    append: bool = True,
) -> Path:
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [f"\\providecommand{{\\{e.name}}}{{{_format(e.value, e.fmt)}\\xspace}}"
             for e in entries]
    payload = "\n".join(lines) + "\n"
    if append and out.exists():
        with out.open("a") as f:
            f.write(payload)
    else:
        out.write_text(payload)

    prov = Provenance(
        experiment_id=experiment_id,
        config_path=config_path,
        data_provenance=data_provenance,
    )
    if producer_input:
        if isinstance(producer_input, str):
            prov.add_input(producer_input)
        else:
            for p in producer_input:
                prov.add_input(p)
    return write_provenance(prov, out)
