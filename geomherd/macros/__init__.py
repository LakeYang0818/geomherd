"""LaTeX macro emission with provenance tracking."""

from geomherd.macros.emit import MacroEntry, emit, emit_many
from geomherd.macros.provenance import Provenance, write_provenance

__all__ = [
    "MacroEntry",
    "Provenance",
    "emit",
    "emit_many",
    "write_provenance",
]
