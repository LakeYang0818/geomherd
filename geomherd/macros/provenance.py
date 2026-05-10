"""Provenance manifests for paper macros and result bundles."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Provenance:

    experiment_id: str
    config_path: str | None = None
    config_hash: str | None = None
    code_version: str = "unversioned"
    produced_at: str = ""
    input_dependencies: list[dict[str, str]] = field(default_factory=list)
    data_provenance: str = "derived"

    def __post_init__(self) -> None:
        if not self.produced_at:
            self.produced_at = dt.datetime.now(tz=dt.timezone.utc).isoformat()
        if self.code_version == "unversioned":
            self.code_version = _git_short_sha() or "unversioned"
        if self.config_path and not self.config_hash:
            try:
                self.config_hash = "sha256:" + hash_file(Path(self.config_path))
            except (FileNotFoundError, PermissionError):
                self.config_hash = None

    def add_input(self, path: str | Path) -> None:
        p = Path(path)
        h = hash_file(p) if p.exists() and p.is_file() else "missing"
        self.input_dependencies.append({"path": str(p), "hash": "sha256:" + h})

    def to_dict(self) -> dict[str, object]:
        return {
            "experiment_id": self.experiment_id,
            "config_path": self.config_path,
            "config_hash": self.config_hash,
            "code_version": self.code_version,
            "produced_at": self.produced_at,
            "input_dependencies": self.input_dependencies,
            "data_provenance": self.data_provenance,
        }


def write_provenance(prov: Provenance, out_path: str | Path) -> Path:
    out = Path(out_path)
    sidecar = out.with_suffix(out.suffix + ".provenance.json")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(prov.to_dict(), indent=2, sort_keys=True))
    return sidecar


def hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _git_short_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=False, capture_output=True, text=True, timeout=2.0,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
        if out.returncode == 0 and out.stdout.strip():
            return f"git:{out.stdout.strip()}"
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return None
