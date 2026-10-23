
"""Content-hashed trace cache.

[INVARIANT] One geometry pass per (sweep_value, seed); every downstream number
is a cheap functional of the cached trace. Twenty experiments then cost one
expensive run plus nineteen cheap re-reads, and a detector sweep costs seconds
instead of hours.

The key hashes every content-affecting field -- substrate, graph kernel,
curvature settings, snapshot cadence, baseline list -- but deliberately NOT the
detector parameters, since re-running detectors over a fixed trace is the whole
point of the cache.

[INVARIANT, WO-4] The key also hashes the SIGNAL SCHEMA. Until WO-4 it did not:
the payload covered how geometry is computed and not what was written out, so
adding a signal left the hash unchanged, every existing trace stayed a cache
hit, and the new signal never appeared. No error, no warning, and a table built
from traces that predate the column it reports. Because the schema is in the
key, a pre-WO-4 tranche and a post-WO-4 tranche live under different hashes and
coexist -- which is what makes a before/after on identical (sweep, seed) pairs
possible, and why nothing has to be deleted before a rebuild.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CACHE_VERSION = "3.0.0"


@dataclass
class TraceRecord:
    snap_times: np.ndarray
    signals: dict[str, np.ndarray]
    order_parameter: np.ndarray
    event_t: int
    sweep_value: float
    seed: int
    supercritical: bool
    meta: dict = field(default_factory=dict)

    def signal(self, name: str) -> np.ndarray:
        if name not in self.signals:
            raise KeyError(f"signal {name!r} not in trace; have {sorted(self.signals)}")
        return self.signals[name]

    def has(self, name: str) -> bool:
        return name in self.signals

    @property
    def signal_schema(self) -> str:
        return str(self.meta.get("signal_schema", "pre-wo4"))

    @property
    def event_snap_index(self) -> int:
        """Index of the first snapshot at or after the event, -1 when no event."""
        if self.event_t < 0:
            return -1
        idx = np.flatnonzero(self.snap_times >= self.event_t)
        return int(idx[0]) if idx.size else -1


def content_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


class TraceCache:
    def __init__(self, root: str | Path = "cache/traces", mode: str = "readwrite"):
        self.root = Path(root)
        self.mode = mode
        if mode != "readonly":
            self.root.mkdir(parents=True, exist_ok=True)

    def key(self, geometry_payload: dict, sweep_value: float, seed: int) -> str:
        h = content_hash({"v": CACHE_VERSION, **geometry_payload})
        return f"{h}/sw{float(sweep_value):g}_seed{int(seed):05d}"

    def path(self, key: str) -> Path:
        return self.root / f"{key}.npz"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def load(self, key: str) -> TraceRecord | None:
        p = self.path(key)
        if not p.exists():
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(str(z["__meta__"]))
                sig = {k[4:]: z[k] for k in z.files if k.startswith("sig_")}
                return TraceRecord(
                    snap_times=z["snap_times"], signals=sig,
                    order_parameter=z["order_parameter"],
                    event_t=int(meta["event_t"]), sweep_value=float(meta["sweep_value"]),
                    seed=int(meta["seed"]), supercritical=bool(meta["supercritical"]),
                    meta=meta.get("meta", {}))
        except Exception:
            return None

    def save(self, key: str, rec: TraceRecord) -> Path:
        if self.mode == "readonly":
            raise RuntimeError("cache opened readonly")
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {"event_t": int(rec.event_t), "sweep_value": float(rec.sweep_value),
                "seed": int(rec.seed), "supercritical": bool(rec.supercritical),
                "meta": rec.meta, "version": CACHE_VERSION}
        payload = {"snap_times": rec.snap_times,
                   "order_parameter": rec.order_parameter,
                   "__meta__": np.array(json.dumps(meta, default=str))}
        for k, v in rec.signals.items():
            payload[f"sig_{k}"] = np.asarray(v, dtype=float)
        # Write through a handle: savez_compressed would otherwise append a
        # second .npz to any temp name that does not already end in one.
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **payload)
        os.replace(tmp, p)
        return p

    def stats(self) -> dict:
        files = list(self.root.rglob("*.npz"))
        return {"n_traces": len(files),
                "bytes": int(sum(f.stat().st_size for f in files)),
                "root": str(self.root)}

    def describe(self) -> list[dict]:
        """One row per content hash: how many traces, and which schema wrote them.

        Read this before a rebuild. Two tranches of the same substrate under
        different hashes is the expected state after WO-4, not a problem: the
        older one is what the before/after is measured against.
        """
        rows = []
        if not self.root.exists():
            return rows
        for d in sorted(self.root.iterdir()):
            if not d.is_dir():
                continue
            files = sorted(d.glob("*.npz"))
            schema, sigs = "unknown", 0
            if files:
                rec = self.load(f"{d.name}/{files[0].stem}")
                if rec is not None:
                    schema = rec.signal_schema
                    sigs = len(rec.signals)
            rows.append({"content_hash": d.name, "n_traces": len(files),
                         "signal_schema": schema, "n_signals": sigs,
                         "bytes": int(sum(f.stat().st_size for f in files))})
        return rows



