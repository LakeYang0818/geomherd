"""
geom_herd/data/cache.py
========================

Content-addressable on-disk JSON cache for Phase C data adapters.

Contract
--------
  • Key:    sha256 of (adapter_name, endpoint, canonical_params_json).
  • Value:  the raw parsed JSON response PLUS a wrapper { "fetched_at",
            "adapter", "endpoint", "params" } for audit.
  • Layout: <root>/<adapter>/<first-two-hex>/<full-hex>.json
            + <root>/_manifest.jsonl  (append-only audit trail)

Why JSON and not parquet / sqlite
---------------------------------
  1. Diffable — failed dry-runs produce a `git diff` you can read.
  2. Zero deps — works in any Python env, no native libs.
  3. Easy to patch by hand when debugging a flaky upstream response.

Volume budget: ~100 symbols × 5 endpoints × ~1y of daily bars ≈ 200 MB,
well under any laptop's budget.  If we outgrow that in C.2+ we'll add
a parquet-backed backend behind the same DiskCache interface.

Freeze mode
-----------
`DiskCache(freeze=True)` turns off all writes.  Combined with
`AdapterMode.DRY_RUN`, this gives byte-identical replay as long as
every key required by the run is already on disk.  A missing key
raises CacheMissError, which is what gate G6 looks for.

Thread safety
-------------
Writes use O_CREAT|O_EXCL then rename for atomicity.  Two processes
writing the same key will race and the second will silently noop if
the first already wrote it.  Last-writer-wins is fine because the
content is deterministic for a given (adapter, endpoint, params).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional


# ---------------------------------------------------------------------------
# Canonical key encoding
# ---------------------------------------------------------------------------
def canonical_params(params: Mapping[str, Any]) -> str:
    """Stable JSON rendering of a params dict used as cache-key material.

    Sorts keys, coerces datetime / bytes / sets to deterministic forms,
    uses compact separators.  Two param dicts that differ only in dict
    order MUST produce the same canonical string.
    """
    def _coerce(v: Any) -> Any:
        if isinstance(v, datetime):
            return v.astimezone(timezone.utc).isoformat()
        if isinstance(v, (bytes, bytearray)):
            return v.hex()
        if isinstance(v, (set, frozenset)):
            return sorted(list(v), key=repr)
        if isinstance(v, dict):
            return {k: _coerce(v[k]) for k in sorted(v)}
        if isinstance(v, (list, tuple)):
            return [_coerce(x) for x in v]
        return v
    return json.dumps(_coerce(dict(params)), sort_keys=True, separators=(",", ":"))


def cache_key(adapter: str, endpoint: str, params: Mapping[str, Any]) -> str:
    """sha256 hex digest.  Never incorporates credentials."""
    blob = f"{adapter}\x00{endpoint}\x00{canonical_params(params)}".encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Entry wrapper
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CacheEntry:
    key: str
    adapter: str
    endpoint: str
    params: Dict[str, Any]
    value: Any
    fetched_at: datetime

    @property
    def age_seconds(self) -> float:
        return (datetime.now(tz=timezone.utc) - self.fetched_at).total_seconds()

    def to_json(self) -> Dict[str, Any]:
        return {
            "adapter":    self.adapter,
            "endpoint":   self.endpoint,
            "params":     self.params,
            "value":      self.value,
            "fetched_at": self.fetched_at.astimezone(timezone.utc).isoformat(),
        }

    @classmethod
    def from_json(cls, key: str, blob: Mapping[str, Any]) -> "CacheEntry":
        return cls(
            key=key,
            adapter=blob["adapter"],
            endpoint=blob["endpoint"],
            params=dict(blob["params"]),
            value=blob["value"],
            fetched_at=datetime.fromisoformat(blob["fetched_at"]),
        )


# ---------------------------------------------------------------------------
# DiskCache
# ---------------------------------------------------------------------------
class DiskCache:
    """On-disk, content-addressable cache.

    Parameters
    ----------
    root
        Directory where the cache lives.  Created if absent.  Defaults to
        `$GEOMHERD_CACHE_DIR` or `./data/cache` if the env var is unset.
    freeze
        If True, all put() calls become no-ops.  Use in DRY_RUN.
    manifest
        If True (default), every put appends a line to _manifest.jsonl.
        Set False to disable for performance in a hot loop.
    """

    MANIFEST = "_manifest.jsonl"

    def __init__(
        self,
        root: Optional[Path] = None,
        *,
        freeze: bool = False,
        manifest: bool = True,
    ):
        if root is None:
            root = Path(os.environ.get("GEOMHERD_CACHE_DIR", "data/cache"))
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.freeze = bool(freeze)
        self.manifest = bool(manifest)

    # --- path helpers --------------------------------------------------
    def _path(self, adapter: str, key: str) -> Path:
        # shard by first 2 hex chars → at most 256 dirs per adapter
        return self.root / adapter / key[:2] / f"{key}.json"

    # --- public API ----------------------------------------------------
    def get(
        self, adapter: str, endpoint: str, params: Mapping[str, Any]
    ) -> Optional[CacheEntry]:
        key = cache_key(adapter, endpoint, params)
        p = self._path(adapter, key)
        if not p.exists():
            return None
        try:
            with open(p, "r") as fh:
                blob = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        try:
            return CacheEntry.from_json(key, blob)
        except (KeyError, ValueError):
            return None

    def put(
        self,
        adapter: str,
        endpoint: str,
        params: Mapping[str, Any],
        value: Any,
        *,
        fetched_at: Optional[datetime] = None,
    ) -> CacheEntry:
        if self.freeze:
            # Return a synthetic entry so callers don't have to special-case
            return CacheEntry(
                key=cache_key(adapter, endpoint, params),
                adapter=adapter, endpoint=endpoint, params=dict(params),
                value=value,
                fetched_at=fetched_at or datetime.now(tz=timezone.utc),
            )

        key = cache_key(adapter, endpoint, params)
        entry = CacheEntry(
            key=key, adapter=adapter, endpoint=endpoint,
            params=dict(params), value=value,
            fetched_at=fetched_at or datetime.now(tz=timezone.utc),
        )
        p = self._path(adapter, key)
        p.parent.mkdir(parents=True, exist_ok=True)

        # Atomic write: tmp + rename.
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(entry.to_json(), fh, separators=(",", ":"),
                          default=str)
            os.replace(tmp, p)
        except OSError:
            # best-effort cleanup
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

        if self.manifest:
            self._append_manifest(entry)

        return entry

    def delete(self, adapter: str, endpoint: str,
               params: Mapping[str, Any]) -> bool:
        """Remove a single entry.  Returns True if deleted, False if absent."""
        if self.freeze:
            return False
        key = cache_key(adapter, endpoint, params)
        p = self._path(adapter, key)
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return False

    def exists(self, adapter: str, endpoint: str,
               params: Mapping[str, Any]) -> bool:
        return self._path(adapter, cache_key(adapter, endpoint, params)).exists()

    def iter_entries(
        self, adapter: Optional[str] = None
    ) -> Iterator[CacheEntry]:
        """Walk all entries, optionally filtered to one adapter."""
        roots: Iterable[Path]
        if adapter is None:
            roots = [p for p in self.root.iterdir()
                     if p.is_dir() and not p.name.startswith("_")]
        else:
            q = self.root / adapter
            roots = [q] if q.exists() else []
        for r in roots:
            for shard in r.iterdir():
                if not shard.is_dir():
                    continue
                for f in shard.iterdir():
                    if f.suffix != ".json":
                        continue
                    key = f.stem
                    try:
                        with open(f, "r") as fh:
                            blob = json.load(fh)
                        yield CacheEntry.from_json(key, blob)
                    except (OSError, json.JSONDecodeError, KeyError, ValueError):
                        continue

    def stats(self, adapter: Optional[str] = None) -> Dict[str, Any]:
        """Summary of entries and disk usage."""
        n = 0
        size = 0
        by_ep: Dict[str, int] = {}
        if adapter is None:
            candidate_roots = [
                p for p in self.root.iterdir()
                if p.is_dir() and not p.name.startswith("_")
            ]
        else:
            candidate_roots = [self.root / adapter]

        for root in candidate_roots:
            if not root.exists():
                continue
            for shard in root.iterdir():
                if not shard.is_dir():
                    continue
                for f in shard.iterdir():
                    if f.suffix != ".json":
                        continue
                    n += 1
                    try:
                        size += f.stat().st_size
                    except OSError:
                        pass

        # endpoint histogram — cheap walk through manifest
        mp = self.root / self.MANIFEST
        if mp.exists():
            try:
                with open(mp, "r") as fh:
                    for line in fh:
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if adapter and rec.get("adapter") != adapter:
                            continue
                        ep = rec.get("endpoint", "?")
                        by_ep[ep] = by_ep.get(ep, 0) + 1
            except OSError:
                pass

        return {
            "root":         str(self.root),
            "adapter":      adapter,
            "n_entries":    n,
            "bytes_on_disk": size,
            "endpoints":    by_ep,
            "freeze":       self.freeze,
        }

    # --- manifest ------------------------------------------------------
    def _append_manifest(self, entry: CacheEntry) -> None:
        rec = {
            "ts":       datetime.now(tz=timezone.utc).isoformat(),
            "adapter":  entry.adapter,
            "endpoint": entry.endpoint,
            "key":      entry.key,
            "params":   entry.params,
        }
        mp = self.root / self.MANIFEST
        try:
            with open(mp, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass


__all__ = ["DiskCache", "CacheEntry", "cache_key", "canonical_params"]


