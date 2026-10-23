
"""Plan and run the one expensive rebuild, and pair its output with the old one.

Three things are worth doing here rather than in a shell command.

**Plan before spending hours.** `plan()` reports the tranche the current config
writes to, every tranche already on disk, how many trajectories are already
cached under the new key, and what remains. Running it costs nothing and it is
the difference between a rebuild you can schedule and one you discover the shape
of at hour three.

**Nothing is deleted.** Before WO-4 the advice was `rm -rf cache/traces` before
adding a signal, because the key did not cover the signal set and a stale trace
would not self-invalidate. The key now covers the schema, so the old tranche
simply lives under its own hash. Keeping it is not sentimentality: it is the
*only* way to measure the rebuild's effect on identical trajectories, and it is
free.

**Pairing is by (sweep_value, seed), never by position.** Two tranches can hold
different trajectory counts, different orderings and different signal sets. A
positional zip of two sorted file lists silently mispairs the moment one tranche
has a seed the other lacks, and every "before/after delta" computed from it is
then a comparison of unrelated runs. `paired_index` returns the intersection and
reports what it dropped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from geomherd.cache import TraceCache
from geomherd.pipelines import ExperimentConfig
from geomherd.pipelines.schema import GEOMETRY_SIGNAL_NAMES, SIGNAL_SCHEMA_VERSION

from .adapter import Slate, list_hashes, load_slate

__all__ = ["plan", "format_plan", "run_rebuild", "paired_index", "align_slates"]


# ------------------------------------------------------------------------ plan
def plan(cfg: ExperimentConfig, cache_root: str | Path = "cache/traces") -> dict:
    """What the rebuild will write, what already exists, and what is left to do."""
    ro = TraceCache(cache_root, mode="readonly")
    payload = cfg.geometry_payload()
    jobs = [(float(sv), int(sd))
            for sv in cfg.substrate.sweep_values
            for sd in range(cfg.substrate.n_seeds)]
    keys = [ro.key(payload, sv, sd) for sv, sd in jobs]
    new_hash = keys[0].split("/")[0] if keys else ""
    hits = sum(1 for k in keys if ro.has(k))
    tranches = ro.describe()
    return {
        "signal_schema": SIGNAL_SCHEMA_VERSION,
        "n_signals_declared": len(GEOMETRY_SIGNAL_NAMES),
        "target_hash": new_hash,
        "n_jobs": len(jobs),
        "n_cached_under_target": hits,
        "n_to_compute": len(jobs) - hits,
        "existing_tranches": tranches,
        "prior_tranches": [t for t in tranches if t["content_hash"] != new_hash],
        "is_new_tranche": all(t["content_hash"] != new_hash for t in tranches),
        "cache_root": str(cache_root),
    }


def format_plan(p: dict) -> str:
    L = [f"signal schema        : {p['signal_schema']}  "
         f"({p['n_signals_declared']} geometry signals declared)",
         f"target tranche       : {p['cache_root']}/{p['target_hash']}/",
         f"trajectories         : {p['n_jobs']}  "
         f"({p['n_cached_under_target']} already cached, {p['n_to_compute']} to compute)"]
    if p["existing_tranches"]:
        L.append("tranches on disk     :")
        for t in p["existing_tranches"]:
            mark = "  <-- target" if t["content_hash"] == p["target_hash"] else ""
            L.append(f"    {t['content_hash']}  {t['n_traces']:>5} traces  "
                     f"schema={t['signal_schema']:<9} {t['n_signals']:>3} signals{mark}")
    if p["is_new_tranche"] and p["prior_tranches"]:
        L.append("  -> new tranche; the prior one is the BEFORE side and is not touched")
    if p["n_to_compute"] == 0 and p["n_jobs"]:
        L.append("  -> nothing to compute: the rebuild is already complete")
    return "\n".join(L)


def run_rebuild(cfg: ExperimentConfig, cache_root: str | Path = "cache/traces",
                n_workers: int = 1, limit: int | None = None) -> dict:
    """Populate the target tranche. Resumable; re-running is a no-op when complete."""
    from geomherd.pipelines import build_cache
    before = plan(cfg, cache_root)
    stats = build_cache(cfg, cache_root=str(cache_root), n_workers=n_workers,
                        limit=limit)
    after = plan(cfg, cache_root)
    return {"plan_before": before, "plan_after": after, "build": stats}


# ---------------------------------------------------------------------- pairing
def paired_index(a: Slate, b: Slate) -> dict:
    """Row indices into `a` and `b` for the trajectories they share.

    Identity is (sweep_value, seed). A positional pairing would look right and
    be wrong the first time one tranche is missing a seed.
    """
    def keys(sl: Slate):
        sv = sl.sweep_value if sl.sweep_value is not None else np.zeros(sl.n)
        sd = sl.seeds if sl.seeds is not None else np.arange(sl.n)
        return [(round(float(x), 9), int(y)) for x, y in zip(sv, sd)]

    ka, kb = keys(a), keys(b)
    pos_b = {k: i for i, k in enumerate(kb)}
    ia, ib, shared = [], [], []
    for i, k in enumerate(ka):
        j = pos_b.get(k)
        if j is not None:
            ia.append(i)
            ib.append(j)
            shared.append(k)
    return {
        "idx_a": np.asarray(ia, dtype=int),
        "idx_b": np.asarray(ib, dtype=int),
        "n_paired": len(ia),
        "n_only_a": a.n - len(ia),
        "n_only_b": b.n - len(ia),
        "shared_keys": shared,
    }


def _subset(sl: Slate, idx: np.ndarray, T: int) -> Slate:
    return Slate(
        scores={k: v[idx][:, :T] for k, v in sl.scores.items()},
        raw={k: v[idx][:, :T] for k, v in sl.raw.items()},
        tau_star=sl.tau_star[idx],
        event_label=sl.event_label[idx],
        parameter_label=sl.parameter_label[idx],
        snap_stride=sl.snap_stride,
        sweep_value=None if sl.sweep_value is None else sl.sweep_value[idx],
        seeds=None if sl.seeds is None else sl.seeds[idx],
        content_hash=sl.content_hash,
        stride_warning=sl.stride_warning,
        meta={**sl.meta, "aligned_n": int(idx.size), "aligned_T": int(T)},
    )


def align_slates(old: Slate, new: Slate) -> tuple[Slate, Slate, dict]:
    """Restrict two tranches to the trajectories AND horizon they share.

    Both are truncated to the shorter horizon as well as the common row set,
    because a longer new trajectory would otherwise give the new side extra
    snapshots in which to fire -- a lead advantage manufactured by bookkeeping.
    """
    p = paired_index(old, new)
    T = min(old.horizon, new.horizon)
    return (_subset(old, p["idx_a"], T), _subset(new, p["idx_b"], T),
            {**{k: v for k, v in p.items() if k not in ("idx_a", "idx_b", "shared_keys")},
             "aligned_T": int(T),
             "old_horizon": int(old.horizon), "new_horizon": int(new.horizon)})


def load_pair(cache: str | Path, old_hash: str, new_hash: str):
    """Load two tranches and align them. Raises if either is absent."""
    have = list_hashes(cache)
    for h in (old_hash, new_hash):
        if h not in have:
            raise FileNotFoundError(f"tranche {h!r} not under {cache}; have {sorted(have)}")
    return align_slates(load_slate(cache, old_hash, strict_length=False),
                        load_slate(cache, new_hash, strict_length=False))


def write_plan(p: dict, out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(p, indent=2, default=str))
    return path


