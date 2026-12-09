
"""Parallel trajectory execution with a resumable cache."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from geomherd.cache import TraceCache
from geomherd.pipelines.config import ExperimentConfig
from geomherd.pipelines.trajectory import run_trajectory


def _limit_threads(n: int = 1) -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(n)


def _one(args):
    cfg_dict, sweep_value, seed, cache_root, thread_limit = args
    _limit_threads(thread_limit)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    cache = TraceCache(cache_root)
    key = cache.key(cfg.geometry_payload(), sweep_value, seed)
    if cache.has(key):
        return key, "hit"
    rec = run_trajectory(cfg, sweep_value, seed)
    cache.save(key, rec)
    return key, "computed"


def build_cache(cfg: ExperimentConfig, cache_root: str = "cache/traces",
                n_workers: int = 1, progress: bool = True, limit: int | None = None):
    """Populate the trace cache for every (sweep_value, seed); resumable."""
    _limit_threads(cfg.seed_policy.numpy_thread_limit)
    jobs = [(cfg.to_dict(), float(sv), int(sd), cache_root,
             cfg.seed_policy.numpy_thread_limit)
            for sv in cfg.substrate.sweep_values
            for sd in range(cfg.substrate.n_seeds)]
    if limit:
        jobs = jobs[:limit]
    done = {"hit": 0, "computed": 0}
    if n_workers <= 1:
        for i, j in enumerate(jobs, 1):
            _, st = _one(j)
            done[st] += 1
            if progress and (i % 10 == 0 or i == len(jobs)):
                print(f"  [{i}/{len(jobs)}] hits={done['hit']} computed={done['computed']}",
                      flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_one, j) for j in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                _, st = f.result()
                done[st] += 1
                if progress and (i % 10 == 0 or i == len(futs)):
                    print(f"  [{i}/{len(futs)}] hits={done['hit']} computed={done['computed']}",
                          flush=True)
    return {"n_jobs": len(jobs), **done}


def load_all(cfg: ExperimentConfig, cache_root: str = "cache/traces", strict: bool = True):
    """Read every cached trace for this config."""
    cache = TraceCache(cache_root, mode="readonly")
    payload = cfg.geometry_payload()
    recs, missing = [], []
    for sv in cfg.substrate.sweep_values:
        for sd in range(cfg.substrate.n_seeds):
            key = cache.key(payload, float(sv), int(sd))
            r = cache.load(key)
            if r is None:
                missing.append(key)
            else:
                recs.append(r)
    if missing and strict:
        raise FileNotFoundError(
            f"{len(missing)} traces missing from {cache_root}. Run the cache build first "
            f"(scripts/build_cache.py). First missing: {missing[0]}")
    return recs



