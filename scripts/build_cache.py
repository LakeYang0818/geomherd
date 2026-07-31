#!/usr/bin/env python3
"""Populate the shared trace cache. Everything else reads from it.

This is the only expensive step in the project. It is resumable: interrupt it
and re-run, and it picks up from the traces already on disk.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geomherd.cache import TraceCache
from geomherd.geometry import has_pot
from geomherd.pipelines import ExperimentConfig, build_cache


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="experiments/E01_lead_time_cws/config.yaml")
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=None, help="override n_seeds")
    ap.add_argument("--limit", type=int, default=None, help="only the first N jobs")
    args = ap.parse_args()

    cfg = ExperimentConfig.load(args.config)
    if args.seeds:
        cfg.substrate.n_seeds = args.seeds
    errs = cfg.validate()
    if errs:
        raise SystemExit("config invalid:\n  - " + "\n  - ".join(errs))

    n = len(cfg.substrate.sweep_values) * cfg.substrate.n_seeds
    if not has_pot():
        print("WARNING: POT is not installed. The exact SciPy transport fallback is "
              "correct but roughly 20-50x slower.\n         pip install POT\n")
    print(f"config      : {args.config}")
    print(f"trajectories: {n}  ({len(cfg.substrate.sweep_values)} levels x "
          f"{cfg.substrate.n_seeds} seeds)")
    print(f"snapshots   : ~{(cfg.substrate.horizon - cfg.alarm_rule.agent_graph.window) // cfg.alarm_rule.snap_every + 1} per trajectory")
    print(f"workers     : {args.workers}\n")

    t0 = time.time()
    st = build_cache(cfg, cache_root=args.cache, n_workers=args.workers, limit=args.limit)
    el = time.time() - t0
    print(f"\ndone in {el/60:.1f} min: {st}")
    print(TraceCache(args.cache).stats())


if __name__ == "__main__":
    main()

