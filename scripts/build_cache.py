
#!/usr/bin/env python3
"""Populate the shared trace cache. Everything else reads from it.

This is the only expensive step in the project. It is resumable: interrupt it
and re-run, and it picks up from the traces already on disk.

Since WO-4 the cache key hashes the SIGNAL SCHEMA as well as the geometry
settings, so a run under a new schema writes to a NEW content hash and leaves
the old tranche untouched. Nothing has to be deleted before a rebuild, and the
old tranche is what the before/after comparison is measured against.

    python scripts/build_cache.py --print-key    # which tranche would this write?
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
    ap.add_argument("--print-key", action="store_true",
                    help="print the content hash this config writes to, then exit")
    args = ap.parse_args()

    cfg = ExperimentConfig.load(args.config)
    if args.seeds:
        cfg.substrate.n_seeds = args.seeds
    errs = cfg.validate()
    if errs:
        raise SystemExit("config invalid:\n  - " + "\n  - ".join(errs))

    ro = TraceCache(args.cache, mode="readonly")
    new_hash = ro.key(cfg.geometry_payload(), cfg.substrate.sweep_values[0], 0).split("/")[0]
    existing = ro.describe()
    print(f"signal schema : {cfg.signal_schema_version()}")
    print(f"writes to     : {args.cache}/{new_hash}/")
    if existing:
        print("existing tranches:")
        for row in existing:
            mark = "   <-- this run" if row["content_hash"] == new_hash else ""
            print(f"  {row['content_hash']}  {row['n_traces']:>5} traces  "
                  f"schema={row['signal_schema']:<9} {row['n_signals']:>3} signals{mark}")
        if all(r["content_hash"] != new_hash for r in existing):
            print("  -> a NEW tranche. The old ones are left in place deliberately: "
                  "they are the 'before' side of the WO-4 comparison.")
    if args.print_key:
        return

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



