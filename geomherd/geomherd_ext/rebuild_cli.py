
"""Plan, then run, the one expensive geometry pass.

    python -m geomherd_ext.rebuild_cli --config experiments/E01_lead_time_cws/config.yaml
    python -m geomherd_ext.rebuild_cli --config ... --run --workers 8

**Dry run by default.** The rebuild is the most expensive operation in the
project and the plan costs nothing, so `--run` is required to spend the hours.
The plan tells you the tranche it will write to, what is already cached under
that key, and which older tranches will be left alone.

**Nothing is deleted.** The cache key now covers the signal schema, so a new
schema writes to a new content hash and the pre-WO-4 tranche stays where it is.
That is deliberate: it is the 'before' side of the comparison, and reproducing
it later would cost the same hours again.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from geomherd.geometry import has_pot
from geomherd.pipelines import ExperimentConfig

from . import rebuild


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="experiments/E01_lead_time_cws/config.yaml")
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--out", default="results/wo4")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=None, help="override n_seeds")
    ap.add_argument("--limit", type=int, default=None, help="only the first N jobs")
    ap.add_argument("--run", action="store_true",
                    help="actually compute; without this it is a dry run")
    a = ap.parse_args(argv)

    cfg = ExperimentConfig.load(a.config)
    if a.seeds:
        cfg.substrate.n_seeds = a.seeds
    errs = cfg.validate()
    if errs:
        raise SystemExit("config invalid:\n  - " + "\n  - ".join(errs))

    p = rebuild.plan(cfg, a.cache)
    print(rebuild.format_plan(p))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rebuild.write_plan(p, Path(a.out) / "rebuild_plan.json")

    if not has_pot():
        print("\nWARNING: POT is not installed. The exact SciPy transport fallback "
              "is correct but 20-50x slower, which on a full rebuild is the "
              "difference between hours and days.\n         pip install POT")

    if not a.run:
        print("\ndry run. Re-run with --run to compute "
              f"{p['n_to_compute']} trajectories.")
        return 0

    t0 = time.time()
    res = rebuild.run_rebuild(cfg, a.cache, n_workers=a.workers, limit=a.limit)
    el = time.time() - t0
    print(f"\ndone in {el / 60:.1f} min: {res['build']}")
    print(rebuild.format_plan(res["plan_after"]))
    json.dump(res, open(Path(a.out) / "rebuild_result.json", "w"),
              indent=2, default=str)
    print("\nnext: python -m geomherd_ext.wo4_gate --cache "
          f"{a.cache} --out {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


