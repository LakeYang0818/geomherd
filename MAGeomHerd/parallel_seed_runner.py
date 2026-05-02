"""
Multiprocess wrapper for E1 trajectory jobs (Sprint 1.5).

Usage::
    python -m MAGeomHerd.parallel_seed_runner \\
        --config MAGeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml \\
        --workers 8
"""
from __future__ import annotations

import argparse
import sys
import json
import logging
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from MAGeomHerd.driver import (
    print_headline,
    run_single_trajectory,
    write_auroc_at_horizons,
    write_delta_agent_vs_corr,
    write_diagnostics_health,
    write_lead_times_summary,
    write_paired_bootstrap,
    write_per_trajectory_csv,
)

log = logging.getLogger("E1.parallel")


@dataclass
class Job:
    substrate: str
    sweep_value: float
    seed: int


def _build_jobs(cfg: dict) -> list[Job]:
    sweep = cfg["sweep"]
    sweep_values = sweep["values"]
    n_seeds = sweep["n_seeds_per_value"]
    remap = sweep.get("sweep_value_remap", {})

    jobs: list[Job] = []
    for sub_name, sub_cfg in cfg["substrates"].items():
        if not sub_cfg.get("enabled", False):
            continue
        sub_remap = remap.get(sub_name, {})
        for sv in sweep_values:
            v_eff = (
                float(sub_remap.get(sv, sv)) if sub_remap else float(sv)
            )
            for seed in range(n_seeds):
                jobs.append(Job(sub_name, v_eff, seed))
    return jobs


def _worker(args: tuple[Job, dict]) -> Dict[str, Any]:
    job, cfg = args
    t0 = time.time()
    try:
        out = run_single_trajectory(
            substrate=job.substrate,
            sweep_value=job.sweep_value,
            seed=job.seed,
            cfg=cfg,
        )
        out["wall_seconds"] = time.time() - t0
        out["ok"] = True
        return out
    except Exception:
        return {
            "substrate": job.substrate,
            "sweep_value": job.sweep_value,
            "seed": job.seed,
            "ok": False,
            "error": traceback.format_exc(),
            "wall_seconds": time.time() - t0,
        }


def _resolve_workers(cfg: dict, cli_workers: int | None) -> dict[str, int]:
    par = cfg.get("parallel", {})
    default_n = cli_workers or par.get("n_workers") or max(1, (os.cpu_count() or 4) - 1)
    per_sub = par.get("per_substrate", {})
    out: dict[str, int] = {}
    for sub in cfg["substrates"]:
        if cfg["substrates"][sub].get("enabled", False):
            out[sub] = int(per_sub.get(sub, default_n))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--substrates", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    if args.substrates:
        wanted = set(args.substrates.split(","))
        for sub in list(cfg["substrates"]):
            if sub not in wanted:
                cfg["substrates"][sub]["enabled"] = False

    jobs = _build_jobs(cfg)
    workers_by_sub = _resolve_workers(cfg, args.workers)

    log.info("E1 parallel — %d jobs total", len(jobs))
    for sub, n in workers_by_sub.items():
        n_sub_jobs = sum(1 for j in jobs if j.substrate == sub)
        log.info("  substrate=%s  jobs=%d  workers=%d", sub, n_sub_jobs, n)

    if args.dry_run:
        for j in jobs:
            print(j)
        return

    all_results: list[Dict[str, Any]] = []
    for substrate, n_workers in workers_by_sub.items():
        sub_jobs = [j for j in jobs if j.substrate == substrate]
        if not sub_jobs:
            continue
        log.info("[%s] launching %d jobs across %d workers",
                 substrate, len(sub_jobs), n_workers)
        t0 = time.time()
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            futures = {
                pool.submit(_worker, (j, cfg)): j for j in sub_jobs
            }
            done = 0
            for fut in as_completed(futures):
                res = fut.result()
                done += 1
                all_results.append(res)
                if res.get("ok"):
                    log.info(
                        "  [%s %d/%d] sweep=%s seed=%d event_t=%d  (%.1fs)",
                        substrate, done, len(sub_jobs),
                        res["sweep_value"], res["seed"],
                        res["event_t"], res.get("wall_seconds", 0),
                    )
                else:
                    log.error(
                        "  [%s %d/%d] FAILED: %s",
                        substrate, done, len(sub_jobs),
                        (res.get("error") or "").splitlines()[-1],
                    )
        log.info("[%s] done in %.1fs", substrate, time.time() - t0)

    (out_dir / "raw_results.json").write_text(
        json.dumps(all_results, indent=2, default=str))

    ok_results = [r for r in all_results if r.get("ok")]
    try:
        write_per_trajectory_csv(ok_results, out_dir)
        write_diagnostics_health(ok_results, out_dir)
        write_lead_times_summary(ok_results, out_dir, cfg)
        write_paired_bootstrap(ok_results, out_dir, cfg)
        write_auroc_at_horizons(ok_results, out_dir, cfg)
        write_delta_agent_vs_corr(ok_results, out_dir, cfg)
        print_headline(ok_results, cfg)
    except Exception:
        log.exception("Aggregation failed; raw_results.json is still on disk.")
        sys.exit(2)


if __name__ == "__main__":
    main()
