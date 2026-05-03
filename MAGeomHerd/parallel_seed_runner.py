from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Pin BLAS in the parent before yaml/driver pull in NumPy / SciPy / POT.
_BLAS_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _set_parent_blas_env() -> None:
    for k in _BLAS_ENV_VARS:
        os.environ.setdefault(k, "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


_set_parent_blas_env()

import yaml  # noqa: E402

from MAGeomHerd.driver import (  # noqa: E402
    print_headline,
    run_single_trajectory,
    write_auroc_at_horizons,
    write_delta_agent_vs_corr,
    write_diagnostics_health,
    write_extended_metrics_panel,
    write_lead_times_summary,
    write_paired_bootstrap,
    write_per_trajectory_csv,
)

log = logging.getLogger("E1.parallel")


# =============================================================================
# Worker init: pin BLAS threads
# =============================================================================

def _pin_blas_threads_in_worker() -> None:
    """ProcessPoolExecutor initializer — pin every BLAS family to 1 thread.

    Has to run BEFORE NumPy / SciPy / POT are imported in the child. Since
    `run_single_trajectory` imports them transitively, we set env vars
    here at the top of the worker process startup. The parent should also
    set these env vars before importing numpy (handled in main()).
    """
    for k in _BLAS_ENV_VARS:
        os.environ[k] = "1"
    # Also try to clamp threadpoolctl-managed pools at runtime (covers
    # cases where the child has already imported numpy via fork).
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass


# =============================================================================
# Job schema
# =============================================================================

@dataclass
class Job:
    substrate: str
    sweep_value: float
    seed: int


def _build_jobs(cfg: dict) -> list:
    sweep = cfg["sweep"]
    sweep_values = sweep["values"]
    n_seeds = sweep["n_seeds_per_value"]
    remap = sweep.get("sweep_value_remap", {})
    jobs: list = []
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


def _worker(args) -> Dict[str, Any]:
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


# =============================================================================
# Worker count + start method resolution
# =============================================================================

def _resolve_n_workers(value: Union[int, str, None], default: Optional[int] = None) -> int:
    """Resolve a worker count from an int, the literal 'auto', or None.

    'auto' → max(1, ncpu - 4) so OS + AWS-sync loops have headroom on
    a 64-core EC2 box (60 workers).
    """
    if value is None:
        value = default
    if isinstance(value, str):
        if value.lower() == "auto":
            ncpu = os.cpu_count() or 4
            return max(1, ncpu - 4)
        # numeric string?
        try:
            return int(value)
        except ValueError:
            raise ValueError(f"workers must be int or 'auto'; got {value!r}")
    return int(value or max(1, (os.cpu_count() or 4) - 4))


def _resolve_workers(cfg: dict, cli_workers: Union[int, str, None]) -> dict:
    par = cfg.get("parallel", {})
    if cli_workers is not None:
        default_n = _resolve_n_workers(cli_workers)
    else:
        default_n = _resolve_n_workers(par.get("n_workers"), default="auto")
    per_sub = par.get("per_substrate", {})
    out: Dict[str, int] = {}
    for sub in cfg["substrates"]:
        if cfg["substrates"][sub].get("enabled", False):
            raw = per_sub.get(sub, default_n)
            out[sub] = _resolve_n_workers(raw, default=default_n)
    return out


def _pick_mp_context():
    """Pick the fastest-startup multiprocessing context that doesn't break us.

    forkserver (Linux) — fast startup, no shared state with parent.
    spawn (macOS / Windows / fallback) — slow startup but safest.
    """
    sysname = platform.system()
    if sysname == "Linux":
        try:
            return mp.get_context("forkserver")
        except ValueError:
            return mp.get_context("spawn")
    return mp.get_context("spawn")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", default=None,
                    help="int or 'auto' (overrides YAML parallel.n_workers)")
    ap.add_argument("--substrates", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--serial",
        action="store_true",
        help="Run jobs in the main process (no ProcessPool). Safer on macOS+conda.",
    )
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

    log.info("E1 parallel — %d jobs total  (host ncpu=%d)",
             len(jobs), os.cpu_count() or -1)
    for sub, n in workers_by_sub.items():
        n_sub_jobs = sum(1 for j in jobs if j.substrate == sub)
        log.info("  substrate=%s  jobs=%d  workers=%d", sub, n_sub_jobs, n)
    log.info("BLAS threads pinned to 1 in workers (OMP/MKL/OPENBLAS/BLIS).")
    if args.serial:
        log.info("Execution: --serial (in-process, no ProcessPool).")
    else:
        log.info("Multiprocessing start method: %s", _pick_mp_context()._name)

    if args.dry_run:
        for j in jobs:
            print(j)
        return

    all_results: list = []
    for substrate, n_workers in workers_by_sub.items():
        sub_jobs = [j for j in jobs if j.substrate == substrate]
        if not sub_jobs:
            continue
        t0 = time.time()
        if args.serial:
            log.info("[%s] serial mode: %d jobs in-process", substrate, len(sub_jobs))
            _pin_blas_threads_in_worker()
            for done, j in enumerate(sub_jobs, 1):
                res = _worker((j, cfg))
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
            continue

        log.info("[%s] launching %d jobs across %d workers",
                 substrate, len(sub_jobs), n_workers)
        ctx = _pick_mp_context()
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_pin_blas_threads_in_worker,
        ) as pool:
            futures = {pool.submit(_worker, (j, cfg)): j for j in sub_jobs}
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
        write_diagnostics_health(ok_results, out_dir, cfg)
        write_lead_times_summary(ok_results, out_dir, cfg)
        write_paired_bootstrap(ok_results, out_dir, cfg)
        write_auroc_at_horizons(ok_results, out_dir, cfg)
        write_delta_agent_vs_corr(ok_results, out_dir, cfg)
        write_extended_metrics_panel(ok_results, out_dir, cfg)
        print_headline(ok_results, cfg)
    except Exception:
        log.exception("Aggregation failed; raw_results.json is still on disk.")
        sys.exit(2)


if __name__ == "__main__":
    main()
