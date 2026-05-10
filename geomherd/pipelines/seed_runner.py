"""Parallel sweep over (sweep_value, seed_index) pairs."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import pandas as pd

from geomherd.pipelines.config import ExperimentConfig
from geomherd.pipelines.trajectory import run_one_trajectory


def _worker(args: tuple[ExperimentConfig, float, int, int | None]) -> dict[str, Any]:
    cfg, sweep_value, seed_index, baseline_T = args
    return run_one_trajectory(cfg, sweep_value, seed_index, baseline_T=baseline_T)


def run_seed_grid(
    cfg: ExperimentConfig,
    n_workers: int | None = None,
    baseline_T: int | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    if cfg.seed_policy.numpy_thread_limit > 0:
        os.environ["OMP_NUM_THREADS"] = str(cfg.seed_policy.numpy_thread_limit)
        os.environ["MKL_NUM_THREADS"] = str(cfg.seed_policy.numpy_thread_limit)

    jobs: list[tuple[ExperimentConfig, float, int, int | None]] = []
    for sweep_value in cfg.substrate.sweep_values:
        for seed_index in range(cfg.substrate.n_seeds):
            jobs.append((cfg, float(sweep_value), int(seed_index), baseline_T))

    n_workers = n_workers or max(1, (os.cpu_count() or 1) - 1)
    if n_workers <= 1:
        records = [_worker(job) for job in jobs]
        return pd.DataFrame.from_records(records)

    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(_worker, job) for job in jobs]
        for k, fut in enumerate(as_completed(futures)):
            records.append(fut.result())
            if progress and (k + 1) % 10 == 0:
                print(f"[seed_runner] {k + 1}/{len(futures)} done")
    return pd.DataFrame.from_records(records)
