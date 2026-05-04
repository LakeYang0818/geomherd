#!/usr/bin/env python3
"""
regenerate_v34d_traces.py — deterministically re-derive prices, actions,
and κ̄_OR(t) trace per (seed, sweep_value) from a closed v34d run.

Why this exists
---------------
v34d's `raw_results.json` only stores metadata (alarm times, event time).
It does not save the underlying signals. To run post-hoc analyses (the
augmented CCK regression, the Scheffer triplet, the β_- contagion-bridge
detector), we need the price series, action series, and κ̄_OR(t) / κ̄⁺_OR(t)
traces.
Because OnVectorABM is deterministic given a seed, we can regenerate
these byte-identical to the original v34d run by re-running the simulator
with the saved config — without going through the full diagnostic pipeline.

Implementation note
--------------------
We delegate the ABM rollout to ``run_one_trajectory`` from E1 so that
κ(t) ramping, ``_step_timestep`` stepping, ``price_history``, and
``action_history`` match the headline experiment exactly (the naive
``step()`` loop in early drafts mis-identified returns as actions and
omitted the ramp).

Outputs
-------
For each (seed, sweep_value) pair on supercritical trajectories (sweep ≥
report.supercritical_cutoff), writes:

    <cache_root>/seed_<seed>_sweep_<sv>.npz
        prices       (T+1, n_assets) float32 — matches E1 ``price_history``
        actions      (T, N_noise) int8
        kappa_bar       (n_snaps,) float32 — global mean κ̄_OR
        kappa_pos_mean  (n_snaps,) float32 — κ̄⁺_OR (mean over κ>0 edges)
        snap_times   (n_snaps,) int32
        event_t      int  (-1 if no event)

Usage
-----
    python scripts/regenerate_v34d_traces.py \\
        --v34d-dir MAGeomHerd/results/E1_v34d_cws_binary \\
        --cache-root MAGeomHerd/results/v34d_traces_cache \\
        --supercritical-only \\
        --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_config(v34d_dir: Path) -> Dict[str, Any]:
    cfg_path = v34d_dir / "config_used.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config_used.yaml not found at {cfg_path}")
    return yaml.safe_load(cfg_path.read_text())


def _enumerate_jobs(cfg: Dict[str, Any], supercritical_only: bool) -> List[Tuple[float, int]]:
    """Enumerate (sweep_value, seed) pairs, mirroring the runner's seed range."""
    sweep = cfg["sweep"]
    n_seeds = int(sweep["n_seeds_per_value"])
    values = list(sweep["values"])
    cutoff = float(cfg.get("report", {}).get("supercritical_cutoff", 1.0))
    pairs: List[Tuple[float, int]] = []
    for sv in values:
        if supercritical_only and sv < cutoff:
            continue
        for seed in range(n_seeds):
            pairs.append((float(sv), int(seed)))
    return pairs


def _run_trajectory(cfg: Dict[str, Any], sweep_value: float, seed: int) -> Dict[str, np.ndarray]:
    from common.geometry.agent_graph import agent_graph_trajectory

    from MAGeomHerd.experiments.E1_lead_time_headtohead import (
        normalize_agent_graph_cfg,
        run_one_trajectory,
    )

    sub_cfg = cfg["substrates"]["cws"]
    ramp_cfg = cfg.get("ramp") or {}
    traj = run_one_trajectory(seed, sub_cfg, sweep_value, ramp_cfg)

    kbar_diag_cfg = cfg["diagnostics"]["geomherd_kappa_bar"]["agent_graph_cfg"]
    ag_cfg = normalize_agent_graph_cfg(kbar_diag_cfg)
    snap_every = int(cfg.get("snap_every", 10))
    tr = agent_graph_trajectory(
        traj["actions"], snap_every=snap_every, cfg=ag_cfg
    )
    return {
        "prices": np.asarray(traj["prices"], dtype=np.float32),
        "actions": np.asarray(traj["actions"], dtype=np.int8),
        "kappa_bar": np.asarray(tr["kappa_bar"], dtype=np.float32),
        "kappa_pos_mean": np.asarray(tr["kappa_pos_mean"], dtype=np.float32),
        "snap_times": np.asarray(tr["snap_times"], dtype=np.int32),
    }


def _event_t_for(seed: int, sweep_value: float, raw: List[Dict[str, Any]]) -> int:
    """Look up the event_t the runner already computed for this trajectory."""
    for r in raw:
        if int(r.get("seed", -1)) == seed and float(
            r.get("sweep_value", -999)
        ) == sweep_value:
            return int(r.get("event_t", -1))
    return -1


def _process_one(args_tuple: Tuple[Any, ...]) -> Dict[str, Any]:
    cfg, sweep_value, seed, cache_path, raw_results = args_tuple
    t0 = time.time()
    cache_path = Path(cache_path)
    if cache_path.exists():
        return {
            "sweep_value": sweep_value,
            "seed": seed,
            "status": "cached",
            "wall_seconds": 0.0,
        }
    try:
        out = _run_trajectory(cfg, sweep_value, seed)
        ev = _event_t_for(seed, sweep_value, raw_results)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            prices=out["prices"],
            actions=out["actions"],
            kappa_bar=out["kappa_bar"],
            kappa_pos_mean=out["kappa_pos_mean"],
            snap_times=out["snap_times"],
            event_t=np.int32(ev),
        )
        return {
            "sweep_value": sweep_value,
            "seed": seed,
            "status": "ok",
            "wall_seconds": time.time() - t0,
        }
    except Exception as exc:
        return {
            "sweep_value": sweep_value,
            "seed": seed,
            "status": "fail",
            "error": repr(exc),
            "wall_seconds": time.time() - t0,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--v34d-dir",
        type=Path,
        required=True,
        help="The closed v34d run dir (with config_used.yaml + raw_results.json).",
    )
    ap.add_argument(
        "--cache-root",
        type=Path,
        required=True,
        help="Where to save the regenerated trajectories.",
    )
    ap.add_argument(
        "--supercritical-only",
        action="store_true",
        help="Skip subcritical seeds (saves ~40%% compute).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Process-pool size (default 1; >1 only helps if BLAS is single-threaded).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N (sweep, seed) pairs (debug).",
    )
    args = ap.parse_args()

    cfg = _load_config(args.v34d_dir)
    raw_path = args.v34d_dir / "raw_results.json"
    raw_results = json.loads(raw_path.read_text()) if raw_path.exists() else []
    pairs = _enumerate_jobs(cfg, args.supercritical_only)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    args.cache_root.mkdir(parents=True, exist_ok=True)
    print(f"  v34d run     : {args.v34d_dir}")
    print(f"  cache        : {args.cache_root}")
    print(f"  jobs         : {len(pairs)} trajectories")
    print(f"  workers      : {args.workers}")

    job_args = []
    for sv, seed in pairs:
        cache_path = args.cache_root / f"seed_{seed:03d}_sweep_{sv:.2f}.npz"
        job_args.append((cfg, sv, seed, str(cache_path), raw_results))

    n_done = 0
    n_cached = 0
    n_fail = 0
    t_start = time.time()
    if args.workers <= 1:
        for j in job_args:
            res = _process_one(j)
            n_done += 1
            if res["status"] == "cached":
                n_cached += 1
            elif res["status"] == "fail":
                n_fail += 1
                print(
                    f"  FAIL seed={res['seed']} sv={res['sweep_value']}: "
                    f"{res.get('error', '?')}"
                )
            if n_done % 20 == 0:
                elapsed = time.time() - t_start
                rate = n_done / max(elapsed, 1e-3)
                eta = (len(job_args) - n_done) / max(rate, 1e-3) / 60
                print(
                    f"  [{n_done}/{len(job_args)}] cached={n_cached} fail={n_fail} "
                    f"rate={rate:.1f}/s ETA≈{eta:.1f}min"
                )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_process_one, j) for j in job_args]
            for f in as_completed(futures):
                res = f.result()
                n_done += 1
                if res["status"] == "cached":
                    n_cached += 1
                elif res["status"] == "fail":
                    n_fail += 1
                    print(f"  FAIL seed={res['seed']} sv={res['sweep_value']}")
                if n_done % 20 == 0:
                    elapsed = time.time() - t_start
                    rate = n_done / max(elapsed, 1e-3)
                    eta = (len(job_args) - n_done) / max(rate, 1e-3) / 60
                    print(
                        f"  [{n_done}/{len(job_args)}] cached={n_cached} fail={n_fail} "
                        f"rate={rate:.1f}/s ETA≈{eta:.1f}min"
                    )

    print(f"\n  Done: {n_done} processed, {n_cached} cache hits, {n_fail} failures.")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
