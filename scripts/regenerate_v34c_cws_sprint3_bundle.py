#!/usr/bin/env python3
"""
regenerate_v34c_cws_sprint3_bundle.py — EC2-friendly per-trajectory export for Sprint 3.

E1's ``driver.run_single_trajectory`` strips prices/returns from ``raw_results.json``,
so Sprint 3 tasks fall back to SYNTHETIC_SURROGATE unless we materialize, for each
closed-run job (sweep_value, job_seed):

    <e1_dir>/seed_<job_seed>_kappa_<sweep>/returns.npz
    <e1_dir>/seed_<job_seed>_kappa_<sweep>/kappa_or.npz   # κ̄_OR snapshots + dense
    <e1_dir>/seed_<job_seed>_kappa_<sweep>/graphs.npz
    <e1_dir>/seed_<job_seed>_kappa_<sweep>/events.npz
    <e1_dir>/seed_<job_seed>_kappa_<sweep>/veff.npz

RNG matches ``MAGeomHerd/driver.py``::

    rng_seed = job_seed * 1000 + int(round(sweep_value * 100))

Usage (EC2, supercritical-only ≈ 3×80 jobs for v34c)::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python scripts/regenerate_v34c_cws_sprint3_bundle.py \\
        --e1-dir MAGeomHerd/results/E1_v34c_cws_scale2 \\
        --supercritical-only \\
        --workers auto

Re-run Sprint 3 + sync (from repo root)::

    FORCE=1 bash sprint3/run_sprint3_all.sh
    rsync -a results/sprint_3/ MAGeomHerd/results/sprint_3/
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sprint3.traj_bundle_keys import traj_key_from_bundle_dir  # noqa: E402


def _resolve_workers(w: Optional[str]) -> int:
    if w is None or str(w).lower() == "auto":
        return max(1, (os.cpu_count() or 4) - 4)
    return max(1, int(w))


def _load_raw_list(e1_dir: Path) -> List[Dict[str, Any]]:
    p = e1_dir / "raw_results.json"
    if not p.exists():
        return []
    txt = p.read_text()
    try:
        raw = json.loads(txt)
    except json.JSONDecodeError:
        raw = json.loads(txt.replace("NaN", "null"))
    return raw if isinstance(raw, list) else []


def _lookup_event_t(raw: List[Dict[str, Any]], sweep_value: float, job_seed: int) -> int:
    for r in raw:
        if not r.get("ok", True):
            continue
        if str(r.get("substrate")) != "cws":
            continue
        if int(r.get("seed", -1)) != int(job_seed):
            continue
        sv = float(r.get("sweep_value", -999.0))
        if not math.isclose(sv, float(sweep_value), rel_tol=0.0, abs_tol=1e-5):
            continue
        return int(r.get("event_t", -1))
    return -1


def _enumerate_jobs(
    cfg: Dict[str, Any],
    *,
    supercritical_only: bool,
    limit: Optional[int],
) -> List[Tuple[float, int]]:
    sweep = cfg["sweep"]
    n_seeds = int(sweep["n_seeds_per_value"])
    values = [float(v) for v in sweep["values"]]
    cutoff = float(cfg.get("report", {}).get("supercritical_cutoff", 1.0))
    remap = sweep.get("sweep_value_remap", {}) or {}
    sub_remap = remap.get("cws", {}) or {}
    out: List[Tuple[float, int]] = []
    for sv in values:
        v_eff = float(sub_remap.get(sv, sv)) if sub_remap else float(sv)
        if supercritical_only and v_eff < cutoff:
            continue
        for seed in range(n_seeds):
            out.append((v_eff, seed))
    if limit is not None:
        out = out[: int(limit)]
    return out


def _dense_kappa_from_snaps(snap_times: np.ndarray, kappa_snap: np.ndarray, T: int) -> np.ndarray:
    kd = np.full(int(T), np.nan, dtype=np.float64)
    st = snap_times.astype(int)
    for i in range(len(st)):
        if 0 <= st[i] < T:
            kd[st[i]] = float(kappa_snap[i])
    last = np.nan
    for i in range(T):
        if np.isfinite(kd[i]):
            last = kd[i]
        elif np.isfinite(last):
            kd[i] = last
    finite_idx = np.where(np.isfinite(kd))[0]
    if len(finite_idx) and finite_idx[0] > 0:
        kd[: finite_idx[0]] = kd[finite_idx[0]]
    if len(finite_idx) == 0:
        kd[:] = 0.0
    return kd


def _rolling_cov_veff(returns: np.ndarray, t_w: int) -> np.ndarray:
    t_w = int(t_w)
    T, d = returns.shape
    if T < t_w:
        return np.zeros((0, d, d), dtype=np.float64)
    out = np.empty((T - t_w + 1, d, d), dtype=np.float64)
    for t in range(T - t_w + 1):
        w = returns[t : t + t_w]
        out[t] = np.cov(w, rowvar=False)
    return out


def _graph_stacks_for_snaps(
    actions: np.ndarray,
    snap_times: np.ndarray,
    ag_cfg: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    from common.geometry.agent_graph import build_agent_graph

    T, N = actions.shape
    n_snap = len(snap_times)
    adj_stack = np.zeros((n_snap, N, N), dtype=np.int8)
    w_stack = np.zeros((n_snap, N, N), dtype=np.float32)
    for idx, t in enumerate(snap_times.astype(int)):
        if t < 0 or t >= T:
            continue
        G = build_agent_graph(actions, int(t), ag_cfg)
        for i, j, dat in G.edges(data=True):
            w = float(dat.get("weight", 1.0))
            adj_stack[idx, i, j] = 1
            adj_stack[idx, j, i] = 1
            w_stack[idx, i, j] = w
            w_stack[idx, j, i] = w
    return adj_stack, w_stack


def _process_one(payload: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        cfg_path_str,
        sweep_value,
        job_seed,
        event_t,
        e1_dir_str,
        snap_every,
        t_w_veff,
        force,
    ) = payload
    cfg_path = Path(cfg_path_str)
    e1_dir = Path(e1_dir_str)
    cfg = yaml.safe_load(cfg_path.read_text())
    sub_cfg = cfg["substrates"]["cws"]
    ramp_cfg = cfg.get("ramp") or {}

    out_sub = e1_dir / f"seed_{int(job_seed):03d}_kappa_{float(sweep_value):.2f}"
    marker = out_sub / "returns.npz"
    if marker.exists() and not force:
        return {"status": "skip", "dir": str(out_sub)}

    t0 = time.time()
    try:
        from MAGeomHerd.experiments.E1_lead_time_headtohead import (
            normalize_agent_graph_cfg,
            run_one_trajectory,
        )
        from common.geometry.agent_graph import agent_graph_trajectory

        rng_seed = int(job_seed) * 1000 + int(round(float(sweep_value) * 100.0))
        traj = run_one_trajectory(rng_seed, sub_cfg, float(sweep_value), ramp_cfg)
        returns = np.asarray(traj["returns"], dtype=np.float64)
        actions = np.asarray(traj["actions"], dtype=np.int8)
        T, N = actions.shape

        kbar_block = cfg["diagnostics"]["geomherd_kappa_bar"]
        ag_cfg = normalize_agent_graph_cfg(kbar_block["agent_graph_cfg"])
        tr = agent_graph_trajectory(
            actions, snap_every=int(snap_every), cfg=ag_cfg
        )
        snap_times = np.asarray(tr["snap_times"], dtype=np.int32)
        kappa_snap = np.asarray(tr["kappa_bar"], dtype=np.float64)
        kappa_dense = _dense_kappa_from_snaps(snap_times, kappa_snap, T)

        adj_stack, w_stack = _graph_stacks_for_snaps(actions, snap_times, ag_cfg)

        et = int(event_t)
        ev = np.zeros(T, dtype=bool)
        if 0 <= et < T:
            ev[et : min(et + 30, T)] = True

        veff = _rolling_cov_veff(returns, int(t_w_veff))

        out_sub.mkdir(parents=True, exist_ok=True)
        job_seed_i = int(job_seed)
        sv_f = float(sweep_value)
        tkey = traj_key_from_bundle_dir(out_sub)

        np.savez_compressed(
            out_sub / "returns.npz",
            returns=returns,
            job_seed=np.int32(job_seed_i),
            sweep_value=np.float64(sv_f),
            substrate=np.str_("cws"),
            traj_key=np.int64(tkey),
        )
        np.savez_compressed(
            out_sub / "kappa_or.npz",
            kappa_or=kappa_snap.astype(np.float64),
            kappa_or_dense=kappa_dense.astype(np.float64),
            snap_times=snap_times,
            traj_key=np.int64(tkey),
        )
        np.savez_compressed(
            out_sub / "graphs.npz",
            adj=adj_stack,
            weights=w_stack,
            traj_key=np.int64(tkey),
        )
        np.savez_compressed(
            out_sub / "events.npz",
            events=ev,
            event_t=np.int32(et),
            traj_key=np.int64(tkey),
        )
        np.savez_compressed(
            out_sub / "veff.npz",
            veff=veff.astype(np.float64),
            t_w=np.int32(int(t_w_veff)),
            traj_key=np.int64(tkey),
        )
        return {
            "status": "ok",
            "dir": str(out_sub),
            "wall_seconds": time.time() - t0,
        }
    except Exception:
        return {
            "status": "fail",
            "dir": str(out_sub),
            "error": traceback.format_exc(),
            "wall_seconds": time.time() - t0,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--e1-dir",
        type=Path,
        required=True,
        help="Closed E1 dir with config_used.yaml (+ raw_results.json for event_t).",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML config (default: <e1-dir>/config_used.yaml).",
    )
    ap.add_argument(
        "--supercritical-only",
        action="store_true",
        help="Only jobs with sweep_value ≥ report.supercritical_cutoff.",
    )
    ap.add_argument("--workers", default="auto", help="int or auto (default auto).")
    ap.add_argument("--limit", type=int, default=None, help="First N jobs (debug).")
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing bundle subdirs.",
    )
    ap.add_argument(
        "--snap-every",
        type=int,
        default=None,
        help="Override cfg snap_every (default: from YAML).",
    )
    ap.add_argument(
        "--veff-t-w",
        type=int,
        default=120,
        help="Rolling window for veff.npz (match Sprint 3 T3.2 default).",
    )
    args = ap.parse_args()

    e1_dir = args.e1_dir.resolve()
    cfg_path = args.config or (e1_dir / "config_used.yaml")
    if not cfg_path.exists():
        print(f"ERROR: missing {cfg_path}", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(cfg_path.read_text())
    snap_every = int(args.snap_every if args.snap_every is not None else cfg.get("snap_every", 10))
    raw = _load_raw_list(e1_dir)
    jobs = _enumerate_jobs(cfg, supercritical_only=args.supercritical_only, limit=args.limit)
    n_workers = _resolve_workers(args.workers)

    print(f"  e1_dir      : {e1_dir}")
    print(f"  config      : {cfg_path}")
    print(f"  jobs        : {len(jobs)}")
    print(f"  workers     : {n_workers}")
    print(f"  snap_every  : {snap_every}")
    print(f"  supercrit   : {args.supercritical_only}")

    cfg_path_str = str(cfg_path.resolve())
    e1_dir_str = str(e1_dir)
    payloads: List[Tuple[Any, ...]] = []
    for sv, job_seed in jobs:
        et = _lookup_event_t(raw, sv, job_seed) if raw else -1
        payloads.append(
            (
                cfg_path_str,
                sv,
                job_seed,
                et,
                e1_dir_str,
                snap_every,
                int(args.veff_t_w),
                bool(args.force),
            )
        )

    n_ok = n_skip = n_fail = 0
    if n_workers <= 1:
        for pl in payloads:
            r = _process_one(pl)
            st = r["status"]
            if st == "ok":
                n_ok += 1
            elif st == "skip":
                n_skip += 1
            else:
                n_fail += 1
                print(r.get("error", r), file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_process_one, pl): pl for pl in payloads}
            for fut in as_completed(futs):
                r = fut.result()
                st = r["status"]
                if st == "ok":
                    n_ok += 1
                elif st == "skip":
                    n_skip += 1
                else:
                    n_fail += 1
                    print(r.get("error", r), file=sys.stderr)

    print(f"done: ok={n_ok} skip={n_skip} fail={n_fail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
