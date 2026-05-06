#!/usr/bin/env python3
"""
Re-run one ABM trajectory and print Tessera2026 (AA-MI) alarm diagnostics.

raw_results.json does not store action arrays, so this script replays the
simulation for the chosen (substrate, sweep_value, job seed) using the same
RNG convention as MAGeomHerd/driver.run_single_trajectory:

    rng_seed = job_seed * 1000 + int(sweep_value * 100)

Example (one E2 N=200 job — expect several minutes of CPU time):

    python scripts/diagnose_tessera_alarm.py \\
        --results-dir MAGeomHerd/results/E2_n_scaling_N200 \\
        --substrate cws --sweep-value 1.8 --seed 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_cfg(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    import numpy as np
    from common.baselines.tessera2026 import Tessera2026Config, tessera2026_alarm
    from MAGeomHerd.experiments.E1_lead_time_headtohead import (
        normalize_agent_graph_cfg,
        run_one_trajectory,
    )

    def build_tessera_cfg(diag_yaml: dict, snap_every: int) -> Tessera2026Config:
        return Tessera2026Config(
            agent_graph_cfg=normalize_agent_graph_cfg(
                diag_yaml.get("agent_graph_cfg")),
            snap_every=int(snap_every),
            k_sigma=float(diag_yaml.get("k_sigma", 3.0)),
            direction=str(diag_yaml.get("direction", "up")),
        )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="If set, load config from <dir>/config_used.yaml unless --config given.",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML experiment config (defaults to --results-dir/config_used.yaml).",
    )
    ap.add_argument("--substrate", default="cws")
    ap.add_argument("--sweep-value", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True, help="Job seed index (CSV column).")
    args = ap.parse_args()

    if args.config is None:
        if args.results_dir is None:
            ap.error("Provide --config or --results-dir")
        args.config = args.results_dir / "config_used.yaml"
    cfg_path = args.config.resolve()
    if not cfg_path.is_file():
        raise SystemExit(f"config not found: {cfg_path}")

    cfg = _load_cfg(cfg_path)
    sub = args.substrate
    if sub not in cfg.get("substrates", {}):
        raise SystemExit(f"substrate {sub!r} not in config")
    if not cfg["substrates"][sub].get("enabled", False):
        raise SystemExit(f"substrate {sub!r} is disabled")

    tessera_yaml = (cfg.get("diagnostics") or {}).get("tessera2026")
    if not tessera_yaml or not tessera_yaml.get("enabled", False):
        raise SystemExit("diagnostics.tessera2026 missing or disabled in config")

    snap_every = int(cfg.get("snap_every", 50))
    tess_cfg = build_tessera_cfg(tessera_yaml, snap_every)

    rng_seed = int(args.seed) * 1000 + int(float(args.sweep_value) * 100)
    print(f"config: {cfg_path}")
    print(f"replay: substrate={sub} sweep_value={args.sweep_value} job_seed={args.seed} "
          f"-> rng_seed={rng_seed}")
    print(f"tessera: k_sigma={tess_cfg.k_sigma} direction={tess_cfg.direction!r} "
          f"snap_every={tess_cfg.snap_every}")
    print("running ABM (this can take a few minutes) …")

    traj = run_one_trajectory(
        seed=rng_seed,
        sub_cfg=cfg["substrates"][sub],
        sweep_value=float(args.sweep_value),
        ramp_cfg=cfg["ramp"],
    )
    actions = np.asarray(traj["actions"])
    baseline_T = int(traj["baseline_T"])
    event_t = int(traj["event_t"])
    print(f"trajectory: T={traj['T']} N={actions.shape[1]} baseline_T={baseline_T} "
          f"event_t={event_t}")

    res = tessera2026_alarm(actions, baseline_T, tess_cfg)
    t_traj = res["traj"]
    snap = np.asarray(t_traj["snap_times"], dtype=int)
    aa_mi = np.asarray(t_traj["aa_mi"], dtype=float)
    n_edges = np.asarray(t_traj["n_edges"], dtype=int)

    base_mask = snap < baseline_T
    post_mask = snap >= baseline_T
    base_vals = aa_mi[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    post_vals = aa_mi[post_mask]
    post_finite = post_vals[np.isfinite(post_vals)]

    print("\n--- tessera2026_alarm() ---")
    print(json.dumps({k: res[k] for k in res if k != "traj"}, indent=2, default=str))

    print("\n--- AA-MI trace (snap-aggregated) ---")
    print(f"snap_times: n={len(snap)} first={snap[0] if len(snap) else 'n/a'} "
          f"last={snap[-1] if len(snap) else 'n/a'}")
    print(f"finite aa_mi: total={int(np.sum(np.isfinite(aa_mi)))} / {len(aa_mi)}")
    print(f"baseline window snap count: {int(base_mask.sum())}")
    print(f"finite baseline aa_mi count: {len(base_vals)}  (need >= 4 for alarm logic)")
    if len(base_vals):
        print(f"baseline aa_mi: min={base_vals.min():.6g} max={base_vals.max():.6g} "
              f"mean={base_vals.mean():.6g} std(sample)={base_vals.std(ddof=1):.6g}")
    print(f"post-baseline finite aa_mi count: {len(post_finite)}")
    if len(post_finite):
        print(f"post-baseline aa_mi: min={post_finite.min():.6g} "
              f"max={post_finite.max():.6g} mean={post_finite.mean():.6g}")
    if len(n_edges):
        print(f"n_edges at snaps: min={int(n_edges.min())} max={int(n_edges.max())} "
              f"mean={n_edges.mean():.2f}")

    thr = res.get("threshold")
    alarm_t = int(res.get("alarm_t", -1))
    if res.get("degenerate"):
        print("\nReason: degenerate baseline (CV below tessera floor) -> alarm_t=-2.")
    elif alarm_t < 0:
        if len(base_vals) < 4:
            print("\nReason: fewer than 4 finite baseline AA-MI values -> alarm_t=-1.")
        elif np.isfinite(thr):
            thr_f = float(thr)
            crossed_at = None
            for i in range(len(snap)):
                if int(snap[i]) < baseline_T:
                    continue
                v = aa_mi[i]
                if not np.isfinite(v):
                    continue
                if tess_cfg.direction == "up" and v >= thr_f:
                    crossed_at = int(snap[i])
                    break
                if tess_cfg.direction == "down" and v <= thr_f:
                    crossed_at = int(snap[i])
                    break
            if crossed_at is not None:
                print(f"\nUnexpected: AA-MI crosses threshold at t={crossed_at} but "
                      f"alarm_t={alarm_t} (check tessera2026_alarm loop vs snap grid).")
            else:
                print(f"\nReason: threshold={thr_f:.6g} never crossed on post-baseline "
                      f"snapshots (direction={tess_cfg.direction!r}) -> alarm_t=-1.")
        else:
            print("\nReason: alarm_t=-1 with no usable threshold (see fields above).")


if __name__ == "__main__":
    main()
