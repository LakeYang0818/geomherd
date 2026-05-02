#!/usr/bin/env python3
"""
ORC profile script — pre-flight check before E1 quick mode.

Purpose: confirm that with the new (N=80, knn_k=10) settings, a single
ORC computation on an agent graph snapshot completes in < 1 second.
If it doesn't, the E1 quick mode will still be unworkable and we need
to debug ORC/sparsification before committing more compute.

Usage:
    python orc_profile.py
        # with default quick-mode parameters

    python orc_profile.py --N 100 --knn 15 --snaps 5
        # explore a different operating point

Outputs:
    - per-snapshot wall-clock timing (median + 95th percentile)
    - sanity check: kappa_bar should be roughly in [-0.5, 1.0]
    - estimated full E1-quick wall time

Exit codes:
    0  if median per-snapshot ORC < 1.0 s (green to run quick E1)
    1  if median per-snapshot ORC in [1.0, 5.0] s (slow but tolerable)
    2  if median per-snapshot ORC > 5.0 s (DO NOT RUN E1 — fix ORC first)
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

# Make sure we can import the project's common modules.
HERE = Path(__file__).resolve().parent
REPO_ROOT_CANDIDATES = [
    HERE,
    HERE.parent,
    HERE.parent.parent,
    Path.cwd(),
]
for cand in REPO_ROOT_CANDIDATES:
    if (cand / "common" / "geometry" / "agent_graph.py").exists():
        sys.path.insert(0, str(cand))
        break
else:
    print("[ERROR] could not locate `common/geometry/agent_graph.py`. "
          "Run this script from inside your geom-herd-traders-1 repo.")
    sys.exit(3)

import numpy as np  # noqa: E402

from common.geometry.agent_graph import (  # noqa: E402
    AgentGraphConfig,
    build_agent_graph,
    agent_graph_trajectory,
)
from common.geometry.ollivier_ricci import OllivierRicciCurvature  # noqa: E402
from common.geometry.pinch_points import PinchConfig, detect_pinch_points  # noqa: E402


def fake_action_stream(T: int, N: int, seed: int = 0) -> np.ndarray:
    """Synthetic action stream: first half independent, second half coordinated.
    Mirrors the agent_graph self-test stress profile."""
    rng = np.random.default_rng(seed)
    half = T // 2
    a1 = rng.choice([-1, 0, 1], size=(half, N))
    common = rng.choice([-1, 0, 1], size=(T - half, 1))
    a2 = np.where(
        rng.random((T - half, N)) < 0.7,
        np.tile(common, (1, N)),
        rng.choice([-1, 0, 1], size=(T - half, N)),
    )
    return np.concatenate([a1, a2], axis=0).astype(np.int8)


def profile_single_snapshot(actions: np.ndarray, t: int, cfg: AgentGraphConfig,
                             orc: OllivierRicciCurvature, pinch_cfg: PinchConfig
                             ) -> tuple[float, dict]:
    """Build graph at time t, compute ORC, run pinch detection. Time the whole thing."""
    t0 = time.perf_counter()
    G = build_agent_graph(actions, t, cfg)
    t1 = time.perf_counter()

    if G.number_of_edges() < 2:
        return time.perf_counter() - t0, {
            "n_edges": G.number_of_edges(),
            "build_s": t1 - t0,
            "orc_s": 0.0,
            "pinch_s": 0.0,
            "kappa_mean": float("nan"),
            "kappa_p": float("inf"),
        }

    curv = orc.compute(G)
    t2 = time.perf_counter()

    _, kp = detect_pinch_points(G, curv, pinch_cfg)
    t3 = time.perf_counter()

    # mean over canonicalized edges
    canon = {tuple(sorted([u, v])): k for (u, v), k in curv.items()}
    kappa_mean = float(np.mean(list(canon.values())))

    return t3 - t0, {
        "n_edges": G.number_of_edges(),
        "build_s": t1 - t0,
        "orc_s":   t2 - t1,
        "pinch_s": t3 - t2,
        "kappa_mean": kappa_mean,
        "kappa_p": float(kp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=80,
                    help="number of agents (matches quick.N_chen / N_noise)")
    ap.add_argument("--T", type=int, default=800,
                    help="trajectory length (matches quick.T)")
    ap.add_argument("--snap-every", type=int, default=100, dest="snap_every",
                    help="snapshot stride (matches quick.snap_every)")
    ap.add_argument("--knn", type=int, default=10,
                    help="knn_k for sparsification (matches quick.knn_k)")
    ap.add_argument("--window", type=int, default=100,
                    help="action_corr window length")
    ap.add_argument("--snaps", type=int, default=8,
                    help="how many snapshots to profile (timing average)")
    ap.add_argument("--full-traj", action="store_true",
                    help="instead of N timed snapshots, run full trajectory")
    args = ap.parse_args()

    print("=" * 68)
    print("ORC PROFILE — pre-flight check for E1 quick mode")
    print("=" * 68)
    print(f"  N agents      = {args.N}")
    print(f"  T steps       = {args.T}")
    print(f"  snap_every    = {args.snap_every}")
    print(f"  sparsify knn  = {args.knn}")
    print(f"  ag-corr window= {args.window}")
    print(f"  n_snapshots   = {args.snaps}")
    print()

    # Build action stream
    actions = fake_action_stream(args.T, args.N, seed=0)

    cfg = AgentGraphConfig(
        edge_semantic="action_corr",
        edge_weight="binary",
        window=args.window,
        sparsification="knn",
        knn_k=args.knn,
    )
    orc = OllivierRicciCurvature()
    pinch_cfg = PinchConfig()

    if args.full_traj:
        # Time the same code path E1 actually uses
        print("[trajectory mode] running agent_graph_trajectory() end-to-end")
        t0 = time.perf_counter()
        traj = agent_graph_trajectory(actions, snap_every=args.snap_every,
                                       cfg=cfg, orc=orc, pinch_cfg=pinch_cfg)
        elapsed = time.perf_counter() - t0
        n_snap = len(traj["snap_times"])
        per_snap = elapsed / max(n_snap, 1)
        print(f"  total elapsed     = {elapsed:.2f} s for {n_snap} snapshots")
        print(f"  per-snapshot mean = {per_snap:.3f} s")
        print(f"  kappa_bar median  = {np.nanmedian(traj['kappa_bar']):.4f}")
        print(f"  kappa_p min       = {np.min(traj['kappa_p']):.4f}")
        print(f"  n_edges median    = {int(np.median(traj['n_edges']))}")
        median_s = per_snap
    else:
        # Profile N independent snapshots at increasing t
        # so we cover both subcritical (small t) and supercritical (large t).
        ts = np.linspace(args.window + 1, args.T - 1, args.snaps).astype(int)

        timings = []
        details = []
        for ti, t in enumerate(ts):
            elapsed, info = profile_single_snapshot(
                actions, int(t), cfg, orc, pinch_cfg,
            )
            timings.append(elapsed)
            details.append(info)
            regime = "sub" if t < args.T // 2 else "sup"
            print(f"  [{ti+1}/{len(ts)}] t={t:4d} ({regime}) "
                  f"|E|={info['n_edges']:4d}  "
                  f"build={info['build_s']*1000:.0f}ms "
                  f"orc={info['orc_s']*1000:.0f}ms "
                  f"pinch={info['pinch_s']*1000:.0f}ms "
                  f"κ̄={info['kappa_mean']:+.3f} "
                  f"κ_p={info['kappa_p']:+.3f}")

        timings_arr = np.asarray(timings)
        median_s = float(np.median(timings_arr))
        p95_s = float(np.percentile(timings_arr, 95))
        print()
        print(f"  median per-snapshot = {median_s*1000:.0f} ms")
        print(f"  95th percentile     = {p95_s*1000:.0f} ms")

    # Sanity check on kappa_mean
    if args.full_traj:
        km = float(np.nanmedian(traj["kappa_bar"]))
    else:
        valid_km = [d["kappa_mean"] for d in details if np.isfinite(d["kappa_mean"])]
        km = float(np.median(valid_km)) if valid_km else float("nan")
    if np.isfinite(km) and not (-0.6 <= km <= 1.05):
        print(f"  ⚠ WARN: kappa_mean = {km:+.3f} outside expected [-0.5, 1.0]")
    else:
        print(f"  ✓ kappa_mean median = {km:+.3f} in expected range")

    # Estimate full E1-quick wall time
    n_seeds = 3
    n_sweep = 3
    n_substrate = 2
    n_agent_diag = 3  # τ_sing, κ_bar, Tessera all on agent graph
    n_corr_diag  = 3  # Srinivasan, Sandhu, Gong all on corr graph
    snaps_per_traj = max(1, args.T // args.snap_every)

    agent_total = (n_seeds * n_sweep * n_substrate
                   * n_agent_diag * snaps_per_traj * median_s)
    corr_total = (n_seeds * n_sweep * n_substrate
                  * n_corr_diag * snaps_per_traj * median_s * 0.1)
    abm_overhead = n_seeds * n_sweep * n_substrate * 5  # ~5s/trajectory ABM
    estimated_total_s = agent_total + corr_total + abm_overhead

    print()
    print("─" * 68)
    print("E1 quick-mode wall-time estimate (3 seeds × 3 sweep × 2 substrate)")
    print("─" * 68)
    print(f"  agent-graph ORC budget : {agent_total/60:.1f} min")
    print(f"  corr-graph  ORC budget : {corr_total/60:.1f} min")
    print(f"  ABM simulation budget  : {abm_overhead/60:.1f} min")
    print(f"  TOTAL ESTIMATED        : {estimated_total_s/60:.1f} min")
    print()

    # Decision
    if median_s < 1.0:
        print(f"  ✓ GREEN  median {median_s*1000:.0f} ms < 1000 ms  →  RUN E1 QUICK")
        sys.exit(0)
    elif median_s < 5.0:
        print(f"  ⚠ YELLOW median {median_s*1000:.0f} ms in [1, 5] s  →  "
              f"slow ({estimated_total_s/60:.0f} min) but tolerable")
        sys.exit(1)
    else:
        print(f"  ✗ RED    median {median_s*1000:.0f} ms > 5000 ms  →  "
              f"DO NOT RUN E1; reduce N or increase snap_every")
        sys.exit(2)


if __name__ == "__main__":
    main()
