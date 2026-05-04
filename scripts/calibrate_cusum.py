#!/usr/bin/env python3
"""
calibrate_cusum.py — App. B operating-point sweep for the CUSUM detector.

Sweeps (k_sigma, h_sigma) over a 2-D grid, evaluates each (recall, conditional
lead, FAR) on the cached v34d trajectories, and emits:

    <out-dir>/calibration_summary.json   — full grid results
    <out-dir>/calibration_table.tex      — App. B Table N
    <out-dir>/calibration_recall_lead.png  — plot of recall vs conditional lead

This script reads the cached v34d traces (no re-simulation required). Wall-clock
~30 minutes on a laptop with default grid (5×5 = 25 cells × ~250 trajectories).

The "headline operating point" is reported as the (k, h) cell with the highest
geometric mean of recall and (lead / max_lead), conditional on FAR ≤ 0.10.
This is the empirical analog of the mean-time-to-false-alarm (ARL_0) framing
used in Page (1954).

Usage:
    python scripts/calibrate_cusum.py \\
        --cache-root MAGeomHerd/results/v34d_traces_cache \\
        --out-dir   MAGeomHerd/results/v34d_calibration_sweep \\
        --tex-out   paper/auto/calibration_sweep.tex \\
        --signal    kappa_pos_mean    # or kappa_bar / beta_minus

Default signal is `kappa_bar` (matches the headline detector). For App. B you
likely want to sweep on `kappa_pos_mean` once Priority 0 confirms it's the
better signal.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# =============================================================================
# Signal extraction
# =============================================================================

def _compute_signal(
    actions: np.ndarray,
    snap_every: int,
    ag_cfg_dict: Dict[str, Any],
    signal_kind: str,
    tau_neg: float = -0.4,
) -> Tuple[np.ndarray, np.ndarray]:
    from common.geometry.agent_graph import build_agent_graph
    from common.geometry.ollivier_ricci import (
        OllivierRicciCurvature,
        compute_geometric_metrics,
    )
    from MAGeomHerd.experiments.E1_lead_time_headtohead import (
        normalize_agent_graph_cfg,
    )

    ag_cfg = normalize_agent_graph_cfg(ag_cfg_dict)
    orc = OllivierRicciCurvature()
    T = int(actions.shape[0])
    snap_t: List[int] = []
    sig: List[float] = []

    for t in range(0, T, snap_every):
        snap_t.append(t)
        G = build_agent_graph(actions, t, ag_cfg)
        if G.number_of_edges() < 2:
            sig.append(float("nan"))
            continue
        m = compute_geometric_metrics(G, curvature_computer=orc)
        ks = np.asarray(m.get("kappa_distribution", []), dtype=np.float64)
        ks = ks[np.isfinite(ks)]
        if ks.size == 0:
            sig.append(float("nan"))
            continue
        if signal_kind == "kappa_bar":
            sig.append(float(np.mean(ks)))
        elif signal_kind == "kappa_pos_mean":
            pos = ks[ks > 0]
            sig.append(float(np.mean(pos)) if pos.size > 0 else float("nan"))
        elif signal_kind == "beta_minus":
            sig.append(float(np.mean(ks <= tau_neg)))
        else:
            raise ValueError(f"unknown signal_kind: {signal_kind}")

    return (np.asarray(snap_t, dtype=np.int32),
            np.asarray(sig, dtype=np.float64))


def _detect_alarm(
    trace: np.ndarray,
    *,
    direction: str,
    baseline_window: int,
    k_sigma: float,
    h_sigma: float,
) -> Optional[int]:
    from common.diagnostics.cusum_slope_detector import OneSidedCUSUM
    cusum = OneSidedCUSUM(
        direction=direction,
        baseline_window=baseline_window,
        k_sigma=k_sigma,
        h_sigma=h_sigma,
    )
    return cusum.compute_alarm_t(trace)


def _bootstrap_median(values: List[float], n_boot: int = 5000, seed: int = 11):
    rng = np.random.default_rng(seed)
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size < 4:
        return {"median": float("nan"), "ci_lower": float("nan"),
                "ci_upper": float("nan"), "n": int(arr.size)}
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, arr.size, size=arr.size)
        boot[b] = float(np.median(arr[idx]))
    return {
        "median": float(np.median(arr)),
        "ci_lower": float(np.quantile(boot, 0.025)),
        "ci_upper": float(np.quantile(boot, 0.975)),
        "n": int(arr.size),
    }


# =============================================================================
# Sweep
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tex-out", type=Path, default=None)
    ap.add_argument("--v34d-dir", type=Path, default=None)
    ap.add_argument("--signal", default="kappa_bar",
                    choices=["kappa_bar", "kappa_pos_mean", "beta_minus"])
    ap.add_argument("--direction", default="up", choices=["up", "down"])
    ap.add_argument("--super-cutoff", type=float, default=1.0)
    ap.add_argument("--baseline-snap-window", type=int, default=35)
    ap.add_argument("--k-sigmas", type=float, nargs="+",
                    default=[0.25, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--h-sigmas", type=float, nargs="+",
                    default=[3.0, 4.0, 5.0, 6.0, 8.0])
    ap.add_argument("--max-far", type=float, default=0.10,
                    help="Headline operating point requires FAR ≤ this")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    v34d_dir = Path(args.v34d_dir) if args.v34d_dir else (
        REPO_ROOT / "MAGeomHerd/results/E1_v34d_cws_binary"
    )
    cfg = yaml.safe_load((v34d_dir / "config_used.yaml").read_text())
    snap_every = int(cfg.get("snap_every", 10))
    ag_cfg_dict = cfg["diagnostics"]["geomherd_kappa_bar"]["agent_graph_cfg"]

    files = sorted(args.cache_root.glob("seed_*_sweep_*.npz"))
    if not files:
        print(f"ERROR: no .npz files in cache at {args.cache_root}", file=sys.stderr)
        return 2

    # Stage 1: compute the signal trace once per trajectory (expensive part)
    print(f"  Stage 1: computing {args.signal} traces for {len(files)} trajectories")
    t0 = time.time()
    traces: List[Dict[str, Any]] = []
    for i, f in enumerate(files):
        try:
            parts = f.stem.split("_")
            seed = int(parts[1])
            sv = float(parts[3])
        except Exception:
            continue
        with np.load(f) as Z:
            actions = np.asarray(Z["actions"])
            event_t = int(Z["event_t"]) if "event_t" in Z else -1

        snap_t, sig = _compute_signal(
            actions, snap_every, ag_cfg_dict, args.signal,
        )
        traces.append({
            "seed": seed,
            "sweep_value": sv,
            "supercritical": (sv >= args.super_cutoff),
            "event_t": event_t,
            "snap_t": snap_t,
            "trace": sig,
        })

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-3)
            eta = (len(files) - i - 1) / max(rate, 1e-3) / 60
            print(f"    [{i+1}/{len(files)}] {elapsed:.0f}s  ETA≈{eta:.1f}min")

    # Stage 2: sweep (k, h) and run alarm on each cached trace (cheap)
    print(f"\n  Stage 2: sweeping {len(args.k_sigmas)} × {len(args.h_sigmas)} = "
          f"{len(args.k_sigmas) * len(args.h_sigmas)} cells over {len(traces)} traces")

    cells: List[Dict[str, Any]] = []
    for k_sigma in args.k_sigmas:
        for h_sigma in args.h_sigmas:
            super_alarms = 0
            super_total = 0
            sub_alarms = 0
            sub_total = 0
            leads_super: List[float] = []
            for tr in traces:
                a_idx = _detect_alarm(
                    tr["trace"], direction=args.direction,
                    baseline_window=args.baseline_snap_window,
                    k_sigma=k_sigma, h_sigma=h_sigma,
                )
                a_t = -1 if a_idx is None else int(tr["snap_t"][a_idx])

                if tr["supercritical"]:
                    super_total += 1
                    if a_t >= 0 and tr["event_t"] >= 0 and a_t <= tr["event_t"]:
                        super_alarms += 1
                        leads_super.append(float(tr["event_t"] - a_t))
                else:
                    sub_total += 1
                    if a_t >= 0:
                        sub_alarms += 1

            recall = super_alarms / max(super_total, 1)
            far_sub = sub_alarms / max(sub_total, 1) if sub_total > 0 else None
            boot = _bootstrap_median(leads_super)
            cells.append({
                "k_sigma": float(k_sigma),
                "h_sigma": float(h_sigma),
                "n_super": super_total,
                "n_sub": sub_total,
                "n_alarm_super_pre": super_alarms,
                "n_alarm_sub": sub_alarms,
                "recall_super": recall,
                "far_sub": far_sub,
                "median_lead": boot["median"],
                "ci_lower": boot["ci_lower"],
                "ci_upper": boot["ci_upper"],
                "n_lead": boot["n"],
            })

    # Headline operating point: argmax(recall × normalized_lead) s.t. FAR ≤ max_far
    valid_cells = [c for c in cells
                   if (c["far_sub"] is None or c["far_sub"] <= args.max_far)
                   and np.isfinite(c["median_lead"])]
    if valid_cells:
        max_lead = max(c["median_lead"] for c in valid_cells)
        for c in cells:
            if (c["far_sub"] is None or c["far_sub"] <= args.max_far) \
                    and np.isfinite(c["median_lead"]) and max_lead > 0:
                c["score"] = float(c["recall_super"] *
                                    (c["median_lead"] / max_lead)) ** 0.5
            else:
                c["score"] = float("nan")
        headline = max(cells, key=lambda c: c.get("score") or 0.0)
    else:
        headline = None
        for c in cells:
            c["score"] = float("nan")

    summary = {
        "signal": args.signal,
        "direction": args.direction,
        "k_sigmas": list(args.k_sigmas),
        "h_sigmas": list(args.h_sigmas),
        "baseline_snap_window": args.baseline_snap_window,
        "max_far_for_headline": args.max_far,
        "n_trajectories": len(traces),
        "headline_operating_point": (
            {"k_sigma": headline["k_sigma"], "h_sigma": headline["h_sigma"],
             "recall": headline["recall_super"], "lead": headline["median_lead"],
             "far": headline["far_sub"]} if headline else None
        ),
        "cells": cells,
    }
    out_json = args.out_dir / "calibration_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n  wrote {out_json}")

    # ---- Headline printout ----
    print("\n  ===== HEADLINE GRID =====")
    print(f"  signal: {args.signal}, direction: {args.direction}, "
          f"baseline_snap_window: {args.baseline_snap_window}")
    print(f"  {'k_σ':>5}  {'h_σ':>5}  {'recall':>7}  {'FAR':>6}  "
          f"{'lead':>5}  {'CI':>16}  {'score':>6}")
    for c in cells:
        far_s = "n/a" if c["far_sub"] is None else f"{c['far_sub']:.2f}"
        lead_s = "  --" if not np.isfinite(c["median_lead"]) else f"{int(c['median_lead']):>4}"
        ci_s = "[--, --]" if not np.isfinite(c["ci_lower"]) else \
               f"[{int(c['ci_lower']):>4}, {int(c['ci_upper']):>4}]"
        score_s = f"{c.get('score') or 0:.2f}" if np.isfinite(c.get("score") or 0) else "n/a"
        flag = "  ←" if c is headline else ""
        print(f"  {c['k_sigma']:>5.2f}  {c['h_sigma']:>5.1f}  "
              f"{c['recall_super']:>7.3f}  {far_s:>6}  {lead_s:>5}  {ci_s:>16}  "
              f"{score_s:>6}{flag}")

    # ---- LaTeX table ----
    if args.tex_out is not None:
        args.tex_out.parent.mkdir(parents=True, exist_ok=True)
        headline_comment = (
            f"% headline = (k_sigma={headline['k_sigma']}, h_sigma={headline['h_sigma']})"
            if headline else "% headline = none (no valid cell)"
        )
        lines = [
            r"% App. B operating-point sweep — auto-generated by calibrate_cusum.py",
            f"% signal = {args.signal}, direction = {args.direction}, "
            f"baseline_snap_window = {args.baseline_snap_window}",
            headline_comment,
            "",
            r"\begin{tabular}{rrcccc}",
            r"\toprule",
            r"$k_\sigma$ & $h_\sigma$ & Recall & FAR & Lead (med.) & 95\% CI \\",
            r"\midrule",
        ]
        for c in cells:
            far_s = "n/a" if c["far_sub"] is None else f"{c['far_sub']:.2f}"
            lead_s = "n/a" if not np.isfinite(c["median_lead"]) else f"{int(c['median_lead'])}"
            ci_s = r"\textsc{n/a}" if not np.isfinite(c["ci_lower"]) else \
                   f"[{int(c['ci_lower'])}, {int(c['ci_upper'])}]"
            star = r"\textsuperscript{$\star$}" if c is headline else ""
            lines.append(
                f"  {c['k_sigma']:.2f} & {c['h_sigma']:.1f} & "
                f"{c['recall_super']:.2f}{star} & {far_s} & {lead_s} & {ci_s} \\\\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        args.tex_out.write_text("\n".join(lines) + "\n")
        print(f"  wrote {args.tex_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
