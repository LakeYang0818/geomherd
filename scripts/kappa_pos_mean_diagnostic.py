#!/usr/bin/env python3
"""
kappa_pos_mean_diagnostic.py — does the sign-decomposed κ̄⁺_OR detector
actually beat the global κ̄_OR detector?

This is the single highest-leverage experiment to run before re-running v34d.
The paper §4.2 defines the headline upward-direction detector on κ̄⁺_OR (mean
over positively-curved edges only), but every result on disk uses κ̄_OR (the
global mean over all edges). Localized cliques of herding agents contribute
strongly to κ̄⁺_OR but get diluted in the global mean. If the recall gap is
large, this single change replaces the entire v34d herding-side row of Table 3
without any re-tuning.

Outputs:
    <out-dir>/diagnostic_summary.json
        - per-sweep recall, lead, CI for {kappa_bar, kappa_pos_mean, top_decile_mean}
        - paired Δ(lead) between the three signals on co-firing trajectories
    <out-dir>/diagnostic_per_traj.csv
    <out-dir>/diagnostic_traces/seed_NNN_sweep_X.YY.png  (optional, --plot)

Usage:
    python scripts/kappa_pos_mean_diagnostic.py \
        --cache-root MAGeomHerd/results/v34d_traces_cache \
        --out-dir   MAGeomHerd/results/v34d_kappa_pos_mean_diag

Note: this script needs the FULL agent graph + curvature trace per snapshot,
not just the cached `kappa_bar`. So it re-builds the graph from cached actions
(same path as beta_minus_detector_v2.py). Wall-clock ≈ similar to β_- run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _compute_three_signals(
    actions: np.ndarray,
    snap_every: int,
    agent_graph_cfg_dict: Dict[str, Any],
    top_decile_q: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Walk actions; at each snapshot return:
        kappa_bar      : mean over all edges (current paper headline detector)
        kappa_pos_mean : mean over κ_OR > 0 edges (the §4.2 'κ̄⁺_OR' signal)
        kappa_top_dec  : mean over κ_OR ≥ q90(κ_OR) edges (sensitivity test)

    A snapshot returns NaN for any signal whose subset is empty.
    """
    from common.geometry.agent_graph import build_agent_graph
    from common.geometry.ollivier_ricci import (
        OllivierRicciCurvature,
        compute_geometric_metrics,
    )
    from MAGeomHerd.experiments.E1_lead_time_headtohead import (
        normalize_agent_graph_cfg,
    )

    ag_cfg = normalize_agent_graph_cfg(agent_graph_cfg_dict)
    orc = OllivierRicciCurvature()
    T = int(actions.shape[0])

    snap_t: List[int] = []
    s_bar: List[float] = []
    s_pos: List[float] = []
    s_top: List[float] = []

    for t in range(0, T, snap_every):
        snap_t.append(t)
        G = build_agent_graph(actions, t, ag_cfg)
        if G.number_of_edges() < 2:
            s_bar.append(float("nan"))
            s_pos.append(float("nan"))
            s_top.append(float("nan"))
            continue
        m = compute_geometric_metrics(G, curvature_computer=orc)
        ks = np.asarray(m.get("kappa_distribution", []), dtype=np.float64)
        ks = ks[np.isfinite(ks)]
        if ks.size == 0:
            s_bar.append(float("nan"))
            s_pos.append(float("nan"))
            s_top.append(float("nan"))
            continue
        s_bar.append(float(np.mean(ks)))
        pos = ks[ks > 0]
        s_pos.append(float(np.mean(pos)) if pos.size > 0 else float("nan"))
        # Top-decile mean — sensitivity to localized cliques
        q = float(np.quantile(ks, top_decile_q))
        top = ks[ks >= q]
        s_top.append(float(np.mean(top)) if top.size > 0 else float("nan"))

    return (
        np.asarray(snap_t, dtype=np.int32),
        np.asarray(s_bar, dtype=np.float64),
        np.asarray(s_pos, dtype=np.float64),
        np.asarray(s_top, dtype=np.float64),
    )


def _detect_cusum_up(
    trace: np.ndarray,
    *,
    baseline_window: int,
    k_sigma: float,
    h_sigma: float,
) -> Optional[int]:
    """Plain one-sided CUSUM upward; returns trace index of first alarm."""
    from common.diagnostics.cusum_slope_detector import OneSidedCUSUM
    cusum = OneSidedCUSUM(
        direction="up",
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
    n = arr.size
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.median(arr[idx]))
    return {
        "median": float(np.median(arr)),
        "ci_lower": float(np.quantile(boot, 0.025)),
        "ci_upper": float(np.quantile(boot, 0.975)),
        "n": int(n),
    }


def _summarize_signal(rows: List[Dict[str, Any]], signal_key: str) -> Dict[str, Any]:
    """Produce per-sweep stratified + pooled-supercritical summary for one signal."""
    super_rows = [r for r in rows if r["supercritical"]]
    sub_rows = [r for r in rows if not r["supercritical"]]
    n_super = len(super_rows)
    n_sub = len(sub_rows)

    alarm_key = f"alarm_t_{signal_key}"
    lead_key = f"lead_t_{signal_key}"

    n_alarm_super_pre = sum(
        1 for r in super_rows
        if r[alarm_key] >= 0 and r["event_t"] >= 0 and r[alarm_key] <= r["event_t"]
    )
    n_alarm_sub = sum(1 for r in sub_rows if r[alarm_key] >= 0)

    recall = n_alarm_super_pre / max(n_super, 1)
    far_sub = (n_alarm_sub / n_sub) if n_sub > 0 else None

    leads_super = [r[lead_key] for r in super_rows if np.isfinite(r[lead_key])]
    boot = _bootstrap_median(leads_super)

    by_sweep: Dict[float, Dict[str, Any]] = defaultdict(lambda: {
        "n": 0, "n_alarm_pre": 0, "leads": []
    })
    for r in super_rows:
        s = float(r["sweep_value"])
        by_sweep[s]["n"] += 1
        if r[alarm_key] >= 0 and r["event_t"] >= 0 and r[alarm_key] <= r["event_t"]:
            by_sweep[s]["n_alarm_pre"] += 1
            if np.isfinite(r[lead_key]):
                by_sweep[s]["leads"].append(float(r[lead_key]))

    stratified = {}
    for s, d in sorted(by_sweep.items()):
        b = _bootstrap_median(d["leads"])
        stratified[f"{s:.2f}"] = {
            "n": d["n"],
            "n_alarm_pre_event": d["n_alarm_pre"],
            "recall": d["n_alarm_pre"] / max(d["n"], 1),
            "median_lead": b["median"],
            "ci_lower": b["ci_lower"],
            "ci_upper": b["ci_upper"],
            "n_lead": b["n"],
        }

    return {
        "n_super": n_super,
        "n_sub": n_sub,
        "n_alarm_super_pre": n_alarm_super_pre,
        "n_alarm_sub": n_alarm_sub,
        "recall_super": recall,
        "far_sub": far_sub,
        "median_lead_super": boot["median"],
        "ci_lower": boot["ci_lower"],
        "ci_upper": boot["ci_upper"],
        "n_lead": boot["n"],
        "stratified_by_sweep_value": stratified,
    }


def _paired_lead_diff(
    rows: List[Dict[str, Any]],
    signal_a: str,
    signal_b: str,
    n_boot: int = 5000,
    seed: int = 23,
) -> Dict[str, Any]:
    """Bootstrap median of (lead_a - lead_b) on supercritical trajectories
    where BOTH signals fired before the event. Positive = signal_a fires earlier."""
    pairs: List[float] = []
    for r in rows:
        if not r["supercritical"]:
            continue
        la = r[f"lead_t_{signal_a}"]
        lb = r[f"lead_t_{signal_b}"]
        if np.isfinite(la) and np.isfinite(lb):
            pairs.append(float(la - lb))
    if len(pairs) < 4:
        return {"n_paired": len(pairs), "median_diff": float("nan"),
                "ci_lower": float("nan"), "ci_upper": float("nan")}
    arr = np.asarray(pairs)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, arr.size, size=arr.size)
        boot[b] = float(np.median(arr[idx]))
    return {
        "n_paired": int(arr.size),
        "median_diff": float(np.median(arr)),
        "ci_lower": float(np.quantile(boot, 0.025)),
        "ci_upper": float(np.quantile(boot, 0.975)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--v34d-dir", type=Path, default=None)
    ap.add_argument("--baseline-snap-window", type=int, default=35)
    ap.add_argument("--k-sigma", type=float, default=0.5)
    ap.add_argument("--h-sigma", type=float, default=5.0)
    ap.add_argument("--super-cutoff", type=float, default=1.0)
    ap.add_argument("--top-decile-q", type=float, default=0.9)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    v34d_dir = Path(args.v34d_dir) if args.v34d_dir else (
        REPO_ROOT / "MAGeomHerd/results/E1_v34d_cws_binary"
    )
    cfg_path = v34d_dir / "config_used.yaml"
    if not cfg_path.exists():
        print(f"ERROR: v34d config not found at {cfg_path}", file=sys.stderr)
        return 2
    cfg = yaml.safe_load(cfg_path.read_text())
    snap_every = int(cfg.get("snap_every", 10))
    ag_cfg_dict = cfg["diagnostics"]["geomherd_kappa_bar"]["agent_graph_cfg"]

    files = sorted(args.cache_root.glob("seed_*_sweep_*.npz"))
    if not files:
        print(f"ERROR: no .npz files in cache at {args.cache_root}", file=sys.stderr)
        return 2

    rows: List[Dict[str, Any]] = []
    t0 = time.time()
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

        snap_t, s_bar, s_pos, s_top = _compute_three_signals(
            actions, snap_every, ag_cfg_dict,
            top_decile_q=args.top_decile_q,
        )

        a_bar = _detect_cusum_up(s_bar,
            baseline_window=args.baseline_snap_window,
            k_sigma=args.k_sigma, h_sigma=args.h_sigma)
        a_pos = _detect_cusum_up(s_pos,
            baseline_window=args.baseline_snap_window,
            k_sigma=args.k_sigma, h_sigma=args.h_sigma)
        a_top = _detect_cusum_up(s_top,
            baseline_window=args.baseline_snap_window,
            k_sigma=args.k_sigma, h_sigma=args.h_sigma)

        def _to_t(snap_idx):
            if snap_idx is None:
                return -1
            return int(snap_t[snap_idx])

        a_bar_t = _to_t(a_bar)
        a_pos_t = _to_t(a_pos)
        a_top_t = _to_t(a_top)

        def _lead(at):
            if event_t >= 0 and at >= 0 and at <= event_t:
                return float(event_t - at)
            return float("nan")

        rows.append({
            "seed": seed,
            "sweep_value": sv,
            "supercritical": (sv >= args.super_cutoff),
            "event_t": event_t,
            "alarm_t_kappa_bar": a_bar_t,
            "alarm_t_kappa_pos_mean": a_pos_t,
            "alarm_t_kappa_top_dec": a_top_t,
            "lead_t_kappa_bar": _lead(a_bar_t),
            "lead_t_kappa_pos_mean": _lead(a_pos_t),
            "lead_t_kappa_top_dec": _lead(a_top_t),
        })

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-3)
            eta = (len(files) - i - 1) / max(rate, 1e-3) / 60
            print(f"  [{i+1}/{len(files)}] {elapsed:.0f}s, "
                  f"{rate:.2f}/s, ETA≈{eta:.1f}min")

    print(f"\n  processed {len(rows)} trajectories")

    summary = {
        "n_trajectories": len(rows),
        "kappa_bar":       _summarize_signal(rows, "kappa_bar"),
        "kappa_pos_mean":  _summarize_signal(rows, "kappa_pos_mean"),
        "kappa_top_dec":   _summarize_signal(rows, "kappa_top_dec"),
        "paired_lead_diffs": {
            "kappa_pos_mean_minus_kappa_bar":
                _paired_lead_diff(rows, "kappa_pos_mean", "kappa_bar"),
            "kappa_top_dec_minus_kappa_bar":
                _paired_lead_diff(rows, "kappa_top_dec", "kappa_bar"),
            "kappa_top_dec_minus_kappa_pos_mean":
                _paired_lead_diff(rows, "kappa_top_dec", "kappa_pos_mean"),
        },
        "detector": {
            "kind": "OneSidedCUSUM up",
            "baseline_snap_window": args.baseline_snap_window,
            "k_sigma": args.k_sigma,
            "h_sigma": args.h_sigma,
        },
        "top_decile_q": args.top_decile_q,
    }

    sum_path = args.out_dir / "diagnostic_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"  wrote {sum_path}")

    csv_path = args.out_dir / "diagnostic_per_traj.csv"
    cols = ["seed", "sweep_value", "supercritical", "event_t",
            "alarm_t_kappa_bar", "alarm_t_kappa_pos_mean", "alarm_t_kappa_top_dec",
            "lead_t_kappa_bar", "lead_t_kappa_pos_mean", "lead_t_kappa_top_dec"]
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    print(f"  wrote {csv_path}")

    # ---- HEADLINE printout ----
    print("\n  ===== HEADLINE FIRE RATES & LEADS (supercritical pool) =====")
    for sig in ("kappa_bar", "kappa_pos_mean", "kappa_top_dec"):
        s = summary[sig]
        ml = s["median_lead_super"]
        ml_str = "  --" if not np.isfinite(ml) else f"{int(ml):>4}"
        ci_str = "[--, --]" if not np.isfinite(s["ci_lower"]) else \
                 f"[{int(s['ci_lower']):>4}, {int(s['ci_upper']):>4}]"
        far_str = "n/a" if s["far_sub"] is None else f"{s['far_sub']:.2f}"
        print(f"  {sig:>20}  recall={s['recall_super']:.3f}  "
              f"FAR_sub={far_str}  lead={ml_str} {ci_str}")

    print("\n  ===== STRATIFIED RECALL BY SWEEP VALUE =====")
    sweeps = sorted(summary["kappa_bar"]["stratified_by_sweep_value"].keys())
    print(f"  {'sweep':>6}  {'kappa_bar':>12}  {'kappa_pos_mean':>16}  {'kappa_top_dec':>16}")
    for s_str in sweeps:
        b = summary["kappa_bar"]["stratified_by_sweep_value"][s_str]["recall"]
        p = summary["kappa_pos_mean"]["stratified_by_sweep_value"][s_str]["recall"]
        t = summary["kappa_top_dec"]["stratified_by_sweep_value"][s_str]["recall"]
        print(f"  {s_str:>6}  {b:>12.3f}  {p:>16.3f}  {t:>16.3f}")

    print("\n  ===== PAIRED LEAD DIFF (kappa_pos_mean − kappa_bar, super only) =====")
    pd = summary["paired_lead_diffs"]["kappa_pos_mean_minus_kappa_bar"]
    if np.isfinite(pd["median_diff"]):
        print(f"  median Δ = {pd['median_diff']:.0f}  "
              f"CI [{pd['ci_lower']:.0f}, {pd['ci_upper']:.0f}]  n_paired={pd['n_paired']}")
        if pd["ci_lower"] > 0:
            print("  → κ̄⁺_OR fires EARLIER than κ̄_OR (CI excludes 0). "
                  "RECOMMENDATION: switch headline detector to kappa_pos_mean.")
        elif pd["ci_upper"] < 0:
            print("  → κ̄⁺_OR fires LATER than κ̄_OR (CI excludes 0). "
                  "RECOMMENDATION: keep kappa_bar; the sign-decomp story needs rework.")
        else:
            print("  → CI includes 0. No clear winner; decide by recall column above.")
    else:
        print(f"  insufficient paired observations ({pd['n_paired']})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
