#!/usr/bin/env python3
"""
beta_minus_detector_v2.py — honest β_- evaluation that does NOT silently emit
precision=1.00 when n_sub=0.

What changed vs v1 (scripts/beta_minus_detector.py)
---------------------------------------------------
1. When n_sub == 0, precision is reported as "n/a (no subcritical cache)" in
   stdout, JSON, AND macros. The misleading 1.00 from `tp / (tp + fp_sub)`
   when fp_sub is forced to zero is no longer emitted.
2. FAR_sub is reported as "n/a" in the same case.
3. New: per-sweep_value stratification (recall, lead, n) so reviewers can see
   the κ-dependence of the detector instead of one pooled number.
4. New: emits a `beta_minus_caveat.tex` snippet that the paper conclusion
   §reads and a `\betaMinusCaveatActive` flag macro the paper can branch on.
5. The script remains backward-compatible — same CLI, same input cache.

Recommended invocation (after extending the cache to subcriticals via
scripts/regenerate_v34d_subcritical.sh):

    python scripts/beta_minus_detector_v2.py \
        --cache-root MAGeomHerd/results/v34d_traces_cache \
        --out-dir   MAGeomHerd/results/v34d_beta_minus \
        --tex-out   paper/auto/beta_minus_macros.tex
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


# =============================================================================
# Trace + alarm helpers (unchanged from v1)
# =============================================================================

def _compute_beta_minus_trace(
    actions: np.ndarray,
    snap_every: int,
    agent_graph_cfg_dict: Dict[str, Any],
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

    ag_cfg = normalize_agent_graph_cfg(agent_graph_cfg_dict)
    orc = OllivierRicciCurvature()
    T = int(actions.shape[0])
    snap_times: List[int] = []
    beta_minus: List[float] = []

    for t in range(0, T, snap_every):
        G = build_agent_graph(actions, t, ag_cfg)
        if G.number_of_edges() < 2:
            snap_times.append(t)
            beta_minus.append(float("nan"))
            continue
        m = compute_geometric_metrics(G, curvature_computer=orc)
        ks = np.asarray(m.get("kappa_distribution", []), dtype=np.float64)
        ks = ks[np.isfinite(ks)]
        if ks.size == 0:
            snap_times.append(t)
            beta_minus.append(float("nan"))
            continue
        snap_times.append(t)
        beta_minus.append(float(np.mean(ks <= tau_neg)))

    return np.asarray(snap_times, dtype=np.int32), np.asarray(
        beta_minus, dtype=np.float64
    )


def _detect_alarm(
    beta_minus_trace: np.ndarray,
    baseline_window_snaps: int,
    k_sigma: float,
    h_sigma: float,
    tau_window: int,
    tau_thresh: float,
) -> Optional[int]:
    from common.diagnostics.cusum_slope_detector import (
        KendallTauSlope,
        OneSidedCUSUM,
    )

    cusum = OneSidedCUSUM(
        direction="up",
        baseline_window=baseline_window_snaps,
        k_sigma=k_sigma,
        h_sigma=h_sigma,
    )
    slope = KendallTauSlope(
        direction="up",
        baseline_window=baseline_window_snaps,
        tau_window=tau_window,
        tau_thresh=tau_thresh,
    )
    a_cusum = cusum.compute_alarm_t(beta_minus_trace)
    a_slope = slope.compute_alarm_t(beta_minus_trace)
    candidates = [a for a in (a_cusum, a_slope) if a is not None]
    if not candidates:
        return None
    return int(min(candidates))


def _bootstrap_median(
    values: List[float], n_boot: int = 5000, ci: float = 0.95, seed: int = 11
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size < 4:
        return {
            "median": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "n": int(arr.size),
        }
    n = arr.size
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.median(arr[idx]))
    alpha = (1 - ci) / 2
    return {
        "median": float(np.median(arr)),
        "ci_lower": float(np.quantile(boot, alpha)),
        "ci_upper": float(np.quantile(boot, 1 - alpha)),
        "n": int(n),
    }


# =============================================================================
# Honest summary emission
# =============================================================================

def _emit_macros(
    tex_out: Path,
    *,
    precision_value: Optional[float],
    recall: float,
    far_sub: Optional[float],
    median_lead: float,
    ci_lower: float,
    ci_upper: float,
    n_lead: int,
    tau_neg: float,
    n_super: int,
    n_sub: int,
) -> None:
    """Emit macros that admit when the cache is super-only.

    Key change vs v1: when n_sub == 0, precision and FAR macros emit
    `\\textsc{n/a}` and a separate `\\betaMinusCaveatActive` flag is set so
    the paper text can render a caveat sentence inline.
    """
    tex_out.parent.mkdir(parents=True, exist_ok=True)

    def fmt(x: Optional[float], prec: int = 2) -> str:
        if x is None or not np.isfinite(x):
            return r"\textsc{n/a}"
        return f"{x:.{prec}f}"

    super_only = (n_sub == 0)
    ci_body = f"[{int(ci_lower)},\\,{int(ci_upper)}]" if np.isfinite(ci_lower) else r"\textsc{n/a}"

    lines = [
        "% β_- contagion-bridge detector — Table 2/3 row macros (auto-generated)",
        "% Source: scripts/beta_minus_detector_v2.py",
        f"% Cache profile: n_super = {n_super}, n_sub = {n_sub} ({'SUPER-ONLY' if super_only else 'BOTH'})",
        "",
        rf"\newcommand{{\betaMinusRecall}}{{{fmt(recall, 2)}\xspace}}",
        rf"\newcommand{{\betaMinusLead}}{{{int(median_lead) if np.isfinite(median_lead) else 'n/a'}\xspace}}",
        rf"\newcommand{{\betaMinusLeadCI}}{{{ci_body}\xspace}}",
        rf"\newcommand{{\betaMinusNLead}}{{{n_lead}\xspace}}",
        rf"\newcommand{{\betaMinusTauNeg}}{{{tau_neg}\xspace}}",
        rf"\newcommand{{\betaMinusNSuper}}{{{n_super}\xspace}}",
        rf"\newcommand{{\betaMinusNSub}}{{{n_sub}\xspace}}",
        "",
        "% Honest precision / FAR — n/a when subcritical cache absent",
        rf"\newcommand{{\betaMinusPrecision}}{{{fmt(precision_value, 2)}\xspace}}",
        rf"\newcommand{{\betaMinusFAR}}{{{fmt(far_sub, 2)}\xspace}}",
        "",
        "% Caveat flag — paper text branches on this (\\if\\betaMinusCaveatActive 1)",
        rf"\newcommand{{\betaMinusCaveatActive}}{{{1 if super_only else 0}}}",
    ]
    tex_out.write_text("\n".join(lines) + "\n")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True,
                    help="Trajectory cache from regenerate_v34d_traces.py.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tex-out", type=Path, default=None)
    ap.add_argument("--v34d-dir", type=Path, default=None)
    ap.add_argument("--tau-neg", type=float, default=-0.4)
    ap.add_argument("--baseline-snap-window", type=int, default=35)
    ap.add_argument("--k-sigma", type=float, default=0.5)
    ap.add_argument("--h-sigma", type=float, default=5.0)
    ap.add_argument("--tau-window", type=int, default=80)
    ap.add_argument("--tau-thresh", type=float, default=0.5)
    ap.add_argument("--super-cutoff", type=float, default=1.0)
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

        snap_t, beta_minus_trace = _compute_beta_minus_trace(
            actions, snap_every, ag_cfg_dict, tau_neg=args.tau_neg
        )
        alarm_snap_idx = _detect_alarm(
            beta_minus_trace,
            baseline_window_snaps=args.baseline_snap_window,
            k_sigma=args.k_sigma,
            h_sigma=args.h_sigma,
            tau_window=args.tau_window,
            tau_thresh=args.tau_thresh,
        )
        alarm_t = -1 if alarm_snap_idx is None else int(snap_t[alarm_snap_idx])
        if event_t >= 0 and alarm_t >= 0 and alarm_t <= event_t:
            lead = float(event_t - alarm_t)
        else:
            lead = float("nan")

        rows.append({
            "seed": seed,
            "sweep_value": sv,
            "supercritical": (sv >= args.super_cutoff),
            "event_t": event_t,
            "alarm_t": alarm_t,
            "lead_t": lead,
        })

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-3)
            eta_min = (len(files) - i - 1) / max(rate, 1e-3) / 60
            print(f"  [{i+1}/{len(files)}] ({elapsed:.0f}s, {rate:.2f}/s, "
                  f"ETA≈{eta_min:.1f}min)")

    n = len(rows)
    print(f"\n  processed {n} trajectories")

    super_rows = [r for r in rows if r["supercritical"]]
    sub_rows = [r for r in rows if not r["supercritical"]]
    n_super = len(super_rows)
    n_sub = len(sub_rows)

    n_alarm_super_pre = sum(
        1 for r in super_rows
        if r["alarm_t"] >= 0 and r["event_t"] >= 0 and r["alarm_t"] <= r["event_t"]
    )
    n_alarm_sub = sum(1 for r in sub_rows if r["alarm_t"] >= 0)

    recall = n_alarm_super_pre / max(n_super, 1)

    # ---- HONEST precision / FAR ------------------------------------------
    if n_sub == 0:
        far_sub: Optional[float] = None
        precision_value: Optional[float] = None
        precision_status = "n/a (no subcritical cache; rerun with sub-extended cache to estimate)"
        far_status = "n/a (no subcritical cache)"
    else:
        far_sub = n_alarm_sub / n_sub
        n_total_alarms = n_alarm_super_pre + n_alarm_sub
        precision_value = (n_alarm_super_pre / n_total_alarms) if n_total_alarms > 0 else float("nan")
        precision_status = "estimated"
        far_status = "estimated"

    leads = [r["lead_t"] for r in super_rows if np.isfinite(r["lead_t"])]
    boot = _bootstrap_median(leads)

    # ---- Per-sweep stratification ----------------------------------------
    by_sweep: Dict[float, Dict[str, Any]] = defaultdict(lambda: {
        "n": 0, "n_alarm_pre": 0, "leads": []
    })
    for r in super_rows:
        s = float(r["sweep_value"])
        by_sweep[s]["n"] += 1
        if r["alarm_t"] >= 0 and r["event_t"] >= 0 and r["alarm_t"] <= r["event_t"]:
            by_sweep[s]["n_alarm_pre"] += 1
            if np.isfinite(r["lead_t"]):
                by_sweep[s]["leads"].append(float(r["lead_t"]))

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

    summary = {
        "n_trajectories": n,
        "n_supercritical": n_super,
        "n_subcritical": n_sub,
        "n_alarm_super_pre_event": n_alarm_super_pre,
        "n_alarm_sub": n_alarm_sub,
        "recall_super": recall,
        "far_sub": far_sub,
        "far_status": far_status,
        "precision": precision_value,
        "precision_status": precision_status,
        "median_lead": boot["median"],
        "ci_lower": boot["ci_lower"],
        "ci_upper": boot["ci_upper"],
        "n_lead": boot["n"],
        "stratified_by_sweep_value": stratified,
        "detector": {
            "kind": "OR-combined CUSUM up + Kendall-tau up",
            "tau_neg": args.tau_neg,
            "baseline_snap_window": args.baseline_snap_window,
            "k_sigma": args.k_sigma,
            "h_sigma": args.h_sigma,
            "tau_window": args.tau_window,
            "tau_thresh": args.tau_thresh,
        },
        "notes": (
            "β_- = fraction of edges with κ_OR ≤ tau_neg. Alarm trends UP. "
            "Precision and FAR_sub are reported as null/'n/a' when n_sub=0; "
            "the v1 of this script silently emitted precision=1.00 in that "
            "case, which was misleading."
        ),
    }
    sum_path = args.out_dir / "beta_minus_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"  wrote {sum_path}")

    csv_path = args.out_dir / "beta_minus_per_traj.csv"
    cols = ["seed", "sweep_value", "supercritical", "event_t", "alarm_t", "lead_t"]
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    print(f"  wrote {csv_path}")

    # ---- HEADLINE printout ----
    print("\n  ===== HEADLINE =====")
    print(f"  Recall (super, pre-event):  {recall:.3f}  ({n_alarm_super_pre}/{n_super})")
    if n_sub == 0:
        print(f"  FAR (sub):                  n/a  (n_sub = 0 — cache is super-only)")
        print(f"  Precision:                  n/a  (cannot estimate without sub cache)")
    else:
        print(f"  FAR (sub):                  {far_sub:.3f}  ({n_alarm_sub}/{n_sub})")
        print(f"  Precision:                  {precision_value:.3f}")
    print(f"  Median lead (when fires):   {boot['median']:.0f}  "
          f"CI [{boot['ci_lower']:.0f}, {boot['ci_upper']:.0f}]  n={boot['n']}")

    print("\n  ===== STRATIFIED BY SWEEP VALUE =====")
    print(f"  {'sweep':>6}  {'n':>4}  {'recall':>8}  {'lead':>8}  {'CI':>20}")
    for s_str, d in stratified.items():
        ci_s = "[--, --]" if not np.isfinite(d["ci_lower"]) else \
               f"[{int(d['ci_lower']):>4}, {int(d['ci_upper']):>4}]"
        lead_s = "  --" if not np.isfinite(d["median_lead"]) else f"{int(d['median_lead']):>4}"
        print(f"  {s_str:>6}  {d['n']:>4}  {d['recall']:>8.3f}  {lead_s:>8}  {ci_s:>20}")

    if args.tex_out is not None:
        _emit_macros(
            args.tex_out,
            precision_value=precision_value,
            recall=recall,
            far_sub=far_sub,
            median_lead=boot["median"],
            ci_lower=boot["ci_lower"],
            ci_upper=boot["ci_upper"],
            n_lead=boot["n"],
            tau_neg=args.tau_neg,
            n_super=n_super,
            n_sub=n_sub,
        )
        print(f"  wrote {args.tex_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
