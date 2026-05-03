#!/usr/bin/env python3
"""
scheffer_triplet.py — Scheffer (2009) critical-slowing-down indicators
on the regenerated v34d κ̄_OR(t) traces.

Three rolling indicators on the κ̄_OR(t) signal:
  1. Lag-1 autocorrelation — should rise toward 1 near a tipping point.
  2. Variance               — should rise as the system loses resilience.
  3. Skewness               — third moment, captures asymmetric responses.

Per-trajectory protocol:
  - Roll a window of length W (default 50 snapshots) along the κ̄_OR trace.
  - For each window, compute (AC1, var, skew) of κ̄_OR.
  - Pre-event slope = OLS slope of the indicator across windows BEFORE
    event_t, normalized by its baseline std (so it reads as # of σ).
  - "Co-fires with GeomHerd alarm" if the three slope-z scores exceed
    +0.05σ in the same direction predicted by Scheffer 2009.

Cross-trajectory: report fraction of supercritical trajectories where
all three indicators co-fire. This is the §5.scheffer-sanity headline.

Inputs : cache built by regenerate_v34d_traces.py.
Outputs:
    <out-dir>/per_traj_scheffer.csv
    <out-dir>/summary.json
    paper/auto/scheffer_macros.tex

Usage:
    python scripts/scheffer_triplet.py \\
        --cache-root MAGeomHerd/results/v34d_traces_cache \\
        --out-dir   MAGeomHerd/results/v34d_scheffer \\
        --tex-out   paper/auto/scheffer_macros.tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _rolling_indicators(x: np.ndarray, window: int) -> Dict[str, np.ndarray]:
    """Per-window (AC1, var, skew); index = right edge of window."""
    n = len(x)
    if n < window + 2:
        return {
            "ac1": np.array([]),
            "var": np.array([]),
            "skew": np.array([]),
            "right_edge": np.array([], dtype=int),
        }
    ac1, var, skew, idx = [], [], [], []
    for r in range(window, n):
        w = x[r - window : r]
        finite = np.isfinite(w)
        if finite.sum() < window // 2:
            continue
        wf = w[finite]
        if wf.size < 4:
            continue
        m = float(wf.mean())
        s = float(wf.std(ddof=1))
        if s < 1e-12:
            continue
        a = wf[:-1] - m
        b = wf[1:] - m
        denom = float(((wf - m) ** 2).sum())
        ac1.append(float((a * b).sum() / denom) if denom > 0 else float("nan"))
        var.append(s**2)
        g1 = float(((wf - m) ** 3).mean() / (s**3 + 1e-12))
        skew.append(g1)
        idx.append(r)
    return {
        "ac1": np.array(ac1),
        "var": np.array(var),
        "skew": np.array(skew),
        "right_edge": np.array(idx, dtype=int),
    }


def _ols_slope(y: np.ndarray) -> float:
    """OLS slope of y vs index, normalized by std(y) for a unitless effect."""
    if y.size < 4:
        return float("nan")
    finite = np.isfinite(y)
    if finite.sum() < 4:
        return float("nan")
    yy = y[finite]
    xx = np.arange(yy.size, dtype=float)
    a = np.column_stack([np.ones_like(xx), xx])
    try:
        beta = np.linalg.lstsq(a, yy, rcond=None)[0]
    except np.linalg.LinAlgError:
        return float("nan")
    s = float(np.std(yy))
    return float(beta[1]) / (s + 1e-12)


def _process_one(
    npz_path: Path, window: int, snap_every: int
) -> Optional[Dict[str, Any]]:
    del snap_every  # reserved for future alignment checks
    try:
        with np.load(npz_path) as Z:
            kbar = np.asarray(Z["kappa_bar"], dtype=float)
            snap_t = np.asarray(Z["snap_times"], dtype=int)
            event_t = int(Z["event_t"]) if "event_t" in Z else -1
    except Exception as e:
        print(f"  skip {npz_path.name}: {e}")
        return None

    parts = npz_path.stem.split("_")
    seed = int(parts[1])
    sv = float(parts[3])

    ind = _rolling_indicators(kbar, window=window)
    if ind["right_edge"].size == 0:
        return {
            "seed": seed,
            "sweep_value": sv,
            "event_t": event_t,
            "ac1_pre_slope": float("nan"),
            "var_pre_slope": float("nan"),
            "skew_pre_slope": float("nan"),
            "co_fire_count": 0,
            "n_pre_windows": 0,
        }

    re_t = snap_t[ind["right_edge"]]
    if event_t < 0:
        pre_mask = np.ones_like(re_t, dtype=bool)
    else:
        pre_mask = re_t < event_t

    if pre_mask.sum() < 4:
        return {
            "seed": seed,
            "sweep_value": sv,
            "event_t": event_t,
            "ac1_pre_slope": float("nan"),
            "var_pre_slope": float("nan"),
            "skew_pre_slope": float("nan"),
            "co_fire_count": 0,
            "n_pre_windows": int(pre_mask.sum()),
        }

    s_ac1 = _ols_slope(ind["ac1"][pre_mask])
    s_var = _ols_slope(ind["var"][pre_mask])
    s_skew = _ols_slope(ind["skew"][pre_mask])
    co_fire = (
        int(np.isfinite(s_ac1) and s_ac1 > 0.05)
        + int(np.isfinite(s_var) and s_var > 0.05)
        + int(np.isfinite(s_skew) and s_skew > 0.05)
    )
    return {
        "seed": seed,
        "sweep_value": sv,
        "event_t": event_t,
        "ac1_pre_slope": float(s_ac1),
        "var_pre_slope": float(s_var),
        "skew_pre_slope": float(s_skew),
        "co_fire_count": int(co_fire),
        "n_pre_windows": int(pre_mask.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tex-out", type=Path, default=None)
    ap.add_argument(
        "--window",
        type=int,
        default=50,
        help="Rolling-window length in snapshots.",
    )
    ap.add_argument("--snap-every", type=int, default=10)
    ap.add_argument("--super-cutoff", type=float, default=1.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.cache_root.glob("seed_*_sweep_*.npz"))
    if not files:
        print(f"ERROR: no cache files under {args.cache_root}")
        return 2

    rows: List[Dict[str, Any]] = []
    for f in files:
        r = _process_one(f, window=args.window, snap_every=args.snap_every)
        if r is None:
            continue
        r["supercritical"] = bool(r["sweep_value"] >= args.super_cutoff)
        rows.append(r)

    n = len(rows)
    n_super = sum(1 for r in rows if r["supercritical"])
    print(f"  fitted Scheffer triplet on {n} trajectories ({n_super} supercritical)")

    csv_path = args.out_dir / "per_traj_scheffer.csv"
    cols = [
        "seed",
        "sweep_value",
        "supercritical",
        "event_t",
        "n_pre_windows",
        "ac1_pre_slope",
        "var_pre_slope",
        "skew_pre_slope",
        "co_fire_count",
    ]
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    print(f"  wrote {csv_path}")

    super_rows = [r for r in rows if r["supercritical"]]
    sub_rows = [r for r in rows if not r["supercritical"]]

    def _stats(values: List[float]) -> Dict[str, Any]:
        v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
        if v.size == 0:
            return {"median": float("nan"), "frac_pos": float("nan"), "n": 0}
        return {
            "median": float(np.median(v)),
            "frac_pos": float(np.mean(v > 0.05)),
            "n": int(v.size),
        }

    super_ac1 = _stats([r["ac1_pre_slope"] for r in super_rows])
    super_var = _stats([r["var_pre_slope"] for r in super_rows])
    super_skew = _stats([r["skew_pre_slope"] for r in super_rows])
    sub_ac1 = _stats([r["ac1_pre_slope"] for r in sub_rows])

    co3 = [r["co_fire_count"] for r in super_rows]
    n_co3 = sum(1 for c in co3 if c == 3)
    n_co_any = sum(1 for c in co3 if c >= 1)
    super_co3_rate = n_co3 / max(len(super_rows), 1)
    super_co_any = n_co_any / max(len(super_rows), 1)

    summary = {
        "n_trajectories": n,
        "n_supercritical": len(super_rows),
        "n_subcritical": len(sub_rows),
        "supercritical": {
            "ac1_pre_slope": super_ac1,
            "var_pre_slope": super_var,
            "skew_pre_slope": super_skew,
            "frac_all_three_co_fire": super_co3_rate,
            "frac_at_least_one_co_fire": super_co_any,
        },
        "subcritical_specificity": {
            "ac1_frac_pos": sub_ac1["frac_pos"],
        },
        "rolling_window_snaps": args.window,
        "notes": (
            "All three slopes positive on supercritical trajectories "
            "would corroborate critical-slowing-down. Specificity is "
            "the lower frac_pos on subcriticals."
        ),
    }
    sum_path = args.out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {sum_path}")

    print("\n  ===== HEADLINE =====")
    print(f"  Supercriticals (n={len(super_rows)}):")
    print(
        f"    AC1 slope median  = {super_ac1['median']:+.3f}  "
        f"frac>0.05: {super_ac1['frac_pos']:.2f}"
    )
    print(
        f"    Var slope median  = {super_var['median']:+.3f}  "
        f"frac>0.05: {super_var['frac_pos']:.2f}"
    )
    print(
        f"    Skew slope median = {super_skew['median']:+.3f}  "
        f"frac>0.05: {super_skew['frac_pos']:.2f}"
    )
    print(f"  Co-fire (all 3): {super_co3_rate:.2f}  Co-fire (≥1): {super_co_any:.2f}")
    if not np.isnan(sub_ac1["frac_pos"]):
        print(
            f"  Subcritical specificity: AC1 frac>0.05 = {sub_ac1['frac_pos']:.2f} "
            "(lower = more specific)"
        )

    if args.tex_out is not None:
        args.tex_out.parent.mkdir(parents=True, exist_ok=True)

        def fmt(x: float, prec: int = 2) -> str:
            return f"{x:.{prec}f}" if np.isfinite(x) else "n/a"

        lines = [
            "% Scheffer triplet headline macros (auto-generated)",
            "% Source: scripts/scheffer_triplet.py",
            "",
            rf"\newcommand{{\schefferAcOneSlope}}{{{fmt(super_ac1['median'], 3)}\xspace}}",
            rf"\newcommand{{\schefferVarSlope}}{{{fmt(super_var['median'], 3)}\xspace}}",
            rf"\newcommand{{\schefferSkewSlope}}{{{fmt(super_skew['median'], 3)}\xspace}}",
            rf"\newcommand{{\schefferAllThreeRate}}{{{fmt(super_co3_rate, 2)}\xspace}}",
            rf"\newcommand{{\schefferAnyRate}}{{{fmt(super_co_any, 2)}\xspace}}",
            rf"\newcommand{{\schefferNSuper}}{{{len(super_rows)}\xspace}}",
        ]
        args.tex_out.write_text("\n".join(lines) + "\n")
        print(f"  wrote {args.tex_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
