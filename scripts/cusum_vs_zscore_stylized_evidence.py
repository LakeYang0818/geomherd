#!/usr/bin/env python3
"""
Appendix footnote: Page CUSUM vs Shewhart z-score on synthetic Gaussian paths,
under *matched empirical false-alarm rate* on nulls.

This does **not** articulate the paper's main claim. The contribution is the
agent-graph curvature trajectory (kappa_pos mean / kappa_OR^+), binary-edge
construction, and LP-W1 pipeline as leading indicators; scalar alarm rules are a
secondary mapping. This script only emits reproducible numbers for the appendix.

Mechanically:

  1. Calibrate z-score multiplier k_z and CUSUM (k, h) on pure Gaussian nulls
     so both rules hit ~target_far before horizon T on stationary noise.
  2. On alternatives with post-change linear drift, compare median detection
     delay (conditional on detection before horizon).

Outputs:

  MAGeomHerd/paper_assets/data/cusum_vs_zscore_stylized.json
  paper/auto/cusum_vs_zscore_stylized.tex

Usage::

    python scripts/cusum_vs_zscore_stylized_evidence.py
    python scripts/cusum_vs_zscore_stylized_evidence.py --target-far 0.10 --n-cal 800

No ABM re-simulation; wall-clock seconds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.diagnostics.cusum_slope_detector import OneSidedCUSUM  # noqa: E402


def _zscore_alarm_idx(
    trace: np.ndarray, baseline_window: int, k_z: float
) -> Optional[int]:
    base = trace[:baseline_window]
    mu = float(np.nanmean(base))
    sd = float(np.nanstd(base)) + 1e-12
    thr = mu + k_z * sd
    for t in range(baseline_window, trace.size):
        x = trace[t]
        if np.isfinite(x) and float(x) > thr:
            return int(t)
    return None


def _cusum_alarm_idx(
    trace: np.ndarray,
    baseline_window: int,
    k_slack: float,
    h_mult: float,
) -> Optional[int]:
    det = OneSidedCUSUM(
        direction="up",
        baseline_window=int(baseline_window),
        k_sigma=float(k_slack),
        h_sigma=float(h_mult),
    )
    return det.compute_alarm_t(trace)


def _emp_far_null(
    alarm_fn, rng: np.random.Generator, n_paths: int, T: int, bw: int
) -> float:
    fired = 0
    for _ in range(n_paths):
        tr = rng.standard_normal(T)
        ai = alarm_fn(tr)
        if ai is not None and bw <= ai < T:
            fired += 1
    return fired / max(n_paths, 1)


def _calibrate_z_k(
    rng: np.random.Generator,
    *,
    T: int,
    bw: int,
    n_cal: int,
    target_far: float,
    k_lo: float = 1.0,
    k_hi: float = 8.0,
) -> float:
    """Binary-search k_z so empirical FAR ≈ target_far on Gaussian nulls."""

    def far_at(kz: float) -> float:
        return _emp_far_null(
            lambda tr: _zscore_alarm_idx(tr, bw, kz), rng, n_cal, T, bw
        )

    lo, hi = float(k_lo), float(k_hi)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if far_at(mid) > target_far:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _calibrate_cusum_h(
    rng: np.random.Generator,
    *,
    T: int,
    bw: int,
    n_cal: int,
    target_far: float,
    k_slack: float,
    h_lo: float = 2.0,
    h_hi: float = 12.0,
) -> float:
    def far_at(hm: float) -> float:
        return _emp_far_null(
            lambda tr: _cusum_alarm_idx(tr, bw, k_slack, hm),
            rng,
            n_cal,
            T,
            bw,
        )

    lo, hi = float(h_lo), float(h_hi)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if far_at(mid) > target_far:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _drift_path(
    rng: np.random.Generator,
    T: int,
    bw: int,
    drift_per_step: float,
) -> np.ndarray:
    tr = rng.standard_normal(T).astype(np.float64)
    for t in range(bw, T):
        tr[t] += drift_per_step * float(t - bw)
    return tr


def _jump_path(
    rng: np.random.Generator,
    T: int,
    bw: int,
    jump: float,
) -> np.ndarray:
    tr = rng.standard_normal(T).astype(np.float64)
    tr[bw:] += jump
    return tr


def _delay_stats(
    rng: np.random.Generator,
    *,
    n_mc: int,
    T: int,
    bw: int,
    path_fn,
    alarm_fn_z,
    alarm_fn_c,
) -> Tuple[dict, dict]:
    delays_z: list = []
    delays_c: list = []
    det_z = det_c = 0
    for _ in range(n_mc):
        tr = path_fn(rng)
        az = alarm_fn_z(tr)
        ac = alarm_fn_c(tr)
        if az is not None and az >= bw and az < T:
            det_z += 1
            delays_z.append(float(az - bw))
        if ac is not None and ac >= bw and ac < T:
            det_c += 1
            delays_c.append(float(ac - bw))

    def summ(delays: list, n_det: int) -> dict:
        arr = np.asarray(delays, dtype=float)
        return {
            "n_detect": int(n_det),
            "p_detect": float(n_det / max(n_mc, 1)),
            "median_delay": float(np.median(arr)) if arr.size else float("nan"),
            "iq75_delay": float(np.quantile(arr, 0.75)) if arr.size else float("nan"),
        }

    return summ(delays_z, det_z), summ(delays_c, det_c)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--T", type=int, default=600, help="path length")
    ap.add_argument("--baseline-window", type=int, default=200)
    ap.add_argument("--target-far", type=float, default=0.10)
    ap.add_argument("--n-cal", type=int, default=800)
    ap.add_argument("--n-mc", type=int, default=4000)
    ap.add_argument("--drift-per-step", type=float, default=0.04)
    ap.add_argument("--jump-sigma", type=float, default=1.0)
    ap.add_argument("--cusum-k-slack", type=float, default=0.5)
    ap.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT
        / "MAGeomHerd/paper_assets/data/cusum_vs_zscore_stylized.json",
    )
    ap.add_argument(
        "--tex-out",
        type=Path,
        default=REPO_ROOT / "paper/auto/cusum_vs_zscore_stylized.tex",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))
    bw = int(args.baseline_window)
    T = int(args.T)
    target_far = float(args.target_far)

    k_z = _calibrate_z_k(
        rng, T=T, bw=bw, n_cal=int(args.n_cal), target_far=target_far
    )
    h_c = _calibrate_cusum_h(
        rng,
        T=T,
        bw=bw,
        n_cal=int(args.n_cal),
        target_far=target_far,
        k_slack=float(args.cusum_k_slack),
    )

    # verify FAR on fresh draws
    rng_ver = np.random.default_rng(int(args.seed) + 99991)
    far_z = _emp_far_null(
        lambda tr: _zscore_alarm_idx(tr, bw, k_z), rng_ver, int(args.n_cal), T, bw
    )
    far_c = _emp_far_null(
        lambda tr: _cusum_alarm_idx(tr, bw, float(args.cusum_k_slack), h_c),
        rng_ver,
        int(args.n_cal),
        T,
        bw,
    )

    drift_fn = lambda r: _drift_path(r, T, bw, float(args.drift_per_step))
    jump_fn = lambda r: _jump_path(r, T, bw, float(args.jump_sigma))

    rng_alt = np.random.default_rng(int(args.seed) + 7)
    dz_drift, dc_drift = _delay_stats(
        rng_alt,
        n_mc=int(args.n_mc),
        T=T,
        bw=bw,
        path_fn=drift_fn,
        alarm_fn_z=lambda tr: _zscore_alarm_idx(tr, bw, k_z),
        alarm_fn_c=lambda tr: _cusum_alarm_idx(
            tr, bw, float(args.cusum_k_slack), h_c
        ),
    )
    rng_alt2 = np.random.default_rng(int(args.seed) + 77)
    dz_jump, dc_jump = _delay_stats(
        rng_alt2,
        n_mc=int(args.n_mc),
        T=T,
        bw=bw,
        path_fn=jump_fn,
        alarm_fn_z=lambda tr: _zscore_alarm_idx(tr, bw, k_z),
        alarm_fn_c=lambda tr: _cusum_alarm_idx(
            tr, bw, float(args.cusum_k_slack), h_c
        ),
    )

    out = {
        "meta": {
            "seed": int(args.seed),
            "T": T,
            "baseline_window": bw,
            "target_far": target_far,
            "n_cal": int(args.n_cal),
            "n_mc": int(args.n_mc),
            "drift_per_step": float(args.drift_per_step),
            "jump_sigma": float(args.jump_sigma),
            "cusum_k_slack": float(args.cusum_k_slack),
        },
        "calibration": {
            "zscore_k_multiplier": float(k_z),
            "cusum_h_sigma": float(h_c),
            "verify_far_zscore": float(far_z),
            "verify_far_cusum": float(far_c),
        },
        "linear_drift_after_change": {"zscore": dz_drift, "cusum": dc_drift},
        "step_jump_after_change": {"zscore": dz_jump, "cusum": dc_jump},
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.json_out}")

    md_z = dz_drift["median_delay"]
    md_c = dc_drift["median_delay"]
    ratio = md_z / md_c if np.isfinite(md_z) and np.isfinite(md_c) and md_c > 1e-9 else float("nan")

    tex_lines = [
        r"% AUTO-GENERATED by scripts/cusum_vs_zscore_stylized_evidence.py",
        r"% Stylized Gaussian paths; matched empirical FAR on null (~target_far).",
        r"\providecommand{\StylizedCusumFarTarget}{" + f"{target_far:.2f}" + r"}",
        r"\providecommand{\StylizedCUSUMh}{" + f"{h_c:.2f}" + r"}",
        r"\providecommand{\StylizedZscoreK}{" + f"{k_z:.2f}" + r"}",
        r"\providecommand{\StylizedDriftMedianDelayCUSUM}{"
        + (f"{int(round(md_c))}" if np.isfinite(md_c) else r"\mbox{---}")
        + r"}",
        r"\providecommand{\StylizedDriftMedianDelayZ}{"
        + (f"{int(round(md_z))}" if np.isfinite(md_z) else r"\mbox{---}")
        + r"}",
        r"\providecommand{\StylizedDriftDelayRatioZMdivCUSUM}{"
        + (f"{ratio:.2f}" if np.isfinite(ratio) else r"\mbox{---}")
        + r"}",
        r"\providecommand{\StylizedDriftPcDetectCUSUM}{"
        + f"{100.0 * dc_drift['p_detect']:.1f}"
        + r"\%}",
        r"\providecommand{\StylizedDriftPcDetectZ}{"
        + f"{100.0 * dz_drift['p_detect']:.1f}"
        + r"\%}",
    ]
    args.tex_out.parent.mkdir(parents=True, exist_ok=True)
    args.tex_out.write_text("\n".join(tex_lines) + "\n")
    print(f"wrote {args.tex_out}")

    print("\n=== Summary (linear drift alternative) ===")
    print(f"  matched FAR ≈ {target_far:.2f}  |  verify: z={far_z:.3f}  cusum={far_c:.3f}")
    print(f"  z-score k={k_z:.3f}  |  CUSUM k={args.cusum_k_slack} h={h_c:.3f}")
    print(f"  median delay (steps after change): CUSUM={md_c:.1f}  z={md_z:.1f}  ratio z/C={ratio:.2f}")
    print(f"  P(detect): CUSUM={dc_drift['p_detect']:.3f}  z={dz_drift['p_detect']:.3f}")
    print("\n=== Step-jump alternative (honesty check) ===")
    print(
        f"  median delay: CUSUM={dc_jump['median_delay']:.1f}  z={dz_jump['median_delay']:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
