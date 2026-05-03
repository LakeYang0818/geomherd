"""
compute_veff_kappa_xcorr.py — per-trajectory cross-correlation between
V_eff(t) and κ̄_OR(t) around the alarm time, with bootstrap CI on the
peak lag aggregated across supercritical trajectories.

This tool produces the JSON evidence that decides whether the §3.5 claim
"V_eff collapse leads κ̄_OR sharpening by a peak lag of ~15 steps" gets
reinstated in the paper. The previous draft had this claim with a hardcoded
peak_lag=15 in fig2_veff_xcorr.py; the producer JSON did not exist.

Schema we read
---------------
For each supercritical trajectory in raw_results.json, we expect either:

    traj["diagnostics"]["geomherd_kappa_bar"]["trace"] : list[float]   # κ̄_OR(t)
    traj["diagnostics"]["v_eff"]["trace"]               : list[float]   # V_eff(t)
    traj["alarm_t"]                                      : int           # κ̄_OR alarm time
    traj["event_t"]                                      : int           # herding event time

OR (alternative schema):

    traj["geomherd_kappa_bar_trace"] : list[float]
    traj["v_eff_trace"]               : list[float]

Schema we write
----------------
    veff_kappa_xcorr.json:
    {
      "cws": {
        "n_trajectories": <int>,
        "n_with_traces": <int>,
        "peak_lag_median": <float, in steps>,
        "peak_lag_ci": [lo, hi],
        "peak_lag_distribution": [list of per-trajectory peak lags],
        "peak_correlation_median": <float, |corr| at peak>,
        "lag_grid": [-50, ..., +50],   # in steps
        "mean_xcorr": [list of len(lag_grid), averaged across trajectories],
        "smoothing_window": 11,
        "centered_around": "alarm_t",
        "context_window_pre": 200,
        "context_window_post": 200
      }
    }

Interpretation
---------------
peak_lag > 0 means V_eff leads κ̄_OR (V_eff drops first, curvature responds).
peak_lag < 0 means κ̄_OR leads V_eff.
peak_lag == 0 means they move synchronously.

If peak_lag_ci excludes 0 with positive median, the §3.5 claim is supported
and we reinstate it with the actual numbers. If it does not, the V_eff
"leading mechanism" framing should be removed from the paper entirely.

Usage
------

    python tools/compute_veff_kappa_xcorr.py \\
        --results-dir MAGeomHerd/results/E1_v34c_cws_scale2

The output `veff_kappa_xcorr.json` lands next to raw_results.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _normalize_raw_results_blob(raw: Any) -> Dict[str, Any]:
    """Dict substrate→traj list, or flat list with per-traj ``substrate``."""
    if isinstance(raw, list):
        grouped: Dict[str, list] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            sub = str(item.get("substrate", "unknown"))
            grouped.setdefault(sub, []).append(item)
        return grouped
    if isinstance(raw, dict):
        return raw
    return {}


# ----------------------------------------------------------------------------
# Trace extraction (defensive against schema variation)
# ----------------------------------------------------------------------------

def _get_kappa_trace(traj: Dict[str, Any]) -> Optional[np.ndarray]:
    """Try several possible schemas for κ̄_OR(t)."""
    candidates = [
        ("diagnostics", "geomherd_kappa_bar", "trace"),
        ("diagnostics", "geomherd_kappa_bar", "kappa_bar_trace"),
        ("geomherd_kappa_bar_trace",),
        ("kappa_bar_trace",),
        ("traces", "geomherd_kappa_bar"),
    ]
    for path in candidates:
        node: Any = traj
        try:
            for key in path:
                node = node[key]
            arr = np.asarray(node, dtype=np.float64)
            if arr.ndim == 1 and arr.size > 0:
                return arr
        except (KeyError, TypeError):
            continue
    return None


def _get_veff_trace(traj: Dict[str, Any]) -> Optional[np.ndarray]:
    """Try several possible schemas for V_eff(t)."""
    candidates = [
        ("diagnostics", "v_eff", "trace"),
        ("diagnostics", "geomherd_v_eff", "trace"),
        ("v_eff_trace",),
        ("traces", "v_eff"),
    ]
    for path in candidates:
        node: Any = traj
        try:
            for key in path:
                node = node[key]
            arr = np.asarray(node, dtype=np.float64)
            if arr.ndim == 1 and arr.size > 0:
                return arr
        except (KeyError, TypeError):
            continue
    return None


def _get_alarm_t(traj: Dict[str, Any]) -> Optional[int]:
    """Best-effort alarm-t lookup."""
    for path in [
        ("alarm_t",),
        ("alarms", "geomherd_kappa_bar"),
        ("detectors", "geomherd_kappa_bar", "alarm_t"),
        ("diagnostics", "geomherd_kappa_bar", "alarm_t"),
        ("diags", "geomherd_kappa_bar", "alarm_t"),
    ]:
        node: Any = traj
        try:
            for key in path:
                node = node[key]
            if node is None:
                continue
            return int(node)
        except (KeyError, TypeError):
            continue
    return None


# ----------------------------------------------------------------------------
# Core xcorr math
# ----------------------------------------------------------------------------

def _smooth_centered(x: np.ndarray, w: int) -> np.ndarray:
    """Centered moving average with window w (odd preferred). Edges via reflect."""
    if w <= 1 or x.size < w:
        return x.copy()
    # Use np.convolve with 'same' for centered MA; reflect-pad for edges.
    pad = w // 2
    xp = np.concatenate([x[pad:0:-1], x, x[-2:-pad-2:-1]])
    if xp.size < x.size + 2 * pad:
        xp = np.pad(x, pad, mode="reflect")
    kernel = np.ones(w, dtype=np.float64) / w
    sm = np.convolve(xp, kernel, mode="same")
    return sm[pad : pad + x.size]


def _zscore(x: np.ndarray) -> np.ndarray:
    m = float(np.mean(x))
    s = float(np.std(x))
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - m) / s


def _xcorr_per_trajectory(
    veff: np.ndarray,
    kappa: np.ndarray,
    center_t: int,
    pre: int,
    post: int,
    smoothing: int,
    lag_max: int,
) -> Optional[Tuple[int, float, np.ndarray]]:
    """
    Compute the cross-correlation between V_eff and κ̄_OR around center_t.

    Returns (peak_lag_steps, peak_correlation, lag_grid_corrs) or None.

    Convention: positive lag means V_eff leads κ̄_OR (V_eff time-shifted EARLIER
    aligns with κ̄_OR), negative lag means κ̄_OR leads V_eff.
    """
    if veff.size != kappa.size:
        # Take the shorter — the traces should be coregistered but defend.
        n = min(veff.size, kappa.size)
        veff = veff[:n]
        kappa = kappa[:n]

    lo = max(0, center_t - pre)
    hi = min(veff.size, center_t + post)
    if hi - lo < 2 * lag_max + 1:
        return None

    v_seg = veff[lo:hi]
    k_seg = kappa[lo:hi]

    v_seg = _smooth_centered(v_seg, smoothing)
    k_seg = _smooth_centered(k_seg, smoothing)

    # The information signal is V_eff *collapse* and κ̄_OR *sharpening*.
    # Working with z-scored signals lets us interpret the correlation
    # sign cleanly. Note: we do NOT invert V_eff; V_eff drops as agents
    # coordinate, κ̄_OR rises, so we expect peak |corr| at the lag where
    # the inverted V_eff aligns with κ̄_OR. We compute the correlation
    # and report its absolute value as peak |corr|.
    v_z = _zscore(v_seg)
    k_z = _zscore(k_seg)

    n = v_z.size
    lags = np.arange(-lag_max, lag_max + 1)
    corrs = np.zeros(lags.size, dtype=np.float64)

    for i, lag in enumerate(lags):
        if lag >= 0:
            # V_eff[:n-lag] vs κ̄_OR[lag:]: V_eff leads by `lag` steps if peak here.
            a = v_z[: n - lag]
            b = k_z[lag:]
        else:
            a = v_z[-lag:]
            b = k_z[: n + lag]
        if a.size < 5:
            corrs[i] = 0.0
            continue
        denom = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
        if denom < 1e-12:
            corrs[i] = 0.0
            continue
        corrs[i] = float(np.dot(a, b) / denom)

    peak_idx = int(np.argmax(np.abs(corrs)))
    peak_lag = int(lags[peak_idx])
    peak_corr = float(corrs[peak_idx])

    return peak_lag, peak_corr, corrs


# ----------------------------------------------------------------------------
# Aggregation and IO
# ----------------------------------------------------------------------------

def _bootstrap_median_ci(
    values: np.ndarray, n_boot: int = 5000, ci: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    if rng is None:
        rng = np.random.default_rng(20260503)
    if values.size == 0:
        return (math.nan, math.nan, math.nan)
    if values.size == 1:
        v = float(values[0])
        return (v, v, v)
    medians = np.empty(n_boot, dtype=np.float64)
    n = values.size
    for b in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        medians[b] = float(np.median(sample))
    return (
        float(np.median(values)),
        float(np.percentile(medians, (1 - ci) / 2 * 100)),
        float(np.percentile(medians, (1 + ci) / 2 * 100)),
    )


def _safe_load_results(path: Path) -> Dict[str, Any]:
    txt = path.read_text()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return json.loads(txt.replace("NaN", "null"))


def compute_veff_kappa_xcorr(
    raw: Dict[str, Any],
    supercritical_cutoff: float = 1.0,
    smoothing: int = 11,
    pre: int = 200,
    post: int = 200,
    lag_max: int = 50,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rng = np.random.default_rng(20260503)
    lag_grid = np.arange(-lag_max, lag_max + 1).tolist()
    raw = _normalize_raw_results_blob(raw)

    for substrate, traj_list in raw.items():
        if substrate.startswith("_") or not isinstance(traj_list, list):
            continue

        peak_lags: List[int] = []
        peak_corrs: List[float] = []
        all_xcorrs: List[np.ndarray] = []
        n_total = 0
        n_with_traces = 0

        for traj in traj_list:
            n_total += 1
            if float(traj.get("sweep_value", 0.0)) <= supercritical_cutoff:
                continue
            kappa = _get_kappa_trace(traj)
            veff = _get_veff_trace(traj)
            alarm_t = _get_alarm_t(traj)
            if kappa is None or veff is None or alarm_t is None:
                continue
            n_with_traces += 1

            res = _xcorr_per_trajectory(
                veff, kappa, alarm_t, pre, post, smoothing, lag_max
            )
            if res is None:
                continue
            peak_lag, peak_corr, corrs = res
            peak_lags.append(peak_lag)
            peak_corrs.append(abs(peak_corr))
            all_xcorrs.append(corrs)

        peak_lags_arr = np.asarray(peak_lags, dtype=np.float64)
        peak_corrs_arr = np.asarray(peak_corrs, dtype=np.float64)

        peak_lag_med, peak_lag_lo, peak_lag_hi = _bootstrap_median_ci(
            peak_lags_arr, rng=rng
        )
        peak_corr_med = (
            float(np.median(peak_corrs_arr)) if peak_corrs_arr.size else math.nan
        )

        if all_xcorrs:
            mean_xcorr = np.mean(np.stack(all_xcorrs, axis=0), axis=0).tolist()
        else:
            mean_xcorr = []

        out[substrate] = {
            "n_trajectories": n_total,
            "n_with_traces": n_with_traces,
            "n_used": int(peak_lags_arr.size),
            "peak_lag_median": peak_lag_med,
            "peak_lag_ci": [peak_lag_lo, peak_lag_hi],
            "peak_lag_distribution": peak_lags,
            "peak_correlation_median": peak_corr_med,
            "lag_grid": lag_grid,
            "mean_xcorr": mean_xcorr,
            "smoothing_window": smoothing,
            "centered_around": "alarm_t",
            "context_window_pre": pre,
            "context_window_post": post,
        }

    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--smoothing", type=int, default=11)
    ap.add_argument("--pre", type=int, default=200,
                    help="Steps of context before alarm_t (default 200)")
    ap.add_argument("--post", type=int, default=200,
                    help="Steps of context after alarm_t (default 200)")
    ap.add_argument("--lag-max", type=int, default=50,
                    help="Max lag in steps (default ±50)")
    ap.add_argument("--output-filename", default="veff_kappa_xcorr.json")
    args = ap.parse_args()

    raw = _normalize_raw_results_blob(
        _safe_load_results(args.results_dir / "raw_results.json")
    )
    result = compute_veff_kappa_xcorr(
        raw, smoothing=args.smoothing, pre=args.pre, post=args.post,
        lag_max=args.lag_max,
    )

    out_path = args.results_dir / args.output_filename
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")

    for substrate, summary in result.items():
        n_used = summary.get("n_used", 0)
        if n_used == 0:
            print(f"  {substrate}: no usable trajectories (need traces + alarm_t)")
            continue
        med = summary.get("peak_lag_median")
        ci = summary.get("peak_lag_ci")
        corr = summary.get("peak_correlation_median")
        print(
            f"  {substrate}: n={n_used:3d}  peak_lag_med={med:+.1f}  "
            f"CI={ci}  |corr|_med={corr:.3f}"
        )
        if (
            isinstance(ci, list)
            and len(ci) == 2
            and ci[0] is not None and ci[1] is not None
            and (ci[0] > 0 or ci[1] < 0)
        ):
            print(
                f"  -> CI excludes 0; §3.5 V_eff lead-mechanism claim "
                f"can be reinstated with peak_lag={med:+.0f} steps."
            )
        else:
            print(
                "  -> CI includes 0; §3.5 V_eff lead-mechanism claim "
                "should be omitted from the paper."
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
