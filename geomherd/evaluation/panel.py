"""Per-trajectory evaluation: alarms, leads, and the continuous discrimination score.

[INVARIANT] The discrimination score is the maximum post-baseline CUSUM
excursion in units of the baseline sigma -- a continuous quantity recorded for
*every* trajectory whether or not it ever crossed the alarm threshold. AUROC
computed on this score answers "does the signal separate the regimes"; AUROC
computed on a binary fired/not-fired answers only "is this one operating point
sensitive", which is why the binarised version reads near 0.5 no matter how
good the signal is.

[CHANGED IN WO-4] Every signal used to get `OneSidedCUSUM("up", ...)`. That is
right for the cohesion channel and wrong for every comparator that FALLS when
herding rises -- CSAD, Lap-CSAD, Jiang, V_eff -- and for the bridge depth
kappa_neg_mean, whose upward CUSUM fires on the recovery rather than the onset.
A detector scored backwards reflects its AUROC across chance, which is
indistinguishable in a table from "carries no signal".

Direction now comes from `geomherd.evaluation.orientation`, the single declared
table. `respect_orientation=False` reproduces the pre-WO-4 behaviour exactly, so
a before/after is measurable on the same trajectories rather than argued about.
This makes the head-to-head HARDER: comparators that were being handicapped by
the bug stop being handicapped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomherd.detectors import CompositeOR, KendallTauSlope, OneSidedCUSUM
from geomherd.evaluation.orientation import direction_for, is_declared


def _robust_sigma(x: np.ndarray, baseline: np.ndarray) -> float:
    """Baseline sigma with a fallback for a degenerate (constant) baseline.

    A flat baseline means "no variation seen yet", not "infinite sensitivity";
    without this the z-scores explode and the excursion score is meaningless.
    """
    sd = float(baseline.std(ddof=1)) if baseline.size > 1 else 0.0
    scale = float(np.nanstd(x[np.isfinite(x)])) if np.any(np.isfinite(x)) else 0.0
    if not np.isfinite(sd) or sd < 1e-9 * max(scale, 1e-12):
        sd = scale
    return sd if sd > 1e-12 else 1e-12


def cusum_trace(x: np.ndarray, baseline_window: int, k_sigma: float):
    x = np.asarray(x, dtype=float)
    b = x[:baseline_window]
    b = b[np.isfinite(b)]
    mu = float(b.mean()) if b.size else 0.0
    sd = _robust_sigma(x, b)
    z = (x - mu) / sd
    s, out = 0.0, np.zeros(x.size)
    for i in range(x.size):
        s = max(0.0, s + (z[i] if np.isfinite(z[i]) else 0.0) - k_sigma)
        out[i] = s
    return out, mu, sd


def excursion_score(x: np.ndarray, baseline_window: int, k_sigma: float,
                    signal: str | None = None,
                    respect_orientation: bool = True) -> float:
    """Continuous separation statistic: peak post-baseline CUSUM excursion.

    `signal` is optional and defaults to the legacy upward reading, so existing
    callers are unaffected. Pass it to score a lower-is-alarming channel in the
    direction it was designed for.
    """
    x = np.asarray(x, dtype=float)
    if signal is not None and respect_orientation and direction_for(signal) == "down":
        x = -x
    s, _, _ = cusum_trace(x, baseline_window, k_sigma)
    post = s[baseline_window:]
    return float(post.max()) if post.size else float("nan")


def evaluate_trace(rec, signal: str, k_sigma: float, h_sigma: float,
                   baseline_window: int, use_kendall: bool = False,
                   tau_window: int = 30, tau_thresh: float = 0.5,
                   respect_orientation: bool = True) -> dict:
    x = rec.signals.get(signal)
    if x is None or np.all(~np.isfinite(x)):
        return {"signal": signal, "alarm_idx": None, "alarm_t": np.nan,
                "lead": np.nan, "score": np.nan, "fired": False,
                "direction": "up", "orientation_declared": is_declared(signal)}
    direction = direction_for(signal) if respect_orientation else "up"
    det = OneSidedCUSUM(direction, baseline_window, k_sigma, h_sigma)
    if use_kendall:
        det = CompositeOR(det, KendallTauSlope(direction, baseline_window,
                                               tau_window, tau_thresh))
    res = det.fit_baseline(x).detect(x)
    alarm_t = float(rec.snap_times[res.alarm_idx]) if res.alarm_idx is not None else np.nan
    lead = (float(rec.event_t) - alarm_t) if (rec.event_t >= 0 and np.isfinite(alarm_t)) else np.nan
    return {
        "signal": signal,
        "alarm_idx": res.alarm_idx,
        "alarm_t": alarm_t,
        "lead": lead,
        "lead_positive": lead if (np.isfinite(lead) and lead > 0) else np.nan,
        "score": excursion_score(x, baseline_window, k_sigma, signal,
                                 respect_orientation),
        "fired": res.alarm_idx is not None,
        "direction": direction,
        # False means the direction is an ASSUMPTION for this signal and must be
        # reported as one before any "we beat this baseline" sentence is written.
        "orientation_declared": is_declared(signal),
    }


def build_panel(traces, signals, k_sigma: float, h_sigma: float,
                baseline_window: int, use_kendall: bool = False,
                respect_orientation: bool = True) -> pd.DataFrame:
    rows = []
    for rec in traces:
        for sig in signals:
            if sig not in rec.signals:
                continue
            r = evaluate_trace(rec, sig, k_sigma, h_sigma, baseline_window,
                               use_kendall, respect_orientation=respect_orientation)
            r.update({
                "sweep_value": rec.sweep_value, "seed": rec.seed,
                "supercritical": bool(rec.supercritical),
                "event_t": rec.event_t, "has_event": rec.event_t >= 0,
                "horizon": int(rec.snap_times[-1]) if rec.snap_times.size else 0,
                "n_snapshots": int(rec.snap_times.size),
            })
            rows.append(r)
    return pd.DataFrame(rows)

