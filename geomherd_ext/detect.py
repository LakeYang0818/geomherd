
"""Detection primitives, oriented and censoring-aware.

Two things here are model upgrades rather than plumbing.

**GLR replaces a fixed-k CUSUM.** Page's CUSUM is optimal *for the shift size
you tuned k to*. We do not know the shift size — it varies with kappa/kappa_c —
so a fixed k is mis-tuned on most of the sweep, and the repo currently exposes
that mis-tuning as a hyperparameter (`k_sigma`) that then has to be swept in a
5x5 grid. The generalised-likelihood-ratio statistic maximises over the unknown
changepoint and the unknown post-change mean, so it is uniformly sensitive
across shift magnitudes and removes one tuning knob from the paper. Both are
provided: `cusum_series` reproduces the repo exactly (so before/after is a fair
comparison), `glr_series` is the upgrade.

**Censoring is enforced, not optional.** A non-detection is censored, never
dropped. Conditioning the lead on "the detector fired" is length-biased: the
trajectories a rare-firing detector fires on are the easy ones. In the reference
build a detector with recall 0.05 posted a conditional median lead of 200 and a
censored mean lead of 10. Both are reported, always, beside recall and FAR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["AlarmConfig", "baseline_z", "cusum_series", "glr_series",
           "statistic_matrix", "peak_statistic", "alarm_from_threshold",
           "threshold_for_far", "km_survival", "km_median", "lead_summary",
           "resolve_baseline_w", "D2_BASELINE_STEPS", "MAX_BASELINE_FRACTION"]

#: Decision D2 restated in cadence-invariant units: 35 snapshots at the
#: snap_every=10 cadence it was pinned under.
D2_BASELINE_STEPS = 350

#: Above this share of the trajectory the detector has almost nowhere left to
#: fire, and every recall / lead / paired-n below it is measuring the window
#: rather than the signal.
MAX_BASELINE_FRACTION = 0.40


def resolve_baseline_w(n_snapshots: int, stride: int,
                       baseline_steps: int | None = D2_BASELINE_STEPS,
                       baseline_w: int | None = None,
                       baseline_frac: float | None = None) -> dict:
    """Baseline window in snapshots, from a cadence-invariant specification.

    Exactly one of `baseline_w` (explicit snapshots), `baseline_frac` (share of
    the trajectory) or `baseline_steps` (simulator steps) decides it, in that
    order of precedence. The returned dict always reports the resulting share of
    the trajectory and whether it exceeds `MAX_BASELINE_FRACTION`, because a
    window that swallows the run is invisible in every downstream table -- it
    shows up as a weak detector, not as a misconfiguration.
    """
    T = int(n_snapshots)
    stride = max(int(stride), 1)
    if baseline_w is not None:
        w, src = int(baseline_w), "explicit snapshots"
    elif baseline_frac is not None:
        w, src = int(np.ceil(float(baseline_frac) * T)), f"fraction {baseline_frac}"
    else:
        w = int(np.ceil(float(baseline_steps) / stride))
        src = f"{baseline_steps} steps at stride {stride}"
    asked = w
    w = max(2, min(w, T - 2)) if T > 4 else max(1, min(w, max(T - 1, 1)))
    frac = w / T if T else float("nan")
    return {"baseline_w": int(w), "n_snapshots": T, "stride": stride,
            "fraction_of_trajectory": float(frac), "source": src,
            "post_baseline_snapshots": int(T - w),
            "requested_baseline_w": int(asked),
            # A clamp means the specification does not fit the trajectory at all.
            # Silently shortening it would leave a 2-snapshot detection window
            # looking like a detector that does not work.
            "clamped": bool(asked != w),
            "too_large": bool(frac > MAX_BASELINE_FRACTION)}


@dataclass(frozen=True)
class AlarmConfig:
    """One operating point. `k_sigma` is ignored by the GLR statistic.

    `baseline_w` counts SNAPSHOTS, and that is a units trap. Decision D2 pinned
    35 when the cadence was snap_every=10, i.e. 111 snapshots per trajectory --
    31 % of the run. The same 35 at snap_every=20 is 62 % of a 56-snapshot run,
    leaving 21 snapshots in which anything can be detected at all. That is not a
    weak detector, it is a detector that is not allowed to look, and it is why
    recall came out at 0.01-0.10 with every p_floor at 1.0.

    Use `resolve_baseline_w` to state the window in simulator STEPS, which is
    invariant to the cadence. Setting `baseline_w` directly still works and is
    the right thing when reproducing an earlier number deliberately.
    """
    statistic: str = "glr"       # "glr" | "cusum"
    k_sigma: float = 0.5
    baseline_w: int = 35


# --------------------------------------------------------------------------- z
def baseline_z(x: np.ndarray, baseline_w: int) -> np.ndarray:
    """Standardise against the FIRST `baseline_w` samples only.

    Causal by construction: future data cannot move a past value. The robust
    sigma fallback matches `geomherd.evaluation.panel._robust_sigma` so a
    before/after comparison is not confounded by a different normalisation.
    """
    v = np.asarray(x, dtype=float)
    b = v[:baseline_w]
    b = b[np.isfinite(b)]
    mu = float(b.mean()) if b.size else 0.0
    sd = float(b.std(ddof=1)) if b.size > 1 else 0.0
    fin = v[np.isfinite(v)]
    scale = float(fin.std()) if fin.size else 0.0
    if not np.isfinite(sd) or sd < 1e-9 * max(scale, 1e-12):
        sd = scale
    sd = sd if sd > 1e-12 else 1e-12
    z = (v - mu) / sd
    return np.where(np.isfinite(z), z, 0.0)


# --------------------------------------------------------------------- statistics
def cusum_series(x: np.ndarray, cfg: AlarmConfig) -> np.ndarray:
    """One-sided Page CUSUM on the baseline-standardised series."""
    z = baseline_z(x, cfg.baseline_w)
    s, out = 0.0, np.zeros(z.size)
    for i in range(z.size):
        s = max(0.0, s + z[i] - cfg.k_sigma)
        out[i] = s
    return out


def glr_series(x: np.ndarray, cfg: AlarmConfig) -> np.ndarray:
    """One-sided GLR change statistic, maximised over changepoint and shift size.

        G_t = max_{j <= t}  (t-j+1)/2 * max(0, mean(z_j..z_t))^2

    Computed in O(T) per candidate start via prefix sums, O(T^2) overall, which
    is nothing at T ~ 100 snapshots. The `max(0, .)` makes it one-sided upward,
    matching the repo's alarm direction after `orient`.

    Why this is the better detector here: the post-change mean shift is a
    function of kappa/kappa_c and therefore differs across the sweep. A CUSUM
    tuned to one shift is mis-tuned on the rest; the GLR estimates the shift
    from the data at every step.
    """
    z = baseline_z(x, cfg.baseline_w)
    T = z.size
    if T == 0:
        return np.zeros(0)
    cs = np.concatenate([[0.0], np.cumsum(z)])
    # Seg[j, t] = sum(z_j..z_t); Len[j, t] = t - j + 1, both upper-triangular.
    # One (T, T) build instead of T slices: at T ~ 100 this is 10k floats and
    # turns a per-trajectory Python loop into two broadcasts.
    jj = np.arange(T)[:, None]
    tt = np.arange(T)[None, :]
    seg = cs[tt + 1] - cs[jj]
    ln = (tt - jj + 1).astype(float)
    valid = ln > 0
    m = np.divide(seg, ln, out=np.zeros_like(seg), where=valid)
    g = np.where(valid, 0.5 * ln * np.maximum(m, 0.0) ** 2, 0.0)
    return g.max(axis=0)


def statistic_matrix(X: np.ndarray, cfg: AlarmConfig) -> np.ndarray:
    """The detection statistic for every trajectory: an (n, T) array.

    Computed ONCE per signal and then reused for the peak score and for every
    false-alarm budget. Recomputing it per budget is the difference between a
    frontier that takes seconds and one that takes an hour.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    fn = glr_series if cfg.statistic == "glr" else cusum_series
    return np.vstack([fn(row, cfg) for row in X])


def peak_statistic(X: np.ndarray, cfg: AlarmConfig,
                   stat: np.ndarray | None = None) -> np.ndarray:
    """Per-trajectory continuous discrimination score: the post-baseline peak.

    Recorded for EVERY trajectory whether or not it ever crossed an alarm
    threshold. AUROC on this answers "does the signal separate the regimes";
    AUROC on a binary fired/not-fired answers only "is this one operating point
    sensitive", which is why the binarised version reads near 0.5 however good
    the signal is.
    """
    S = statistic_matrix(X, cfg) if stat is None else np.atleast_2d(stat)
    post = S[:, cfg.baseline_w:]
    if post.shape[1] == 0:
        return np.full(S.shape[0], np.nan)
    return post.max(axis=1)


def alarm_from_threshold(X: np.ndarray, cfg: AlarmConfig, thr: float,
                         stat: np.ndarray | None = None) -> np.ndarray:
    """First post-baseline index at which the statistic exceeds `thr`; -1 if never."""
    S = statistic_matrix(X, cfg) if stat is None else np.atleast_2d(stat)
    post = S[:, cfg.baseline_w:] > thr
    any_hit = post.any(axis=1)
    first = np.argmax(post, axis=1) + cfg.baseline_w
    return np.where(any_hit, first, -1).astype(int)


def threshold_for_far(peaks_negative: np.ndarray, budget: float) -> float:
    """Threshold whose exceedance rate on the NO-EVENT pool equals `budget`.

    This is what makes a nine-detector comparison meaningful: every detector is
    given the same false-alarm allowance and then asked how early it fires. It
    is the standard change-point operating characteristic, and its absence is
    the whole of the reviewer's "of course it's early, it's always on".
    """
    s = np.asarray(peaks_negative, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    return float(np.quantile(s, 1.0 - float(budget), method="higher"))


# --------------------------------------------------------------------- survival
def km_survival(times: np.ndarray, events: np.ndarray):
    """Kaplan-Meier survivor function; `events` is 1 observed, 0 censored.

    Censored observations leave S unchanged but shrink the risk set. That is the
    point: a detector that never fires must cost something, and dropping its
    trajectories costs nothing.
    """
    t = np.asarray(times, dtype=float)
    e = np.asarray(events).astype(int)
    order = np.argsort(t, kind="mergesort")
    t, e = t[order], e[order]
    S, out_t, surv = 1.0, [], []
    at_risk = t.size
    for ut in np.unique(t):
        d = int(((t == ut) & (e == 1)).sum())
        c = int(((t == ut) & (e == 0)).sum())
        if at_risk > 0 and d > 0:
            S *= (1.0 - d / at_risk)
        out_t.append(float(ut))
        surv.append(float(S))
        at_risk -= (d + c)
    return np.asarray(out_t), np.asarray(surv)


def km_median(times: np.ndarray, events: np.ndarray) -> float:
    t, S = km_survival(times, events)
    hit = np.flatnonzero(S <= 0.5)
    return float(t[hit[0]]) if hit.size else float("nan")


def lead_summary(alarm: np.ndarray, event: np.ndarray, horizon: int,
                 stride: int = 1) -> dict:
    """Conditional AND censored lead, side by side. Never report one alone.

    `alarm` and `event` are snapshot indices (-1 = none). `stride` converts to
    simulator steps: signals live in snapshot space, `event_t` lives in
    simulator steps, and differencing them without dividing by the stride
    multiplies every lead by 10 under the frozen config.
    """
    a = np.asarray(alarm, dtype=int)
    ev = np.asarray(event, dtype=int)
    elig = ev >= 0
    fired = elig & (a >= 0) & (a <= ev)
    leads = (ev - a).astype(float)
    cond = leads[fired]
    censored = np.where(fired, leads, 0.0)[elig]
    tta = np.where(fired, ev - a, horizon).astype(float)[elig]
    obs = fired[elig].astype(int)
    n_el = int(elig.sum())
    return {
        "n_eligible": n_el,
        "n_fired_before_event": int(fired.sum()),
        "recall": float(fired[elig].mean()) if n_el else float("nan"),
        "conditional_median_lead_snap": float(np.median(cond)) if cond.size else float("nan"),
        "conditional_median_lead_steps": (float(np.median(cond)) * stride) if cond.size else float("nan"),
        "censored_mean_lead_snap": float(censored.mean()) if censored.size else float("nan"),
        "censored_mean_lead_steps": (float(censored.mean()) * stride) if censored.size else float("nan"),
        "km_median_time_to_alarm_snap": km_median(tta, obs),
    }


