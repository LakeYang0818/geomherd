
"""Evaluation at a MATCHED false-alarm budget — the comparison that settles it.

The manuscript compares detectors at one operating point chosen per detector.
That is what produces "of course it's early, it fires on 91% of non-events". The
standard change-point comparison instead fixes the false-alarm allowance and
asks how early each detector fires under it. Every detector is re-thresholded on
the **no-event** pool to the same budget, then scored on censored detection
delay. Nothing here is tuned per detector; the budget is the only knob and it is
swept, not chosen.

Two arithmetic guards are enforced rather than assumed:

* **The co-fire bound.** `n_paired <= min(recall_a, recall_b) * n_eligible`. A
  reported n above that ceiling cannot exist whatever p-value sits beside it.
  This is what catches "361 paired trajectories" against 240 eligible ones.
* **The p-floor.** The exact sign-flip test has a one-sided floor of 2^-n, so at
  n = 5 the smallest attainable p is 0.031 and nothing below n ~ 8 survives Holm
  across three comparators however large the effect. The floor is printed on
  every row so a non-significant result is read as *underpowered* rather than
  *absent*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomherd.statistics import (
    auroc_with_bootstrap_ci,
    exact_sign_flip_p,
    holm_bonferroni,
    sign_flip_resolution_floor,
    wilson_ci,
)

from . import detect
from .adapter import Slate

__all__ = ["discrimination_table", "matched_far_frontier", "paired_at_budget",
           "label_audit", "cofire_bound"]


# ---------------------------------------------------------------- discrimination
def discrimination_table(sl: Slate, cfg: detect.AlarmConfig,
                         label: str = "event", n_boot: int = 2000) -> pd.DataFrame:
    """Score-AUROC per signal, under the chosen label, with a bootstrap CI.

    Reported on the CONTINUOUS peak statistic, never on a binarised alarm. The
    binarised value is emitted alongside solely to document how much it
    understates discrimination at a sparse operating point.
    """
    y = sl.label(label).astype(int)
    rows = []
    for name in sorted(sl.scores):
        if not np.isfinite(sl.scores[name]).any():
            continue          # a comparator that returned a degenerate flag on
                              # every trajectory is not a baseline; the probe
                              # already names it
        peaks = detect.peak_statistic(sl.scores[name], cfg)
        r = auroc_with_bootstrap_ci(peaks, y, n_boot=n_boot)
        alt = auroc_with_bootstrap_ci(
            peaks, sl.label("parameter" if label == "event" else "event").astype(int),
            n_boot=min(n_boot, 500))
        rows.append({
            "signal": name,
            f"auroc_{label}": r["auroc"],
            "ci_lo": r["ci"][0], "ci_hi": r["ci"][1],
            "auroc_other_label": alt["auroc"],
            "peak_min": float(np.nanmin(peaks)), "peak_max": float(np.nanmax(peaks)),
            "all_nan": bool(~np.isfinite(sl.scores[name]).any()),
        })
    return pd.DataFrame(rows).sort_values(f"auroc_{label}", ascending=False)


# -------------------------------------------------------------------- frontier
def matched_far_frontier(sl: Slate, cfg: detect.AlarmConfig,
                         budgets=(0.05, 0.10, 0.20, 0.25),
                         label: str = "event") -> pd.DataFrame:
    """One row per (signal x budget). Leads in BOTH snapshot and step units.

    `far_realised` is measured against the threshold actually applied, not
    assumed equal to the budget: with a finite negative pool the achievable FAR
    is quantised, and pretending otherwise is how a 0.10 budget silently becomes
    a 0.13 one.
    """
    y = sl.label(label)
    neg = ~y
    rows = []
    for name in sorted(sl.scores):
        X = sl.scores[name]
        if not np.isfinite(X).any():
            continue          # all-NaN comparator: excluded, not scored as zero
        # One statistic pass per signal, reused across every budget.
        S = detect.statistic_matrix(X, cfg)
        peaks = detect.peak_statistic(X, cfg, stat=S)
        peaks_neg = peaks[neg]
        if peaks_neg.size == 0:
            continue
        for b in budgets:
            thr = detect.threshold_for_far(peaks_neg, b)
            if not np.isfinite(thr):
                continue
            alarm = detect.alarm_from_threshold(X, cfg, thr, stat=S)
            tau = np.where(y, sl.tau_star, -1)
            summ = detect.lead_summary(alarm, tau, sl.horizon, sl.snap_stride)
            n_fa = int((peaks_neg > thr).sum())
            far = n_fa / peaks_neg.size
            steps = max(sl.horizon * sl.snap_stride, 1)
            rows.append({
                "signal": name, "budget": float(b), "threshold": float(thr),
                "far_realised": far,
                "far_ci_lo": wilson_ci(n_fa, int(peaks_neg.size))[0],
                "far_ci_hi": wilson_ci(n_fa, int(peaks_neg.size))[1],
                "far_per_1000_steps": far * 1000.0 / steps,
                **summ,
            })
    return pd.DataFrame(rows)


def cofire_bound(fired_a: np.ndarray, fired_b: np.ndarray,
                 eligible: np.ndarray) -> int:
    """The maximum paired-set size the two recalls permit."""
    n = int(eligible.sum())
    if n == 0:
        return 0
    ra = float(fired_a[eligible].mean())
    rb = float(fired_b[eligible].mean())
    return int(np.floor(min(ra, rb) * n))


def paired_at_budget(sl: Slate, ours: str, cfg: detect.AlarmConfig,
                     budget: float = 0.10, others: list[str] | None = None,
                     label: str = "event") -> pd.DataFrame:
    """Within-trajectory paired advantage at a matched FAR, Holm-corrected.

    Every row carries `n_paired` **and** `cofire_bound` **and** `p_floor`, so an
    impossible n or an unreachable significance level is visible on the face of
    the table rather than in a footnote.
    """
    y = sl.label(label)
    neg = ~y
    tau = np.where(y, sl.tau_star, -1)

    cache: dict[str, np.ndarray] = {}

    def alarms(name):
        if name in cache:
            return cache[name]
        X = sl.scores[name]
        S = detect.statistic_matrix(X, cfg)
        thr = detect.threshold_for_far(detect.peak_statistic(X, cfg, stat=S)[neg],
                                       budget)
        a = (np.full(sl.n, -1, dtype=int) if not np.isfinite(thr)
             else detect.alarm_from_threshold(X, cfg, thr, stat=S))
        cache[name] = a
        return a

    if ours not in sl.scores:
        raise KeyError(f"{ours!r} is not in this slate; have {sorted(sl.scores)}")
    a = alarms(ours)
    elig = tau >= 0
    fa = elig & (a >= 0) & (a <= tau)
    requested = others or [s for s in sorted(sl.scores) if s != ours]
    # A comparator absent from THIS tranche is a gap in the cache, not a crash.
    # It is recorded rather than dropped silently, because "we beat this
    # baseline" must not quietly become "this baseline was never scored".
    others = [o for o in requested if o in sl.scores and o != ours]
    skipped = [o for o in requested if o not in sl.scores]

    rows, praw = [], []
    for o in others:
        b = alarms(o)
        fb = elig & (b >= 0) & (b <= tau)
        both = fa & fb
        diff = ((tau - a) - (tau - b)).astype(float)[both] * sl.snap_stride
        n = int(both.sum())
        p = exact_sign_flip_p(diff) if n else float("nan")
        praw.append(p)
        rows.append({
            "ours": ours, "other": o, "budget": float(budget),
            "n_eligible": int(elig.sum()),
            "recall_ours": float(fa[elig].mean()) if elig.any() else np.nan,
            "recall_other": float(fb[elig].mean()) if elig.any() else np.nan,
            "n_paired": n,
            "cofire_bound": cofire_bound(fa, fb, elig),
            "mean_advantage_steps": float(diff.mean()) if n else np.nan,
            "median_advantage_steps": float(np.median(diff)) if n else np.nan,
            "p_raw": p,
            "p_floor": sign_flip_resolution_floor(n) if n else np.nan,
        })
    df = pd.DataFrame(rows)
    df.attrs["skipped_not_in_slate"] = skipped
    if len(df):
        ok = np.isfinite(df["p_raw"].to_numpy())
        adj = np.full(len(df), np.nan)
        if ok.any():
            h = holm_bonferroni(df.loc[ok, "p_raw"].to_numpy())
            adj[ok] = h["p_adjusted"]
        df["p_holm"] = adj
        df["reachable"] = df["p_floor"] * len(df) < 0.05
        df["n_exceeds_bound"] = df["n_paired"] > df["cofire_bound"]
    return df


# ----------------------------------------------------------------------- labels
def label_audit(sl: Slate, kappa_c_ratio: float = 1.0) -> pd.DataFrame:
    """P(event) by sweep level, with both labels side by side.

    The decision rides on `attrs['subcritical_event_rate']`. Above 0.05 the
    parameter label is not the event label, an alarm before a subcritical event
    is a TRUE positive, and every FAR / recall / AUROC / n must be recomputed
    under the event label. At ~0 the labels agree and any paired n above the
    supercritical count is a bookkeeping error.

    Report both. Lead with the event label: the parameter label answers "was the
    system fragile", the event label answers "did coordination happen", and a
    detector is scored against the second.
    """
    sv = sl.sweep_value
    has = sl.event_label
    rows = []
    for lvl in np.unique(sv):
        m = sv == lvl
        with np.errstate(invalid="ignore"):
            med = float(np.nanmedian(np.where(has[m], sl.tau_star[m], np.nan))) \
                if has[m].any() else float("nan")
        rows.append({"sweep_value": float(lvl),
                     "supercritical": bool(lvl > kappa_c_ratio),
                     "n": int(m.sum()), "n_event": int(has[m].sum()),
                     "p_event": float(has[m].mean()) if m.any() else float("nan"),
                     "median_tau_star_snap": med})
    df = pd.DataFrame(rows)
    sub = sv <= kappa_c_ratio
    rate = float(has[sub].mean()) if sub.any() else 0.0
    df.attrs["subcritical_event_rate"] = rate
    df.attrs["supercritical_event_rate"] = float(has[~sub].mean()) if (~sub).any() else 0.0
    df.attrs["n_parameter_positive"] = int((~sub).sum())
    df.attrs["n_event_positive"] = int(has.sum())
    df.attrs["labels_agree"] = bool(rate <= 0.05)
    return df


