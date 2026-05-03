"""
extended_metrics.py — multi-axis evaluation framework for GeomHerd's
sparse high-precision early-warning regime.

Adopts the seven-axis evaluation philosophy recommended in the deep
research (objective 6) drawing on:
  - McDermott et al. 2024 (ICML) on AUPRC under class imbalance
  - Page 1954 / Pollak 1985 (ETTD as the canonical EWS metric)
  - Bury et al. 2021 (Brier score for probabilistic EWS forecasts)
  - Nikolopoulos 2025 (RES-stable thresholding for rare-event regimes)
  - Scheffer et al. 2009 (lag-1 AC, variance, skewness sanity checks)

Inputs
-------
For each (substrate, detector) pair we expect:
  - per-trajectory ground-truth label (1 = supercritical / event,
                                       0 = subcritical / null)
  - per-trajectory binary alarm decision (TP/FP/FN/TN)
  - per-trajectory continuous detector score (CUSUM statistic value
    at decision time, for AUROC/AUPRC/Brier)
  - per-trajectory lead time (event_t - alarm_t, for TPs)
  - per-trajectory simulator-step count (for FAR-per-day normalization)

Outputs
--------
A nested JSON object covering all seven axes, suitable for direct
rendering of paper tables 5.2/5.3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# Axis 1-2: precision/recall/F1/FAR (re-exported from the existing aggregator)
# ----------------------------------------------------------------------------

def basic_classification_metrics(
    tp: int, fp: int, fn: int, tn: int,
) -> Dict[str, float]:
    n_pos = tp + fn
    n_neg = fp + tn
    p = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    r = tp / n_pos if n_pos > 0 else float("nan")
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 and not (math.isnan(p) or math.isnan(r)) else float("nan")
    fpr = fp / n_neg if n_neg > 0 else float("nan")
    return {"precision": p, "recall": r, "f1": f1, "fpr": fpr}


# ----------------------------------------------------------------------------
# Axis 3: AUROC and AUPRC (with bootstrap CIs)
# ----------------------------------------------------------------------------

def _trapezoidal_auc(x: np.ndarray, y: np.ndarray) -> float:
    """Trapezoidal area under (x, y), assuming x is sorted ascending."""
    return float(np.trapz(y, x))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Standard AUROC computed by sorting scores; ties are broken via the
    expected-rank convention used by sklearn.metrics.roc_auc_score.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")

    # Mann-Whitney U
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")

    # Rank-sum approach (handles ties)
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, all_s.size + 1)

    # Average ranks for ties
    sorted_s = all_s[order]
    i = 0
    while i < sorted_s.size:
        j = i
        while j + 1 < sorted_s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            avg = np.mean(ranks[order[i:j + 1]])
            ranks[order[i:j + 1]] = avg
        i = j + 1

    pos_ranks = ranks[: pos.size]
    U = float(pos_ranks.sum() - pos.size * (pos.size + 1) / 2.0)
    return U / (pos.size * neg.size)


def auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Average-precision style AUPRC.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = s.size
    if n == 0 or y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = 0
    fp = 0
    n_pos = int(y.sum())
    ap = 0.0
    for i in range(n):
        if y_sorted[i] == 1:
            tp += 1
            precision_at_i = tp / (tp + fp)
            ap += precision_at_i / n_pos
        else:
            fp += 1
    return float(ap)


def auroc_with_ci(
    scores: np.ndarray, labels: np.ndarray, n_boot: int = 2000, seed: int = 20260503,
) -> Tuple[float, float, float]:
    """AUROC with paired-bootstrap CI."""
    rng = np.random.default_rng(seed)
    base = auroc(scores, labels)
    n = scores.size
    if n < 5 or math.isnan(base):
        return base, float("nan"), float("nan")
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = auroc(scores[idx], labels[idx])
    return base, float(np.percentile(boots[~np.isnan(boots)], 2.5)), float(np.percentile(boots[~np.isnan(boots)], 97.5))


# ----------------------------------------------------------------------------
# Axis 4: Conditional median lead-time + ETTD (Expected Time to Detection)
# ----------------------------------------------------------------------------

def conditional_lead_metrics(
    tp_leads: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20260503,
) -> Dict[str, Any]:
    """
    Among true positives only, report:
      - median lead time
      - mean lead time (= ETTD; subject to FAR ceiling reported separately)
      - 25th / 75th percentile
      - bootstrap CI on the median
    """
    rng = np.random.default_rng(seed)
    leads = np.asarray(tp_leads, dtype=np.float64)
    leads = leads[np.isfinite(leads)]
    if leads.size == 0:
        return {
            "n_tp_with_lead": 0,
            "median_lead": float("nan"),
            "mean_lead_ETTD": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
        }
    if leads.size == 1:
        v = float(leads[0])
        return {
            "n_tp_with_lead": 1,
            "median_lead": v,
            "mean_lead_ETTD": v,
            "p25": v, "p75": v, "ci_lo": v, "ci_hi": v,
        }
    boots = np.empty(n_boot, dtype=np.float64)
    n = leads.size
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(np.median(leads[idx]))
    return {
        "n_tp_with_lead": int(n),
        "median_lead": float(np.median(leads)),
        "mean_lead_ETTD": float(np.mean(leads)),
        "p25": float(np.percentile(leads, 25)),
        "p75": float(np.percentile(leads, 75)),
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
    }


# ----------------------------------------------------------------------------
# Axis 5: Brier score for probabilistic forecasts
# ----------------------------------------------------------------------------

def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Brier score = mean((p - y)²). Lower is better; 0 is perfect."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def calibrate_score_to_prob(
    scores: np.ndarray, labels: np.ndarray,
) -> np.ndarray:
    """
    Convert raw detector scores to calibrated probabilities via Platt
    scaling (logistic regression on a single feature, no sklearn dependency).
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n = s.size
    if n == 0:
        return np.array([])
    # Robust min-max + closed-form logistic fit via gradient steps
    s_normed = (s - np.mean(s)) / (np.std(s) + 1e-12)
    # Newton-Raphson, 50 iterations
    a, b = 0.0, 0.0
    for _ in range(50):
        z = a * s_normed + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        # Gradient
        gA = float(np.mean(s_normed * (p - y)))
        gB = float(np.mean(p - y))
        # Hessian diagonal approx
        w = p * (1 - p)
        hAA = float(np.mean(s_normed * s_normed * w)) + 1e-6
        hBB = float(np.mean(w)) + 1e-6
        a -= gA / hAA
        b -= gB / hBB
    z = a * s_normed + b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ----------------------------------------------------------------------------
# Axis 6: FAR per simulator-day
# ----------------------------------------------------------------------------

def far_per_day(
    n_false_alarms: int,
    total_subcritical_steps: int,
    steps_per_day: int = 200,
) -> float:
    """
    False-alarm rate per simulator-day, normalizing by exposure time.
    'steps_per_day' parameterizes the substrate's natural unit; for the
    CWS substrate, 200 steps ≈ one trading day at high frequency.
    """
    if total_subcritical_steps <= 0:
        return float("nan")
    return float(n_false_alarms) / (total_subcritical_steps / steps_per_day)


# ----------------------------------------------------------------------------
# Axis 7: Critical-slowing-down sanity check (Scheffer et al. 2009)
# ----------------------------------------------------------------------------

def critical_slowing_down(
    trace: np.ndarray,
    pre_window: Tuple[int, int],
    drift_window: Tuple[int, int],
) -> Dict[str, float]:
    """
    Compute the three classical EWS indicators (lag-1 autocorrelation,
    variance, skewness) on a pre-event window and a near-event window,
    and report whether each indicator INCREASES near the event.

    Args:
      trace: 1-D time series (e.g., κ̄_OR(t) or kappa_pos_mean(t))
      pre_window: (lo, hi) timesteps for the calm baseline window
      drift_window: (lo, hi) timesteps for the near-event drift window

    Returns:
      Dict with for each of {ar1, var, skew}:
        - pre_value: indicator value on the pre-window
        - drift_value: indicator value on the drift-window
        - delta: drift - pre
        - increases: bool, whether the EWS indicator rises as predicted
    """
    x = np.asarray(trace, dtype=np.float64)
    out: Dict[str, float] = {}

    def _seg(a, b):
        s = x[a:b]
        return s[np.isfinite(s)]

    pre = _seg(*pre_window)
    drift = _seg(*drift_window)

    def _ar1(s):
        if s.size < 5:
            return float("nan")
        return float(np.corrcoef(s[:-1], s[1:])[0, 1])

    def _skew(s):
        if s.size < 5:
            return float("nan")
        m, sd = float(np.mean(s)), float(np.std(s))
        if sd < 1e-12:
            return float("nan")
        return float(np.mean(((s - m) / sd) ** 3))

    for name, fn in [("ar1", _ar1), ("var", lambda s: float(np.var(s))), ("skew", _skew)]:
        pre_v = fn(pre)
        drift_v = fn(drift)
        out[f"{name}_pre"] = pre_v
        out[f"{name}_drift"] = drift_v
        if math.isnan(pre_v) or math.isnan(drift_v):
            out[f"{name}_increases"] = False
            out[f"{name}_delta"] = float("nan")
        else:
            out[f"{name}_delta"] = drift_v - pre_v
            out[f"{name}_increases"] = drift_v > pre_v
    return out


# ----------------------------------------------------------------------------
# Top-level aggregator
# ----------------------------------------------------------------------------

@dataclass
class DetectorRecord:
    """One trajectory × detector record fed into the aggregator."""
    trajectory_id: str
    detector_name: str
    is_supercritical: bool
    fired: bool
    score: float                  # CUSUM statistic value at decision time
    lead: Optional[float]         # event_t - alarm_t, only if fired and event known
    n_steps: int                  # length of the trace (for FAR-per-day)


def aggregate_extended_metrics(
    records: Sequence[DetectorRecord],
    steps_per_day: int = 200,
) -> Dict[str, Any]:
    """
    Group records by detector and compute the full 7-axis metric panel.
    """
    by_det: Dict[str, List[DetectorRecord]] = {}
    for r in records:
        by_det.setdefault(r.detector_name, []).append(r)

    out: Dict[str, Any] = {}
    for det_name, recs in by_det.items():
        # Confusion matrix
        tp = sum(1 for r in recs if r.is_supercritical and r.fired)
        fp = sum(1 for r in recs if (not r.is_supercritical) and r.fired)
        fn = sum(1 for r in recs if r.is_supercritical and (not r.fired))
        tn = sum(1 for r in recs if (not r.is_supercritical) and (not r.fired))

        basic = basic_classification_metrics(tp, fp, fn, tn)

        scores = np.array([r.score for r in recs], dtype=np.float64)
        labels = np.array([1 if r.is_supercritical else 0 for r in recs], dtype=np.int64)
        auroc_v, auroc_lo, auroc_hi = auroc_with_ci(scores, labels, n_boot=1000)
        auprc_v = auprc(scores, labels)

        tp_leads = np.array(
            [r.lead for r in recs if r.is_supercritical and r.fired and r.lead is not None],
            dtype=np.float64,
        )
        lead = conditional_lead_metrics(tp_leads, n_boot=1000)

        # Brier on calibrated probabilities
        probs = calibrate_score_to_prob(scores, labels) if scores.size > 1 else scores
        brier = brier_score(probs, labels)

        sub_steps = sum(r.n_steps for r in recs if not r.is_supercritical)
        far_day = far_per_day(fp, sub_steps, steps_per_day=steps_per_day)

        out[det_name] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_super": tp + fn, "n_sub": fp + tn,
            **basic,
            "auroc": auroc_v, "auroc_ci": [auroc_lo, auroc_hi],
            "auprc": auprc_v,
            "conditional_lead": lead,
            "brier_score": brier,
            "far_per_day": far_day,
        }
    return out


# ----------------------------------------------------------------------------
# Smoke test
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    records = []

    # 30 supercriticals: detector fires on 25 of them, with leads ~ N(250, 50)
    for i in range(30):
        fires = i < 25
        lead = float(rng.normal(250, 50)) if fires else None
        records.append(DetectorRecord(
            trajectory_id=f"super_{i:03d}",
            detector_name="geomherd_kappa_bar_v2",
            is_supercritical=True,
            fired=fires,
            score=float(rng.normal(8.0 if fires else 2.0, 1.0)),
            lead=lead,
            n_steps=1500,
        ))

    # 20 subcriticals: detector fires on 1 of them (FP)
    for i in range(20):
        fires = i == 0
        records.append(DetectorRecord(
            trajectory_id=f"sub_{i:03d}",
            detector_name="geomherd_kappa_bar_v2",
            is_supercritical=False,
            fired=fires,
            score=float(rng.normal(6.0 if fires else 1.0, 1.0)),
            lead=None,
            n_steps=1500,
        ))

    metrics = aggregate_extended_metrics(records, steps_per_day=200)

    for det, m in metrics.items():
        print(f"=== {det} ===")
        print(f"  TP/FP/FN/TN:        {m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}")
        print(f"  precision/recall:   {m['precision']:.3f} / {m['recall']:.3f}")
        print(f"  F1:                 {m['f1']:.3f}")
        print(f"  AUROC (95% CI):     {m['auroc']:.3f}  [{m['auroc_ci'][0]:.3f}, {m['auroc_ci'][1]:.3f}]")
        print(f"  AUPRC:              {m['auprc']:.3f}")
        print(f"  cond. lead median:  {m['conditional_lead']['median_lead']:+.0f} steps  "
              f"(ETTD={m['conditional_lead']['mean_lead_ETTD']:+.0f})")
        print(f"  Brier score:        {m['brier_score']:.4f}")
        print(f"  FAR per day:        {m['far_per_day']:.4f}")
