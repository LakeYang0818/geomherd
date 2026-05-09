"""extended_metrics.py — multi-axis evaluation framework for GeomHerd's sparse high-precision early-warning regime."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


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


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Standard AUROC computed by sorting scores; ties are broken via the
    expected-rank convention used by sklearn.metrics.roc_auc_score.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")

    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")

    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, all_s.size + 1)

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
    s_normed = (s - np.mean(s)) / (np.std(s) + 1e-12)
    a, b = 0.0, 0.0
    for _ in range(50):
        z = a * s_normed + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        gA = float(np.mean(s_normed * (p - y)))
        gB = float(np.mean(p - y))
        w = p * (1 - p)
        hAA = float(np.mean(s_normed * s_normed * w)) + 1e-6
        hBB = float(np.mean(w)) + 1e-6
        a -= gA / hAA
        b -= gB / hBB
    z = a * s_normed + b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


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


@dataclass
class DetectorRecord:
    """One trajectory × detector record fed into the aggregator."""
    trajectory_id: str
    detector_name: str
    is_supercritical: bool
    fired: bool
    score: float
    lead: Optional[float]
    n_steps: int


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


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    records = []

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
