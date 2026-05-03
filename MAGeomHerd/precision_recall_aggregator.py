"""
precision_recall_aggregator.py — Path B evaluation aggregator (2026-05-03).

Reads `raw_results.json` produced by the E1 head-to-head pipeline and writes
`precision_recall.json` with the full precision–recall + conditional-lead
metric set that the Path B paper framing requires.

The aggregator complements (not replaces) the existing
`diagnostics_health.json` / `lead_times_summary.json` / `paired_bootstrap.json`
files. Specifically:

- diagnostics_health.json gives fire rate split by super/sub.
- lead_times_summary.json gives median lead conditional on firing, but
  pools across all firings without distinguishing TP/FP.
- paired_bootstrap.json gives diff in lead time conditional on BOTH detectors
  firing.

What's NEW here:
- Per-detector confusion matrix (TP/FP/FN/TN) treating supercritical
  trajectories as positives and subcritical as negatives.
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 P R / (P + R).
- False alarm rate = FP / (FP + TN).
- Conditional precision-aware lead time: median lead among TPs only
  (not pooled with FP-on-supercritical).
- Operating-point sweeps if k_sigma_grid is provided.

The output JSON is structured by substrate, then by detector:

    {
      "cws": {
        "geomherd_kappa_bar": {
          "tp": 28, "fp": 3, "fn": 212, "tn": 157,
          "precision": 0.903,
          "recall": 0.117,
          "f1": 0.207,
          "fpr": 0.019,
          "conditional_lead_median": 272.0,
          "conditional_lead_ci": [160.0, 362.0],
          "n_supercritical": 240,
          "n_subcritical": 160
        },
        ...
      }
    }

Usage:

    # Standalone:
    python -m MAGeomHerd.precision_recall_aggregator \\
        --results-dir MAGeomHerd/results/E1_v34c_cws_scale2

    # From driver.py:
    from MAGeomHerd.precision_recall_aggregator import compute_pr_metrics
    pr = compute_pr_metrics(raw_results, supercritical_cutoff=1.0)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


def _normalize_raw_results_blob(raw: Any) -> Dict[str, Any]:
    """Accept dict substrate→traj list, or flat JSON list with ``substrate``."""
    if isinstance(raw, list):
        grouped: Dict[str, List[Any]] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            sub = str(item.get("substrate", "unknown"))
            grouped.setdefault(sub, []).append(item)
        return grouped
    if isinstance(raw, dict):
        return raw
    return {}


def _detector_block(traj: Dict[str, Any]) -> Dict[str, Any]:
    """E1 parallel runner uses ``diags``; older schema may use ``detectors``."""
    d = traj.get("detectors")
    if isinstance(d, dict) and d:
        return d
    d2 = traj.get("diags")
    if isinstance(d2, dict) and d2:
        return d2
    return {}


__all__ = [
    "compute_pr_metrics",
    "summarize_to_json",
]


# ============================================================================
# Core computation
# ============================================================================

def _bootstrap_median_ci(
    values: np.ndarray,
    n_boot: int = 5000,
    ci: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Bootstrap median + (lo, hi) percentile CI. Returns (NaN, NaN, NaN) if empty."""
    if rng is None:
        rng = np.random.default_rng(20260503)
    if values.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    if values.size == 1:
        v = float(values[0])
        return (v, v, v)
    medians = np.empty(n_boot, dtype=np.float64)
    n = values.size
    for b in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        medians[b] = float(np.median(sample))
    lo = float(np.percentile(medians, (1 - ci) / 2 * 100))
    hi = float(np.percentile(medians, (1 + ci) / 2 * 100))
    return (float(np.median(values)), lo, hi)


def _classify_trajectory(
    traj: Dict[str, Any],
    detector_name: str,
    supercritical_cutoff: float,
    require_positive_lead: bool,
) -> Tuple[bool, bool, Optional[float]]:
    """
    Classify one trajectory for one detector.

    Returns (is_supercritical, predicted_positive, lead_or_None) where:
    - is_supercritical: ground-truth label from sweep_value > cutoff
    - predicted_positive: detector's binary decision after lead-gating policy
    - lead_or_None: event_t - alarm_t when both are defined, else None

    Lead-gating policy
    ------------------
    The 'predicted_positive' label is the detector's prediction after
    applying the EWS-specific rule that firing AFTER the event is
    uninformative:

    - Subcritical trajectory + alarm_t set → predicted_positive=True (FP),
      lead=None (no event to compare).
    - Supercritical + alarm_t set + event_t None → defensive: predicted=False.
    - Supercritical + alarm_t set + lead > 0 → predicted_positive=True (TP),
      with lead recorded.
    - Supercritical + alarm_t set + lead <= 0 + require_positive_lead=True →
      predicted_positive=False (FN), lead recorded but unused.
    - Supercritical + alarm_t set + lead <= 0 + require_positive_lead=False →
      predicted_positive=True (TP), with negative lead recorded.
    """
    kappa_oc = float(traj.get("sweep_value", 0.0))
    is_super = kappa_oc > supercritical_cutoff

    det = (_detector_block(traj).get(detector_name, {}) or {})
    alarm_raw = det.get("alarm_t", None)
    if alarm_raw is None or int(alarm_raw) < 0:
        return is_super, False, None
    alarm_t = int(alarm_raw)
    event_t = traj.get("event_t", None)
    if event_t is None or int(event_t) < 0:
        # Supercritical but no usable event anchor
        if not is_super:
            return is_super, True, None
        return is_super, False, None

    if not is_super:
        # Subcritical: fire is unconditionally an FP. No meaningful lead concept.
        return is_super, True, None

    # Supercritical from here on
    lead = float(event_t) - float(alarm_t)

    if require_positive_lead and lead <= 0:
        # Post-event fire on a supercritical: under the gating policy this
        # is reclassified as FN (the detector did not provide useful early warning).
        return is_super, False, lead

    return is_super, True, lead


def _names_present(raw_results: Dict[str, Any]) -> List[str]:
    """Detector names that appear in any trajectory's detectors dict."""
    names: set = set()
    for substrate, traj_list in raw_results.items():
        if substrate.startswith("_"):
            continue
        if not isinstance(traj_list, list):
            continue
        for traj in traj_list:
            for n in _detector_block(traj).keys():
                names.add(n)
    return sorted(names)


def compute_pr_metrics(
    raw_results: Dict[str, Any],
    supercritical_cutoff: float = 1.0,
    require_positive_lead: bool = True,
    n_boot: int = 5000,
    seed: int = 20260503,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Compute per-substrate, per-detector precision–recall + conditional-lead
    metrics from a raw_results dictionary.

    Args:
      raw_results: dict mapping substrate name to list of trajectory dicts.
        Each trajectory must have:
          - 'sweep_value': float, the κ-over-κc value
          - 'event_t': int or None, simulator step of the herding event
          - 'detectors': dict mapping detector name to dict with 'alarm_t'
      supercritical_cutoff: trajectories with sweep_value > cutoff are positives.
      require_positive_lead: if True, fires with lead <= 0 do not count as TPs.
      n_boot: bootstrap resamples for conditional-lead CI.
      seed: RNG seed for bootstrap.

    Returns:
      Nested dict {substrate: {detector: {metric: value}}}.
    """
    raw_results = _normalize_raw_results_blob(raw_results)
    rng = np.random.default_rng(seed)
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}

    detector_names = _names_present(raw_results)

    for substrate, traj_list in raw_results.items():
        if substrate.startswith("_"):
            continue
        if not isinstance(traj_list, list):
            continue

        sub_out: Dict[str, Dict[str, Any]] = {}
        for det_name in detector_names:
            tp = fp = fn = tn = 0
            tp_leads: List[float] = []
            fp_leads: List[float] = []  # for diagnostic curiosity

            for traj in traj_list:
                is_super, fired, lead = _classify_trajectory(
                    traj, det_name, supercritical_cutoff, require_positive_lead
                )

                if is_super and fired:
                    tp += 1
                    if lead is not None:
                        tp_leads.append(lead)
                elif is_super and not fired:
                    fn += 1
                elif (not is_super) and fired:
                    fp += 1
                    if lead is not None:
                        fp_leads.append(lead)
                else:  # not is_super and not fired
                    tn += 1

            n_super = tp + fn
            n_sub = fp + tn

            precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
            recall = tp / n_super if n_super > 0 else float("nan")
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0 and not math.isnan(precision)
                and not math.isnan(recall)
                else float("nan")
            )
            fpr = fp / n_sub if n_sub > 0 else float("nan")

            tp_leads_arr = np.asarray(tp_leads, dtype=np.float64)
            cond_lead_med, cond_lead_lo, cond_lead_hi = _bootstrap_median_ci(
                tp_leads_arr, n_boot=n_boot, rng=rng
            )

            sub_out[det_name] = {
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "n_supercritical": int(n_super),
                "n_subcritical": int(n_sub),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "fpr": fpr,
                "conditional_lead_median": cond_lead_med,
                "conditional_lead_ci": [cond_lead_lo, cond_lead_hi],
                "tp_lead_count": len(tp_leads),
                "fp_lead_count": len(fp_leads),
            }
        out[substrate] = sub_out

    out["_meta"] = {
        "supercritical_cutoff": supercritical_cutoff,
        "require_positive_lead": require_positive_lead,
        "n_boot": n_boot,
        "seed": seed,
        "detector_names": detector_names,
    }
    return out


# ============================================================================
# JSON I/O helpers
# ============================================================================

def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if math.isnan(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON-serializable: {type(obj).__name__}")


def _safe_load_results(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"raw_results.json not found at: {path}")
    txt = path.read_text()
    # Handle the literal-NaN convention from earlier numpy.json output
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return json.loads(txt.replace("NaN", "null"))


def summarize_to_json(
    results_dir: Path,
    supercritical_cutoff: float = 1.0,
    require_positive_lead: bool = True,
    output_filename: str = "precision_recall.json",
) -> Path:
    """
    Read raw_results.json from results_dir and write precision_recall.json
    next to it. Returns the output path.
    """
    raw_path = results_dir / "raw_results.json"
    raw = _safe_load_results(raw_path)

    pr = compute_pr_metrics(
        raw,
        supercritical_cutoff=supercritical_cutoff,
        require_positive_lead=require_positive_lead,
    )

    out_path = results_dir / output_filename
    out_path.write_text(json.dumps(pr, indent=2, default=_json_default))
    return out_path


# ============================================================================
# Pretty-printing for human review
# ============================================================================

def _fmt(x: Any, w: int = 8, prec: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "·".rjust(w)
    if isinstance(x, float):
        return f"{x:.{prec}f}".rjust(w)
    return str(x).rjust(w)


def print_table(pr: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    """Print a per-substrate table to stdout for human inspection."""
    for substrate, sub_out in pr.items():
        if substrate.startswith("_"):
            continue
        print(f"\n=== {substrate} ===")
        header = (
            f"{'detector':>22}  "
            f"{'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4}  "
            f"{'precision':>9} {'recall':>7} {'F1':>6} {'FPR':>6}  "
            f"{'cond_lead':>10} {'CI_lo':>7} {'CI_hi':>7}"
        )
        print(header)
        print("-" * len(header))
        for det_name, m in sub_out.items():
            ci = m.get("conditional_lead_ci") or [None, None]
            print(
                f"{det_name:>22}  "
                f"{_fmt(m.get('tp'), 4, 0)} "
                f"{_fmt(m.get('fp'), 4, 0)} "
                f"{_fmt(m.get('fn'), 4, 0)} "
                f"{_fmt(m.get('tn'), 4, 0)}  "
                f"{_fmt(m.get('precision'), 9, 3)} "
                f"{_fmt(m.get('recall'), 7, 3)} "
                f"{_fmt(m.get('f1'), 6, 3)} "
                f"{_fmt(m.get('fpr'), 6, 3)}  "
                f"{_fmt(m.get('conditional_lead_median'), 10, 1)} "
                f"{_fmt(ci[0], 7, 1)} "
                f"{_fmt(ci[1], 7, 1)}"
            )


# ============================================================================
# CLI
# ============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing raw_results.json (e.g. MAGeomHerd/results/E1_v34c_cws_scale2)",
    )
    ap.add_argument(
        "--supercritical-cutoff",
        type=float,
        default=1.0,
        help="Trajectories with sweep_value > cutoff are positives (default 1.0).",
    )
    ap.add_argument(
        "--no-lead-gate",
        action="store_true",
        help="Do NOT require positive lead for TP. Default is to require lead > 0.",
    )
    ap.add_argument(
        "--output-filename",
        default="precision_recall.json",
        help="Output filename (default precision_recall.json).",
    )
    ap.add_argument(
        "--print-table",
        action="store_true",
        help="Pretty-print the per-substrate table to stdout.",
    )
    args = ap.parse_args()

    out_path = summarize_to_json(
        args.results_dir,
        supercritical_cutoff=args.supercritical_cutoff,
        require_positive_lead=not args.no_lead_gate,
        output_filename=args.output_filename,
    )
    print(f"wrote {out_path}")

    if args.print_table:
        pr = json.loads(out_path.read_text())
        print_table(pr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
