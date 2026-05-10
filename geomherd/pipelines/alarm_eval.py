"""Aggregate per-trajectory alarms into precision/recall/AUROC/lead panels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from geomherd.statistics import (
    auroc_with_bootstrap_ci,
    cluster_bootstrap_lead,
    paired_bootstrap_median_diff,
    wilson_ci,
)


def aggregate_lead_times(
    df: pd.DataFrame,
    detector_columns: list[str] | None = None,
    event_col: str = "event_onset_t",
    sweep_col: str = "sweep_value",
    seed_col: str = "seed_index",
) -> pd.DataFrame:
    if detector_columns is None:
        detector_columns = [c for c in df.columns if c.endswith("_alarm_t")]
    rows: list[dict[str, Any]] = []
    for det_col in detector_columns:
        method_name = det_col.removesuffix("_alarm_t")
        for sweep_value, sub in df.groupby(sweep_col):
            event = sub[event_col].to_numpy()
            alarm = sub[det_col].to_numpy()
            valid = (event >= 0) & (alarm >= 0)
            n = int(valid.sum())
            if n == 0:
                rows.append({
                    "method": method_name, "sweep_value": float(sweep_value),
                    "n_seeds": int(len(sub)), "n_fired": 0, "n_co_fired": 0,
                    "median_lead": float("nan"),
                    "fire_rate": 0.0, "fire_ci_lo": 0.0, "fire_ci_hi": 0.0,
                })
                continue
            leads = event[valid] - alarm[valid]
            leads_finite = leads[np.isfinite(leads) & (leads >= 0)]
            n_fired = int(np.sum(alarm >= 0))
            fire_rate, fire_lo, fire_hi = wilson_ci(n_fired, len(sub))
            rows.append({
                "method": method_name, "sweep_value": float(sweep_value),
                "n_seeds": int(len(sub)), "n_fired": n_fired,
                "n_co_fired": n,
                "median_lead": float(np.median(leads_finite)) if len(leads_finite) else float("nan"),
                "fire_rate": fire_rate,
                "fire_ci_lo": fire_lo, "fire_ci_hi": fire_hi,
            })
    return pd.DataFrame(rows)


def compute_co_firing_pairs(
    df: pd.DataFrame,
    method_a: str,
    method_b: str,
    event_col: str = "event_onset_t",
) -> tuple[np.ndarray, np.ndarray]:
    col_a = f"{method_a}_alarm_t"
    col_b = f"{method_b}_alarm_t"
    if col_a not in df.columns or col_b not in df.columns:
        return np.array([]), np.array([])
    event = df[event_col].to_numpy()
    a = df[col_a].to_numpy()
    b = df[col_b].to_numpy()
    valid = (event >= 0) & (a >= 0) & (b >= 0) & (a < event) & (b < event)
    if not valid.any():
        return np.array([]), np.array([])
    return event[valid] - a[valid], event[valid] - b[valid]


def compute_lead_time_panel(
    df: pd.DataFrame,
    geomherd_method: str = "geomherd",
    baseline_methods: list[str] | None = None,
    event_col: str = "event_onset_t",
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    rng = rng or np.random.default_rng(0)
    if baseline_methods is None:
        baseline_methods = []
        for c in df.columns:
            if c.endswith("_alarm_t"):
                m = c.removesuffix("_alarm_t")
                if m != geomherd_method:
                    baseline_methods.append(m)

    per_method = aggregate_lead_times(df, event_col=event_col)

    paired_rows: list[dict[str, Any]] = []
    for b in baseline_methods:
        leads_g, leads_b = compute_co_firing_pairs(df, geomherd_method, b, event_col=event_col)
        if len(leads_g) < 4:
            paired_rows.append({
                "baseline": b, "n_pairs": int(len(leads_g)),
                "median_diff": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"),
                "p_value": float("nan"),
            })
            continue
        boot = paired_bootstrap_median_diff(leads_g, leads_b, n_boot=10_000, rng=rng)
        paired_rows.append({
            "baseline": b, "n_pairs": int(boot["n_pairs"]),
            "median_diff": float(boot["diff"]),
            "ci_lo": float(boot["ci_lower"]), "ci_hi": float(boot["ci_upper"]),
            "p_value": float(boot["p_value"]),
        })

    g_alarm_col = f"{geomherd_method}_alarm_t"
    if g_alarm_col in df.columns:
        event = df[event_col].to_numpy()
        a = df[g_alarm_col].to_numpy()
        valid = (event >= 0) & (a >= 0)
        leads = event[valid] - a[valid]
        cluster = cluster_bootstrap_lead(leads, n_boot=10_000, rng=rng)
    else:
        cluster = {"median_lead": float("nan"), "ci_lower": float("nan"),
                   "ci_upper": float("nan"), "n_seeds": 0}

    return {
        "per_method_summary": per_method,
        "paired_vs_geomherd": pd.DataFrame(paired_rows),
        "cluster_bootstrap_geomherd": cluster,
    }
