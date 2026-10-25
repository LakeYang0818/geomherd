
"""One table per run, carrying every number a claim is allowed to rest on.

The experiment layer previously emitted eleven artifacts and left the choice of
which number to quote to whoever was writing at the time. That is how a lead
measured at a false-alarm rate of 0.91 ended up in an abstract next to an AUROC
measured at a different operating point, and how a control that beats the method
ended up in a separate paragraph from the method it beats.

The slate fixes the composition rather than the numbers. Every signal appears on
one row with its family, its discrimination, its alarm behaviour and its lead
guards, so the free structural family sits in the same table as the geometry and
a reader cannot see one without the other. `lead_reportable` travels with the
lead, so a table builder that honours it cannot print a lead the design could
not have measured.

    from geomherd.evaluation import build_panel, write_slate
    panel = build_panel(traces, signals, k_sigma, h_sigma, baseline_window)
    write_slate(panel, "results/E02_lead_time_cws_recall")
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.evaluation.metrics import (
    MIN_RUNWAY_SNAPSHOTS,
    lead_summary,
    runway_diagnostics,
    score_discrimination,
)
from geomherd.evaluation.orientation import (
    CONTROL_SIGNALS,
    GEOMETRY_SIGNALS,
    PRICE_GRAPH_SIGNALS,
    STRUCTURAL_SIGNALS,
    HIGHER_IS_ALARM,
    is_declared,
    is_mechanism_declared,
    mechanism_audit,
)

__all__ = ["family_of", "reportable_slate", "write_slate"]


def family_of(signal: str) -> str:
    """Which comparison family a signal belongs to.

    Order matters. `density` is both a structural statistic and the control the
    negative result is built on, and it is filed as structural, because the
    question it answers is whether geometry beats the free statistics of its own
    graph rather than whether it beats an arbitrary control.
    """
    base = signal[:-8] if signal.endswith("_guarded") else signal
    if base in STRUCTURAL_SIGNALS:
        return "structural"
    if base in GEOMETRY_SIGNALS:
        return "geometry"
    if base in PRICE_GRAPH_SIGNALS:
        return "price_graph"
    if base in CONTROL_SIGNALS:
        return "control"
    return "comparator"


def reportable_slate(panel: pd.DataFrame, signals=None, *,
                     n_boot_lead: int = 2000, n_boot_auroc: int = 2000,
                     min_runway_snapshots: int = MIN_RUNWAY_SNAPSHOTS
                     ) -> pd.DataFrame:
    """One row per signal, sorted by family then discrimination."""
    if signals is None:
        signals = list(dict.fromkeys(panel["signal"].tolist()))
    rows = []
    for sig in signals:
        if sig not in set(panel["signal"]):
            continue
        ls = lead_summary(panel, sig, n_boot=n_boot_lead,
                          min_runway_snapshots=min_runway_snapshots)
        ds = score_discrimination(panel, sig, n_boot=n_boot_auroc)
        ci = ds.get("auroc_ci") or (float("nan"), float("nan"))
        rows.append({
            "signal": sig,
            "family": family_of(sig),
            "direction": "up" if HIGHER_IS_ALARM.get(sig, True) else "down",
            "orientation_declared": is_declared(sig),
            "orientation_from_mechanism": is_mechanism_declared(sig),
            "auroc_score": ds["auroc_score"],
            "auroc_ci_lo": ci[0], "auroc_ci_hi": ci[1],
            "auroc_binarised_alarm": ds["auroc_binarised_alarm"],
            "recall": ls["recall"], "far": ls["far"],
            "arl0_snapshots": ls["arl0_snapshots"],
            "median_lead": ls["median_lead"],
            "lead_ci_lo": ls["lead_ci_lo"], "lead_ci_hi": ls["lead_ci_hi"],
            "attainable_lead_median_steps": ls["attainable_lead_median_steps"],
            "lead_ceiling_ratio": ls["lead_ceiling_ratio"],
            "frac_fired_at_earliest_snapshot": ls["frac_fired_at_earliest_snapshot"],
            "lead_vs_event_corr": ls["lead_vs_event_corr"],
            "lead_vs_alarm_corr": ls["lead_vs_alarm_corr"],
            "median_detection_window_snapshots": ls["median_detection_window_snapshots"],
            "runway_ok": ls["runway_ok"],
            "lead_exceeds_pool_ceiling": ls["lead_exceeds_pool_ceiling"],
            "lead_reportable": ls["lead_reportable"],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    order = {"geometry": 0, "structural": 1, "control": 2,
             "price_graph": 3, "comparator": 4}
    df["_o"] = df["family"].map(order).fillna(9)
    df = df.sort_values(["_o", "auroc_score"], ascending=[True, False])
    return df.drop(columns=["_o"]).reset_index(drop=True)


def write_slate(panel: pd.DataFrame, out_dir, signals=None, *,
                n_boot_lead: int = 2000, n_boot_auroc: int = 2000,
                min_runway_snapshots: int = MIN_RUNWAY_SNAPSHOTS) -> dict:
    """Write `slate.csv`, `runway.json` and `mechanism_disclosure.csv`.

    Returns the runway block, because it is the thing a caller has to branch on.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = reportable_slate(panel, signals, n_boot_lead=n_boot_lead,
                          n_boot_auroc=n_boot_auroc,
                          min_runway_snapshots=min_runway_snapshots)
    df.to_csv(out / "slate.csv", index=False)

    rw = runway_diagnostics(panel, min_runway_snapshots)
    rw["n_trajectories"] = int(panel[["sweep_value", "seed"]].drop_duplicates().shape[0])
    rw["n_supercritical"] = int(panel[panel["supercritical"].astype(bool)]
                                [["sweep_value", "seed"]].drop_duplicates().shape[0])
    rw["sweep_values"] = sorted(float(v) for v in panel["sweep_value"].unique())
    rw["n_seeds"] = int(panel["seed"].nunique())
    rw["horizon_steps"] = int(np.nanmedian(panel["horizon"].to_numpy(dtype=float)))
    rw["n_snapshots"] = int(np.nanmedian(panel["n_snapshots"].to_numpy(dtype=float)))
    (out / "runway.json").write_text(json.dumps(rw, indent=2))

    pd.DataFrame(mechanism_audit()).to_csv(out / "mechanism_disclosure.csv", index=False)
    return rw


