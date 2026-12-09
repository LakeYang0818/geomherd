#!/usr/bin/env python3
"""Same-event lead of the kappa_bar alarm over each comparator separately (Table 2).

Uses the frozen before/after panel of the headline design and the same filter as
the earliest-price-side comparison (supercritical run, an event, both alarms before
tau*). Holm correction runs over the six single comparators of the submitted
Table 2 family: the three price-graph detectors, the co-exceedance proxy, LSV and
CSAD. Nothing is simulated; the script runs in seconds.

    python scripts/paired_by_comparator.py [--out results_camera_ready]

Output: paired_by_comparator.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.evaluation.metrics import agent_vs_price_lag  # noqa: E402

PANEL = "results_rb1/before_after/E02_lead_time_cws_recall/per_trajectory.csv"
FAMILY = ["srinivasan", "sandhu", "lap_csad", "jiang", "lsv", "csad_cck"]


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m, out, run = len(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default=str(ROOT / PANEL))
    ap.add_argument("--out", default=str(ROOT / "results_camera_ready"))
    a = ap.parse_args(argv)
    panel = pd.read_csv(a.panel)
    rows = []
    for c in FAMILY:
        r = agent_vs_price_lag(panel, "kappa_bar", [c], n_boot=10000)
        if not r["reportable"]:
            raise SystemExit(f"{c}: filter disabled, row not reportable")
        rows.append({"agent": "kappa_bar", "comparator": c, "n_paired": r["n_paired"],
                     "median_lag": r["median_lag"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                     "frac_agent_first": r["frac_agent_first"], "p_value": r["p_value"],
                     **{f"audit_{k}": v for k, v in r["audit"].items()}})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_value.to_numpy(dtype=float))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "paired_by_comparator.csv", index=False)
    print(df[["comparator", "n_paired", "median_lag", "ci_lo", "ci_hi", "frac_agent_first", "p_holm"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
