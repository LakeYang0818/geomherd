#!/usr/bin/env python3
"""Does the curvature alarm precede alignment at a LOWER order-parameter threshold?

Reviewer dqwM asked whether the alarm on kappa_bar fires before the order
parameter V_a crosses a threshold below the event's 0.5. The alarm times come from
the frozen before/after panel; V_a(t) is re-simulated from the same config and
seeds (the simulator is deterministic, and the script checks that every event time
matches the panel). Runs counted: those that reach the event and whose alarm fires
before it, the filter of the paired comparison.

    python scripts/lower_threshold_timing.py

Output: results_camera_ready/lower_threshold_timing.{json,csv} and
results_camera_ready/order_parameter_crossings.csv (about a minute).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.pipelines import ExperimentConfig  # noqa: E402
from geomherd.pipelines.trajectory import simulate  # noqa: E402
from geomherd.statistics import exact_sign_flip_p  # noqa: E402
from geomherd.statistics.bootstrap import wilson_ci  # noqa: E402

CFG = "experiments/E02_lead_time_cws_recall/config_submission.yaml"
PANEL = "results_rb1/before_after/E02_lead_time_cws_recall/per_trajectory.csv"
THRESHOLDS = (0.3, 0.4)


def main() -> int:
    cfg = ExperimentConfig.load(ROOT / CFG)
    panel = pd.read_csv(ROOT / PANEL)
    runs = panel[["sweep_value", "seed", "event_t", "supercritical", "has_event"]] \
        .drop_duplicates(["sweep_value", "seed"])
    rows, mismatch = [], 0
    for r in runs.itertuples():
        out = simulate(cfg, float(r.sweep_value), int(r.seed))
        ev = out.event_time(cfg.substrate.theta_event)
        mismatch += int(ev != int(r.event_t))
        row = {"sweep_value": r.sweep_value, "seed": r.seed, "event_t": ev,
               "supercritical": bool(r.supercritical), "has_event": bool(r.has_event)}
        for th in THRESHOLDS:
            row[f"t_{int(th * 10)}"] = out.event_time(th)
        rows.append(row)
    V = pd.DataFrame(rows)
    if mismatch:
        raise SystemExit(f"{mismatch} event times differ from the frozen panel: code drifted")

    def timing(signal, th):
        a = panel[panel.signal == signal][["sweep_value", "seed", "alarm_t"]]
        d = V.merge(a, on=["sweep_value", "seed"])
        col = f"t_{int(th * 10)}"
        d = d[d.has_event & d.alarm_t.notna() & (d.alarm_t < d.event_t) & (d[col] >= 0)]
        lag = (d[col] - d.alarm_t).to_numpy(float)
        first, n = int((lag > 0).sum()), len(lag)
        lo, hi = wilson_ci(first, n)
        return {"signal": signal, "theta_low": th, "n": n,
                "median_lead_steps": float(np.median(lag)), "frac_first": first / n,
                "frac_first_lo": lo, "frac_first_hi": hi, "frac_tied": float((lag == 0).mean()),
                "p_signflip": float(exact_sign_flip_p(lag))}

    res = pd.DataFrame([timing(s, th) for s in ("kappa_bar", "density") for th in THRESHOLDS])
    out_dir = ROOT / "results_camera_ready"
    out_dir.mkdir(exist_ok=True)
    V.to_csv(out_dir / "order_parameter_crossings.csv", index=False)
    res.to_csv(out_dir / "lower_threshold_timing.csv", index=False)
    (out_dir / "lower_threshold_timing.json").write_text(json.dumps(
        {"source_panel": PANEL, "config": CFG, "event_t_mismatches": mismatch,
         "rows": res.to_dict(orient="records")}, indent=2))
    print(res.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
