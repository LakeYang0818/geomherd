#!/usr/bin/env python3
"""Recall AND lead at a matched, held-out false-alarm budget on the submission design.

`camera_ready_analyses.py` reads recall at a matched budget off the frozen panel.
Lead under the matched threshold needs the alarm time, so it needs the traces:
this script runs the rb1 held-out frontier (thresholds from even seeds, scored on
odd seeds, censored lead) on the geometry cache of the before/after run.

    python scripts/matched_far_lead.py --cache cache/traces --hash 42b06532a0bfd139

The hash is the `geometry_hash` in
results_rb1/before_after/E02_lead_time_cws_recall/run_meta.json.
Output: results_camera_ready/frontier_submission_design.csv, which the macro
emitter picks up when present.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd_ext import adapter, detect  # noqa: E402
from geomherd_ext.rb1_gate import heldout_frontier  # noqa: E402

SIGNALS = ["kappa_bar", "kappa_bar_hop", "kappa_pos_mean", "density", "act_collision",
           "order_param", "sandhu", "srinivasan", "lap_csad", "jiang", "csad_cck", "lsv",
           "scheffer"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", required=True, help="geometry_hash of the before/after run")
    ap.add_argument("--k-sigma", type=float, default=0.5, help="recall operating point")
    ap.add_argument("--baseline-w", type=int, default=10, help="CUSUM baseline, in snapshots")
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--out", default="results_camera_ready/frontier_submission_design.csv")
    a = ap.parse_args(argv)

    sl = adapter.load_slate(a.cache, a.hash, strict_length=False)
    cfg = detect.AlarmConfig(statistic="cusum", k_sigma=a.k_sigma, baseline_w=a.baseline_w)
    calib = np.asarray(sl.seeds) % 2 == 0
    fr = heldout_frontier(sl, cfg, [s for s in SIGNALS if s in sl.scores], a.budgets, calib)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fr.to_csv(out, index=False)
    (out.with_suffix(".meta.json")).write_text(json.dumps(
        {"cache": a.cache, "hash": a.hash, "k_sigma": a.k_sigma, "baseline_w": a.baseline_w,
         "budgets": a.budgets, "n_traces": int(sl.n)}, indent=2))
    print(f"wrote {out} ({len(fr)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
