"""GeomHerd paper pipeline — runs all eight canonical experiments end-to-end.

Replaces the older `run_complete_pipeline.py`, `run_end_to_end.py`,
`run_phase1.py`, `run_all_phase1.py`, `run_integrated.py`,
`run_proof_of_concept.py` (now archived under experiments/_legacy/).

Usage
-----
  python experiments/run_paper_pipeline.py            # full pipeline
  python experiments/run_paper_pipeline.py --offline  # skip experiments needing API keys
  python experiments/run_paper_pipeline.py --only 01,02,03

Each experiment runs as a subprocess so a failure in one does not
abort the rest. Final summary at the end.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------
# Experiment manifest
# ----------------------------------------------------------------------
# Each entry: (id, script, needs_api, depends_on)

PIPELINE = [
    ("01", "experiments/01_abm_validation.py",            False, []),
    ("02", "experiments/02_csad_curvature_bridge.py",     False, []),
    ("03", "experiments/03_agent_saturation_sweep.py",    False, []),
    ("04", "experiments/04_real_saturation_calibration.py", True,  []),
    ("05", "experiments/05_ews_liquidation_auc.py",       True,  ["04"]),
    ("06", "experiments/06_llm_sweep.py",                 True,  []),
    ("CC", "experiments/build_abm_corpus.py",             False, ["01"]),
    ("07", "experiments/07_transformer_forecasting.py",   False, ["CC"]),
    ("08", "experiments/08_strategy_comparison.py",       False, ["04", "07"]),
]


# ----------------------------------------------------------------------
def run_step(step_id: str, script: str) -> tuple[bool, float, str]:
    print(f"\n{'=' * 70}")
    print(f"  [{step_id}] {script}")
    print("=" * 70)
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, script],
        cwd=REPO_ROOT,
        check=False,
    )
    dt = time.time() - t0
    if proc.returncode == 0:
        return True, dt, "OK"
    return False, dt, f"exit code {proc.returncode}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--offline", action="store_true",
        help="Skip experiments that require external API keys (04, 05, 06).",
    )
    ap.add_argument(
        "--only", default="",
        help="Comma-separated list of step IDs to run (e.g. '01,02,03').",
    )
    ap.add_argument(
        "--llm-mock", action="store_true",
        help="Pass GEOMHERD_LLM_MODE=mock when running experiment 06.",
    )
    args = ap.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()}

    selected = []
    skipped = []
    completed_ids: set[str] = set()

    for step_id, script, needs_api, deps in PIPELINE:
        if only and step_id not in only:
            skipped.append((step_id, "not in --only"))
            continue
        if args.offline and needs_api:
            skipped.append((step_id, "needs API; --offline"))
            continue
        if any(d not in completed_ids and d not in only for d in deps):
            # Allow if user explicitly bypassed dependency tracking via --only
            if only:
                pass
            else:
                # Will only fire if a dependency was offline-skipped or earlier failed
                missing = [d for d in deps if d not in completed_ids]
                if missing:
                    skipped.append((step_id, f"depends on {missing}"))
                    continue
        selected.append((step_id, script))

    if not selected:
        print("No steps to run. Use --help for options.")
        return 0

    print(f"\nGeomHerd pipeline — running {len(selected)} step(s)")
    print(f"  Mode: {'offline' if args.offline else 'full'}")
    if skipped:
        print("  Skipped:")
        for sid, why in skipped:
            print(f"    [{sid}] {why}")

    if args.llm_mock:
        os.environ["GEOMHERD_LLM_MODE"] = "mock"

    results = []
    total_t0 = time.time()
    for step_id, script in selected:
        ok, dt, note = run_step(step_id, script)
        results.append((step_id, script, ok, dt, note))
        if ok:
            completed_ids.add(step_id)
    total_dt = time.time() - total_t0

    # Summary
    print(f"\n{'=' * 70}")
    print("  Pipeline summary")
    print("=" * 70)
    print(f"  {'ID':<5} {'Script':<54} {'Status':<8} {'Time':>8}")
    print(f"  {'-' * 5} {'-' * 54} {'-' * 8} {'-' * 8}")
    n_ok = 0
    for step_id, script, ok, dt, note in results:
        status = "PASS" if ok else "FAIL"
        if ok:
            n_ok += 1
        print(f"  {step_id:<5} {script:<54} {status:<8} {dt:>7.1f}s")
        if not ok:
            print(f"        ↳ {note}")
    print(f"  {'-' * 5} {'-' * 54} {'-' * 8} {'-' * 8}")
    print(f"  Total:  {n_ok}/{len(results)} passed   ({total_dt:.1f}s)")
    print()

    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
