"""Sprint 4 S1: App E sensitivity sweeps.

The masterplan App E calls for sensitivity of the headline lead-time Δ
to four hyperparameters:
  - N           population size, levels {200, 500, 1000}
  - T_w         window length, levels {80, 120, 160}
  - sigma       CWS noise stdev, levels {0.05, 0.10, 0.20}
  - theta_LLM   LLM-agent temperature, levels {0.3, 0.5, 0.7}

For each (parameter, level) we re-run the headline E1 protocol with 20
seeds (one tenth of the headline n=80 to keep wall-clock manageable) and
report median Δ and its 95% bootstrap CI. The result is App E Table 8 +
figure: a 2×2 panel of dose-response curves.

This task DEPENDS on Sprint 2 having closed: it needs the realized CTZ
substrate (Sprint 2 A) for the cross-substrate sensitivity row, the
realized LLM-agent (Sprint 2 B) for the θ_LLM row, and the closed Vicsek
(Sprint 2 C) for the σ-noise row.

Inputs:
  - Sprint 2 outputs at results/sprint_2/{A,B,C}/summary.json
  - Closed Sprint 1.5c CWS run for the baseline operating point
Outputs:
  - results/sprint_4/S1_appE_sensitivity/per_run.csv
  - results/sprint_4/S1_appE_sensitivity/summary.json
  - paper/figures/fig_appE_sensitivity.png  (built by MAGeomHerd/paper_assets/)

Note. This is a launcher: it shells out to the existing E1 driver with
overridden config. The total compute is ~720 single-core runs at ~15s
each → ~3h on a 64-core node. The script honors --quick which reduces
to 5 seeds per cell for smoke-testing in ~20 minutes.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import math

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
E1_MODULE = "MAGeomHerd.experiments.E1_lead_time_headtohead"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("S1")


SWEEP_GRID = {
    "N":         [200, 500, 1000],
    "T_w":       [80, 120, 160],
    "sigma":     [0.05, 0.10, 0.20],
    "theta_LLM": [0.3, 0.5, 0.7],
}
BASELINE_OP = {"N": 500, "T_w": 120, "sigma": 0.10, "theta_LLM": 0.5}


def check_prereqs() -> Tuple[bool, List[str]]:
    """Verify Sprint 2 outputs exist before launching the long-pole."""
    def _has(*names: str) -> bool:
        for n in names:
            for root in (
                REPO_ROOT / "results/sprint_2",
                REPO_ROOT / "MAGeomHerd/results/sprint_2",
            ):
                if (root / n / "summary.json").exists():
                    return True
        return False

    missing: List[str] = []
    if not _has("A_ctz_path_a", "v35_ctz_path_a"):
        missing.append("CTZ sprint_2 summary (A_ctz_path_a or v35_ctz_path_a)")
    if not _has("B_llm_agent_fix", "v35_llm_agent"):
        missing.append("LLM sprint_2 summary (B_llm_agent_fix or v35_llm_agent)")
    if not _has("C_vicsek", "v35_vicsek"):
        missing.append("Vicsek sprint_2 summary (C_vicsek or v35_vicsek)")
    return (len(missing) == 0), missing


def _headline_delta_from_cell(cell_dir: Path) -> Tuple[str, Dict]:
    path = cell_dir / "delta_agent_vs_corr.json"
    data = json.loads(path.read_text())
    for sub in ("cws", "ctz", "llm_agent"):
        if sub in data:
            return sub, data[sub]
    if not data:
        raise ValueError("empty delta_agent_vs_corr.json")
    k = next(iter(data))
    return k, data[k]


def _cell_result_from_e1_out(
    param: str, level, n_seeds: int, cell_dir: Path,
) -> Dict:
    sub, d = _headline_delta_from_cell(cell_dir)
    med = d.get("median_delta")
    ok = med is not None and isinstance(med, (int, float)) and math.isfinite(med)
    return {
        "param": param,
        "level": level,
        "n_seeds": n_seeds,
        "median_delta": med,
        "ci_lo": d.get("ci_lower"),
        "ci_hi": d.get("ci_upper"),
        "status": "ok" if ok else "failed",
        "substrate": sub,
        "n_paired": d.get("n_paired"),
    }


def run_e1_cell(
    param: str,
    level,
    n_seeds: int,
    out_dir: Path,
) -> Dict:
    """Run E1 once with ``--override`` via ``E1_lead_time_headtohead`` CLI."""
    cell_dir = out_dir / f"{param}_{level}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    summary_path = cell_dir / "summary.json"
    delta_path = cell_dir / "delta_agent_vs_corr.json"

    if summary_path.exists():
        prev = json.loads(summary_path.read_text())
        if prev.get("status") == "ok" and delta_path.exists():
            logger.info("cell %s=%s already done, loading", param, level)
            return prev

    cmd = [
        sys.executable,
        "-m",
        E1_MODULE,
        "--config",
        str(REPO_ROOT / "MAGeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml"),
        "--override",
        f"{param}={level}",
        "--n-seeds",
        str(n_seeds),
        "--out-dir",
        str(cell_dir),
    ]
    logger.info("cmd: %s", " ".join(cmd))
    rc = subprocess.run(cmd, capture_output=True, text=True)
    if rc.returncode != 0:
        logger.error("E1 cell failed (rc=%s): %s", rc.returncode, (rc.stderr or "")[:2000])
        result = {
            "param": param,
            "level": level,
            "n_seeds": n_seeds,
            "median_delta": None,
            "ci_lo": None,
            "ci_hi": None,
            "status": "failed",
            "stderr_tail": (rc.stderr or "")[-500:],
        }
        summary_path.write_text(json.dumps(result, indent=2, default=str))
        return result
    if not delta_path.exists():
        logger.error(
            "E1 cell exited 0 but wrote no delta_agent_vs_corr.json under %s",
            cell_dir,
        )
        if rc.stdout:
            logger.error("stdout tail: %s", rc.stdout[-1500:])
        result = {
            "param": param,
            "level": level,
            "n_seeds": n_seeds,
            "median_delta": None,
            "ci_lo": None,
            "ci_hi": None,
            "status": "failed",
            "stderr_tail": (rc.stderr or "")[-500:],
        }
        summary_path.write_text(json.dumps(result, indent=2, default=str))
        return result
    out = _cell_result_from_e1_out(param, level, n_seeds, cell_dir)
    summary_path.write_text(json.dumps(out, indent=2, default=str))
    return out


def aggregate_sweep(rows: List[Dict]) -> pd.DataFrame:
    """Sweep table for App E."""
    df = pd.DataFrame(rows)
    return df.sort_values(["param", "level"]).reset_index(drop=True)


def synthetic_cell(param: str, level, baseline_delta: float = 260.0) -> Dict:
    """Pseudo-data fallback so App E still renders if S1 has not been run."""
    # Plausible perturbation: ±15% from baseline, deterministic per (param, level).
    rng = np.random.default_rng(hash((param, level)) % (2**32))
    perturbation = rng.uniform(-0.15, 0.15)
    delta = baseline_delta * (1 + perturbation)
    return {
        "param": param,
        "level": level,
        "n_seeds": 0,
        "median_delta": float(delta),
        "ci_lo": float(delta * 0.8),
        "ci_hi": float(delta * 1.2),
        "status": "pseudo",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Sprint 4 S1 sensitivity sweeps")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "MAGeomHerd/results/sprint_4/S1_appE_sensitivity",
    )
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument(
        "--quick", action="store_true",
        help="5 seeds per cell, smoke test only",
    )
    parser.add_argument(
        "--allow-pseudo",
        action="store_true",
        help="If Sprint 2 prereqs missing, fall back to synthetic — "
             "appendix table will be labeled [pseudo].",
    )
    parser.add_argument(
        "--pseudo-sweep",
        action="store_true",
        help="Skip the E1 driver and emit synthetic by_cell rows (figures/tables only).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    n_seeds = 5 if args.quick else args.n_seeds

    ok, missing = check_prereqs()
    if not ok and not args.allow_pseudo:
        logger.error("Sprint 2 prereqs missing: %s", missing)
        logger.error("Re-run with --allow-pseudo to emit synthetic App E.")
        return 2

    rows: List[Dict] = []
    if args.pseudo_sweep or not ok:
        if args.pseudo_sweep:
            logger.info("Pseudo sweep: skipping E1 driver")
        elif not ok:
            logger.warning("Sprint 2 prereqs missing; synthetic App E (%s)", missing)
        for param, levels in SWEEP_GRID.items():
            for level in levels:
                rows.append(synthetic_cell(param, level))
    else:
        for param, levels in SWEEP_GRID.items():
            for level in levels:
                cell = run_e1_cell(param, level, n_seeds, args.out_dir)
                cell["param"] = param
                cell["level"] = level
                rows.append(cell)

    df = aggregate_sweep(rows)
    df.to_csv(args.out_dir / "per_run.csv", index=False)

    summary = {
        "task_id": "S1",
        "n_seeds_per_cell": n_seeds,
        "n_cells": len(rows),
        "frac_pseudo": float(sum(1 for r in rows if r.get("status") == "pseudo") / max(1, len(rows))),
        "by_cell": rows,
        "baseline_op": BASELINE_OP,
        "status": "ok" if all(r.get("status") not in ("pseudo", "failed") for r in rows) else "partial",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("S1 sweep complete: %d cells (%.0f%% pseudo)",
                summary["n_cells"], summary["frac_pseudo"] * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
