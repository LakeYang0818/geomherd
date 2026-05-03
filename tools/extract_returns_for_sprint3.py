"""
extract_returns_for_sprint3.py — extract per-seed return series from
raw_results.json so Sprint 3 T2.4 can rerun on real CWS trajectories
instead of the SYNTHETIC_SURROGATE input.

The current Sprint 3 T2.4 augmented-CCK regression uses a synthetic
surrogate because the original code path that loaded real returns fell
through to a fallback when the per-seed returns.npz files were missing.
This tool produces those files from the raw trajectory dump.

Schema we read
---------------
`raw_results.json` is the full dump of the parallel-seed runner; we
expect one of these structures per trajectory:

    {
      "substrate": "cws",
      "sweep_value": 1.5,
      "seed": 7,
      "event_t": 480,
      "prices": [[...]],           # (T, n_a) array
       OR
      "returns": [[...]]           # (T, n_a) array of log-returns
       OR
      "trajectory_path": "MAGeomHerd/results/.../seed_7/trajectory.npz"
    }

Schema we write
----------------
For each (sweep_value, seed) supercritical trajectory:

    MAGeomHerd/results/<run>/seed_<seed>_kappa_<sweep_value>/returns.npz
        returns : (T, n_a) float64
        seed    : int
        kappa   : float
        substrate : str

These files are exactly the inputs that Sprint 3 T2.4 expects when
invoked with --no-synthetic-fallback.

Usage
-----

    python tools/extract_returns_for_sprint3.py \\
        --results-dir MAGeomHerd/results/E1_v34c_cws_scale2 \\
        --supercritical-only

After this, rerun Sprint 3:

    python -m MAGeomHerd.sprint_3.t2_4_cck_regression \\
        --returns-dir MAGeomHerd/results/E1_v34c_cws_scale2 \\
        --no-synthetic-fallback
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _normalize_raw_results_blob(raw: Any) -> Dict[str, Any]:
    """Dict substrate→traj list, or flat list with per-traj ``substrate``."""
    if isinstance(raw, list):
        grouped: Dict[str, list] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            sub = str(item.get("substrate", "unknown"))
            grouped.setdefault(sub, []).append(item)
        return grouped
    if isinstance(raw, dict):
        return raw
    return {}


def _safe_load_results(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"raw_results.json not found at: {path}")
    txt = path.read_text()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return json.loads(txt.replace("NaN", "null"))


def _trajectory_to_returns(traj: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    Best-effort extraction of (T, n_a) log-return matrix from a trajectory record.

    Resolution order:
      1. traj["returns"] — already log-returns
      2. traj["prices"] — convert via log-diff
      3. traj["trajectory_path"] — load .npz and recurse
    """
    if "returns" in traj and traj["returns"] is not None:
        arr = np.asarray(traj["returns"], dtype=np.float64)
        if arr.ndim == 2:
            return arr

    if "prices" in traj and traj["prices"] is not None:
        prices = np.asarray(traj["prices"], dtype=np.float64)
        if prices.ndim == 2 and prices.shape[0] > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                returns = np.diff(np.log(np.clip(prices, 1e-12, None)), axis=0)
            return returns

    traj_path = traj.get("trajectory_path")
    if traj_path:
        p = Path(traj_path)
        if p.exists():
            try:
                npz = np.load(p)
                if "returns" in npz.files:
                    return np.asarray(npz["returns"], dtype=np.float64)
                if "prices" in npz.files:
                    prices = np.asarray(npz["prices"], dtype=np.float64)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        return np.diff(
                            np.log(np.clip(prices, 1e-12, None)), axis=0
                        )
            except Exception:
                pass

    return None


def extract_one(
    traj: Dict[str, Any],
    out_dir: Path,
    substrate: str,
) -> Optional[Path]:
    seed = int(traj.get("seed", -1))
    sweep = float(traj.get("sweep_value", float("nan")))
    if seed < 0 or not np.isfinite(sweep):
        return None

    returns = _trajectory_to_returns(traj)
    if returns is None or returns.size == 0:
        return None

    # Use a directory name that's both human-readable and parseable
    sub_dir = out_dir / f"seed_{seed:03d}_kappa_{sweep:.2f}"
    sub_dir.mkdir(parents=True, exist_ok=True)

    out = sub_dir / "returns.npz"
    np.savez_compressed(
        out,
        returns=returns.astype(np.float64),
        seed=np.int64(seed),
        kappa=np.float64(sweep),
        substrate=str(substrate),
        event_t=np.int64(traj.get("event_t") or -1),
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True,
                    help="Directory containing raw_results.json")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory (default: same as --results-dir)")
    ap.add_argument("--substrate", default=None,
                    help="If set, only export trajectories from this substrate")
    ap.add_argument("--supercritical-only", action="store_true",
                    help="Only export sweep_value > supercritical_cutoff")
    ap.add_argument("--supercritical-cutoff", type=float, default=1.0,
                    help="κ-over-κ_c threshold for 'supercritical' (default 1.0)")
    args = ap.parse_args()

    raw_path = args.results_dir / "raw_results.json"
    raw = _normalize_raw_results_blob(_safe_load_results(raw_path))
    out_dir = args.out_dir or args.results_dir

    n_total = 0
    n_written = 0
    n_skipped_missing = 0
    n_skipped_subcritical = 0

    for substrate, traj_list in raw.items():
        if substrate.startswith("_"):
            continue
        if not isinstance(traj_list, list):
            continue
        if args.substrate is not None and substrate != args.substrate:
            continue

        for traj in traj_list:
            n_total += 1
            sweep = float(traj.get("sweep_value", 0.0))
            if args.supercritical_only and sweep <= args.supercritical_cutoff:
                n_skipped_subcritical += 1
                continue
            written = extract_one(traj, out_dir, substrate)
            if written is None:
                n_skipped_missing += 1
            else:
                n_written += 1

    print(f"trajectories scanned:        {n_total}")
    print(f"returns.npz written:         {n_written}")
    print(f"skipped (subcritical):       {n_skipped_subcritical}")
    print(f"skipped (no returns/prices): {n_skipped_missing}")
    print(f"output:                      {out_dir}/seed_*/returns.npz")

    if n_written == 0:
        print(
            "\nWARN: no files written. Confirm raw_results.json contains "
            "'prices' or 'returns' fields. If trajectories store paths to "
            "external .npz files, ensure those files exist on disk.",
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
