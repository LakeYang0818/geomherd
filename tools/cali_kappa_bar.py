from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# Pin BLAS in the parent shell BEFORE numpy import in any child.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")


REPO_ROOT = Path(__file__).resolve().parents[1]
TMP_YAML_DIR = Path("/tmp/kbar_calib")
DEFAULT_OUT_BASE = REPO_ROOT / "MAGeomHerd" / "results" / "calib_kbar"
RUNNER_SCRIPT = REPO_ROOT / "MAGeomHerd" / "parallel_seed_runner.py"

K_SIGMAS_DEFAULT = (1.0, 1.5, 2.0, 2.5, 3.0)
DIRECTIONS_DEFAULT = ("up", "down", "abs")

GOAL_SUPER_FIRE = 0.60
GOAL_SUB_FIRE_MAX = 0.10


# =============================================================================
# Preflight
# =============================================================================

def _preflight(base_yaml: Path, runner: Path) -> None:
    """Verify everything we need to launch exists and is well-formed."""
    errs: List[str] = []
    if not base_yaml.exists():
        errs.append(f"base config not found: {base_yaml}")
    else:
        try:
            cfg = yaml.safe_load(base_yaml.read_text())
            if "diagnostics" not in cfg:
                errs.append(f"base config missing `diagnostics:` block")
            if "sweep" not in cfg or "values" not in cfg.get("sweep", {}):
                errs.append(f"base config missing `sweep.values`")
        except yaml.YAMLError as e:
            errs.append(f"base config YAML parse error: {e}")
    if not runner.exists():
        errs.append(
            f"parallel_seed_runner.py not found at: {runner}\n"
            f"  Expected location: <repo>/MAGeomHerd/parallel_seed_runner.py"
        )
    if errs:
        print("PREFLIGHT FAILED:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(2)


# =============================================================================
# YAML mutation
# =============================================================================

def _make_calib_yaml(
    base_yaml_path: Path,
    k_sigma: float,
    direction: str,
    n_seeds: int,
    out_base: Path,
) -> Tuple[Path, Path]:
    """Read base YAML, override κ̄_OR knobs and n_seeds, write to /tmp."""
    cfg = yaml.safe_load(base_yaml_path.read_text())

    diag = cfg.setdefault("diagnostics", {}).setdefault("geomherd_kappa_bar", {})
    diag["enabled"] = True
    diag["k_sigma"] = float(k_sigma)
    diag["direction"] = str(direction)

    # Disable τ_sing for speed (not on the κ̄_OR critical path).
    cfg["diagnostics"].setdefault("geomherd_tau_sing", {})["enabled"] = False

    # Reduce seed count for fast turnaround.
    cfg["sweep"]["n_seeds_per_value"] = int(n_seeds)
    if "quick" in cfg:
        cfg["quick"]["n_seeds_per_value"] = int(n_seeds)

    # Per-config output dir, so configs never overwrite each other.
    suffix = f"k{k_sigma:.1f}_{direction}"
    out_dir = out_base / suffix
    cfg["output_dir"] = str(out_dir)
    cfg["experiment_id"] = f"calib_{suffix}"

    # If parallel.n_workers is a string token like "auto", clear it so the
    # CLI --workers flag controls (older parallel_seed_runner versions don't
    # know about "auto").
    par = cfg.setdefault("parallel", {})
    if isinstance(par.get("n_workers"), str):
        par["n_workers"] = None
    per_sub = par.setdefault("per_substrate", {})
    if isinstance(per_sub.get("cws"), str):
        per_sub["cws"] = None

    TMP_YAML_DIR.mkdir(parents=True, exist_ok=True)
    yaml_path = TMP_YAML_DIR / f"calib_{suffix}.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return yaml_path, out_dir


# =============================================================================
# Run one config — invoke runner as a SCRIPT PATH (the v2 fix)
# =============================================================================

def _run_one(yaml_path: Path, workers: int, runner: Path, serial: bool) -> int:
    cmd = [
        sys.executable,
        str(runner),
        "--config", str(yaml_path),
        "--workers", str(workers),
        "--substrates", "cws",
    ]
    if serial:
        cmd.append("--serial")
    print(f"[run] {' '.join(cmd)}", flush=True)

    # Pass PYTHONPATH defensively even though parallel_seed_runner.py
    # self-mounts the repo on sys.path. Belt and suspenders.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)
    return rc


# =============================================================================
# Summarization
# =============================================================================

def _safe_load(path: Path) -> Optional[dict]:
    """Load JSON tolerating literal `NaN` (numpy json output convention)."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, ValueError):
        try:
            txt = path.read_text().replace("NaN", "null")
            return json.loads(txt)
        except (json.JSONDecodeError, ValueError):
            return None


def _summarize_one(out_dir: Path, k_sigma: float, direction: str) -> Dict[str, Any]:
    h = _safe_load(out_dir / "diagnostics_health.json") or {}
    p = _safe_load(out_dir / "paired_bootstrap.json") or {}
    l = _safe_load(out_dir / "lead_times_summary.json") or {}
    d = _safe_load(out_dir / "delta_agent_vs_corr.json") or {}

    cws_h = h.get("cws", {}).get("geomherd_kappa_bar", {}) or {}
    cws_p = p.get("cws", {}).get("srinivasan2026", {}) or {}
    cws_l = l.get("cws", {}).get("geomherd_kappa_bar", {}) or {}
    cws_d = d.get("cws", {}) or {}

    out_dir_str = str(out_dir)
    try:
        out_dir_str = str(out_dir.relative_to(REPO_ROOT))
    except ValueError:
        pass

    return {
        "k_sigma": k_sigma,
        "direction": direction,
        "out_dir": out_dir_str,
        "fire_super": cws_h.get("fire_rate_supercritical"),
        "fire_sub": cws_h.get("fire_rate_subcritical"),
        "fire_overall": cws_h.get("fire_rate"),
        "n_fired": cws_h.get("n_fired"),
        "n_total": cws_h.get("n_total"),
        "med_lead": cws_l.get("median_lead"),
        "lead_ci_lo": cws_l.get("ci_lower"),
        "lead_ci_hi": cws_l.get("ci_upper"),
        "det_rate": cws_l.get("detection_rate"),
        "n_paired_srin": cws_p.get("n_pairs"),
        "diff_vs_srin": cws_p.get("diff"),
        "p_vs_srin": cws_p.get("p_value"),
        "delta_med": cws_d.get("median_delta"),
        "delta_ci_excl_zero": cws_d.get("ci_excludes_zero"),
    }


def _fmt(x: Any, w: int = 6, prec: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "·".rjust(w)
    if isinstance(x, bool):
        return ("Y" if x else "N").rjust(w)
    if isinstance(x, float):
        return f"{x:.{prec}f}".rjust(w)
    return str(x).rjust(w)


def _print_table(rows: List[Dict[str, Any]]) -> None:
    header = (
        f"{'k_σ':>5}  {'dir':>4}  "
        f"{'fire_S':>7} {'fire_s':>7}  "
        f"{'med_Δ_lead':>11} {'CI_lo':>7} {'CI_hi':>7}  "
        f"{'n_paired':>8} {'diff_v_Sr':>10} {'p':>6}  "
        f"{'PASS?':>5}"
    )
    print()
    print(header)
    print("-" * len(header))
    n_pass = 0
    n_with_data = 0
    for r in sorted(rows, key=lambda x: (-(x.get("fire_super") or -1),
                                          x.get("k_sigma", 0))):
        passes = (
            (r.get("fire_super") or 0) >= GOAL_SUPER_FIRE
            and (r.get("fire_sub") or 1) <= GOAL_SUB_FIRE_MAX
            and (r.get("diff_vs_srin") or 0) > 0
            and (r.get("p_vs_srin") or 1) < 0.05
        )
        if passes:
            n_pass += 1
        if r.get("fire_overall") is not None:
            n_with_data += 1
        line = (
            f"{r['k_sigma']:>5.1f}  {r['direction']:>4}  "
            f"{_fmt(r.get('fire_super'), 7, 3)} {_fmt(r.get('fire_sub'), 7, 3)}  "
            f"{_fmt(r.get('med_lead'), 11, 1)} "
            f"{_fmt(r.get('lead_ci_lo'), 7, 1)} {_fmt(r.get('lead_ci_hi'), 7, 1)}  "
            f"{_fmt(r.get('n_paired_srin'), 8, 0)} "
            f"{_fmt(r.get('diff_vs_srin'), 10, 1)} "
            f"{_fmt(r.get('p_vs_srin'), 6, 3)}  "
            f"{'  ✓' if passes else '   ':>5}"
        )
        print(line)
    print()
    print(
        f"PASS criterion: fire_super >= {GOAL_SUPER_FIRE:.2f} "
        f"AND fire_sub <= {GOAL_SUB_FIRE_MAX:.2f} "
        f"AND diff_vs_Srinivasan > 0 AND p < 0.05"
    )
    if n_with_data == 0:
        print("\n*** NONE of the configs produced output JSON. ***")
        print("    The runs probably never started. Check the launch logs above.")
        return
    print(f"=> {n_pass} operating point(s) pass ({n_with_data}/{len(rows)} configs returned data).")
    if n_pass == 0 and n_with_data > 0:
        print(
            "\nNo operating point recovers the abstract claim shape. "
            "Path B (reframe as high-precision detector) or path C (delay) "
            "is the next move.\nSanity diagnostic: also inspect `med_Δ_lead` "
            "and `n_paired` — if lead is large but n_paired is small, "
            "you have the conditional high-precision result that path B is built on."
        )


def _write_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", default=str(
        REPO_ROOT / "MAGeomHerd" / "configs" / "E1_headtohead_v34c_cws_scale2.yaml"))
    ap.add_argument("--out-base", default=str(DEFAULT_OUT_BASE))
    ap.add_argument("--runner", default=str(RUNNER_SCRIPT),
                    help="Path to parallel_seed_runner.py")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k-sigmas", type=float, nargs="+", default=list(K_SIGMAS_DEFAULT))
    ap.add_argument("--directions", nargs="+", default=list(DIRECTIONS_DEFAULT),
                    choices=("up", "down", "abs"))
    ap.add_argument("--mode", choices=("run", "summarize", "both"), default="both")
    ap.add_argument("--clean", action="store_true",
                    help="rm -rf --out-base before running")
    ap.add_argument("--no-abort-on-fail", action="store_true",
                    help="continue even if a config fails (default: abort on first fail)")
    ap.add_argument("--dry-run", action="store_true",
                    help="generate YAMLs and print resolved cmds; don't actually launch")
    ap.add_argument("--serial", action="store_true",
                    help="pass --serial to parallel_seed_runner (in-process jobs)")
    ap.add_argument("--no-serial", action="store_true",
                    help="never pass --serial (use ProcessPool; may abort on macOS+conda)")
    args = ap.parse_args()

    if args.no_serial:
        use_serial = False
    elif args.serial:
        use_serial = True
    else:
        use_serial = platform.system() == "Darwin"

    base_yaml = Path(args.base_config)
    runner = Path(args.runner)
    _preflight(base_yaml, runner)

    out_base = Path(args.out_base)

    if args.clean and args.mode in ("run", "both") and out_base.exists():
        print(f"--clean: removing {out_base}")
        shutil.rmtree(out_base)

    configs: List[Tuple[float, str, Path, Path]] = []
    for k in args.k_sigmas:
        for d in args.directions:
            yaml_path, out_dir = _make_calib_yaml(
                base_yaml, k, d, args.n_seeds, out_base
            )
            configs.append((k, d, yaml_path, out_dir))

    base_cfg = yaml.safe_load(base_yaml.read_text())
    n_sweep_values = len(base_cfg.get("sweep", {}).get("values", []))
    n_total_jobs = len(configs) * n_sweep_values * args.n_seeds
    est_min = n_total_jobs * 28 / max(args.workers, 1) / 60

    print(f"Calibration sweep: {len(configs)} configs "
          f"(k_σ × direction = {len(args.k_sigmas)} × {len(args.directions)})")
    print(f"Base config: {base_yaml}")
    print(f"Runner:      {runner}")
    print(f"Out base:    {out_base}")
    print(f"Per-config jobs: {n_sweep_values} sweep values × {args.n_seeds} seeds = {n_sweep_values * args.n_seeds}")
    print(f"Total jobs: {n_total_jobs}, est wall-clock: ~{est_min:.0f} min on {args.workers} workers (28s/job).")
    print(f"parallel_seed_runner: {'--serial (in-process)' if use_serial else 'ProcessPool'}")
    print()

    if args.dry_run:
        for k, d, yaml_path, out_dir in configs:
            cmd = [sys.executable, str(runner), "--config", str(yaml_path),
                   "--workers", str(args.workers), "--substrates", "cws"]
            if use_serial:
                cmd.append("--serial")
            print("[dry-run]", " ".join(cmd))
        print(f"\n--dry-run set; YAMLs written to {TMP_YAML_DIR}, no launches.")
        return 0

    abort_on_fail = not args.no_abort_on_fail
    if args.mode in ("run", "both"):
        t0 = time.time()
        for i, (k, d, yaml_path, out_dir) in enumerate(configs, 1):
            print(f"\n=== [{i}/{len(configs)}] k_σ={k}, direction={d} ===")
            rc = _run_one(yaml_path, args.workers, runner, use_serial)
            if rc != 0:
                msg = f"parallel_seed_runner exited rc={rc} for k_σ={k}, dir={d}"
                if abort_on_fail:
                    print(f"\n*** ABORTING SWEEP: {msg}", file=sys.stderr)
                    print(f"*** Fix the launch error above, then re-run.", file=sys.stderr)
                    print(f"*** (Use --no-abort-on-fail to continue past failures.)",
                          file=sys.stderr)
                    return 1
                print(f"  *** WARNING: {msg}; continuing ***", file=sys.stderr)
        print(f"\nRun phase done in {(time.time() - t0) / 60:.1f} min.")

    if args.mode in ("summarize", "both"):
        rows = [_summarize_one(out_dir, k, d) for (k, d, _, out_dir) in configs]
        _print_table(rows)
        csv_path = out_base / "calibration_summary.csv"
        _write_csv(rows, csv_path)
        print(f"\nFull table written to: {csv_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())