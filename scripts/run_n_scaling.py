#!/usr/bin/env python3
"""
run_n_scaling.py — defang the "N=66 is small" reviewer attack.

Sweeps the agent population $N$ at fixed $\\kappa/\\kappa_c = 1.8$ on the
CWS substrate and reports lead time $\\Delta$, AUROC, recall, and FAR
per $N$. We use 20 seeds per $N$ (rather than the full 80) to keep
total compute within an overnight EC2 budget; on a 64-core box the full
sweep runs in roughly 2--3 hours.

Pipeline
--------
  On a laptop after EC2 runs, **sync S3 results before aggregating** so
  ``per_trajectory.csv`` matches cloud outputs::

      bash cloud/laptop/5_pull_results.sh
      # or only E2 bundles + aggregate in one shot:
      bash scripts/sync_then_aggregate_n_scaling.sh

  1. Generate per-N configs by deep-copying the v34d-binary headline
     YAML, overriding ``substrates.cws.params.N_noise`` (and ``N_fund`` to
     preserve the 10:1 noise:fund ratio), pinning the sweep to a single
     supercritical value, capping ``n_seeds_per_value``, and rerouting
     ``output_dir``.
  2. Invoke ``python -m MAGeomHerd.parallel_seed_runner --config …``
     once per generated config (``driver.py`` is a library facade only).
  3. Aggregate ``per_trajectory.csv`` from each per-N output directory
     into a single summary JSON + a LaTeX macro file.

The runs themselves are launched by a shell wrapper (run_n_scaling.sh) so
that long jobs stay under nohup; this script does the *config generation*
and *aggregation* phases idempotently.

Usage
-----
    # Phase 1 — binary (headline threshold) per-N configs
    python scripts/run_n_scaling.py generate \\
        --N-values 66 200 500 \\
        --kappa 1.8 \\
        --n-seeds 20

    # Phase 2 — run + aggregate (binary)
    bash scripts/run_n_scaling.sh

    # kNN diagnostic (runs in parallel as a second job — distinct output dirs)
    python scripts/run_n_scaling.py generate --variant knn \\
        --N-values 66 200 500 --kappa 1.8 --n-seeds 20
    python scripts/run_n_scaling.py emit-runner --variant knn \\
        --N-values 66 200 500 --kappa 1.8
    bash scripts/run_n_scaling_knn.sh

Notes
-----
* $\\kappa_c = n_{\\rm assets}$ on the CWS substrate (see
  ``build_abm_for_seed`` in E1_lead_time_headtohead.py); $\\kappa_c$ is
  *not* a function of $N$, so a fixed $\\kappa/\\kappa_c = 1.8$ keeps
  every run at the same supercriticality regardless of $N$.
* The runtime cost scales as $O(N^2)$ per snapshot (the agent graph
  is dense $N \\times N$ before sparsification). At $N = 500$, with
  the same $T = 1200$ and ``snap_every = 10``, a single seed takes
  $\\approx$30--60 s on EC2, vs $\\approx$2 s at $N = 66$.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_base_config(variant: str) -> Path:
    """Headline binary-threshold (default) vs kNN diagnostic for κ̄_OR only."""
    root = REPO_ROOT / "MAGeomHerd" / "configs"
    if variant == "knn":
        return root / "E1_headtohead_v34d_cws_nscaling_knn.yaml"
    return root / "E1_headtohead_v34d_cws_binary.yaml"


# ---------------------------------------------------------------------------
# Phase 1 — config generation
# ---------------------------------------------------------------------------

def _per_n_config_path(N: int, variant: str = "binary") -> Path:
    if variant == "knn":
        return REPO_ROOT / "MAGeomHerd" / "configs" / f"E2_n_scaling_knn_N{int(N)}.yaml"
    return REPO_ROOT / "MAGeomHerd" / "configs" / f"E2_n_scaling_N{int(N)}.yaml"


def _per_n_output_dir(N: int, variant: str = "binary") -> Path:
    if variant == "knn":
        return REPO_ROOT / "MAGeomHerd" / "results" / f"E2_n_scaling_knn_N{int(N)}"
    return REPO_ROOT / "MAGeomHerd" / "results" / f"E2_n_scaling_N{int(N)}"


def _split_n_into_noise_and_fund(N: int, base_n_fund: int = 6,
                                 base_n_noise: int = 60) -> Dict[str, int]:
    """Split a target N into (N_noise, N_fund) preserving the headline ratio.

    Headline: N_noise=60, N_fund=6 → 10:1. We hold this ratio fixed so
    the system's character (noise-to-fundamental balance) doesn't drift
    while we vary scale.
    """
    ratio = base_n_noise / max(1, base_n_fund)   # 10.0 for the headline
    n_fund = max(1, int(round(N / (ratio + 1.0))))
    n_noise = int(N - n_fund)
    return {"N_noise": int(n_noise), "N_fund": int(n_fund)}


def _generate_one_config(base_cfg: Dict[str, Any], N: int, kappa: float,
                         n_seeds: int, out_path: Path, variant: str = "binary") -> None:
    cfg = copy.deepcopy(base_cfg)

    # Identity
    if variant == "knn":
        cfg["experiment_id"] = f"E2_n_scaling_knn_N{int(N)}"
    else:
        cfg["experiment_id"] = f"E2_n_scaling_N{int(N)}"
    cfg["output_dir"] = str(_per_n_output_dir(N, variant).relative_to(REPO_ROOT))

    # Substrate params: only N varies
    cws = cfg["substrates"]["cws"]
    base_noise = int(cws["params"].get("N_noise", 60))
    base_fund = int(cws["params"].get("N_fund", 6))
    split = _split_n_into_noise_and_fund(N, base_n_fund=base_fund,
                                         base_n_noise=base_noise)
    cws["params"]["N_noise"] = split["N_noise"]
    cws["params"]["N_fund"] = split["N_fund"]

    # Single supercritical sweep value, capped seed count
    cfg["sweep"]["values"] = [float(kappa)]
    cfg["sweep"]["n_seeds_per_value"] = int(n_seeds)
    if "quick" in cfg:
        cfg["quick"]["n_seeds_per_value"] = int(n_seeds)

    # Disable LLM substrate just in case it's enabled in the base
    if "llm_agent" in cfg.get("substrates", {}):
        cfg["substrates"]["llm_agent"]["enabled"] = False

    # Gating: don't fail the whole run on individual N's gate
    if "gate" in cfg:
        cfg["gate"]["on_fail"] = "log_only"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def cmd_generate(args: argparse.Namespace) -> int:
    base_path = args.base_config or _default_base_config(args.variant)
    base_cfg = yaml.safe_load(base_path.read_text())
    print(f"  variant    : {args.variant}")
    print(f"  base config: {base_path}")
    print(f"  N values   : {args.N_values}")
    print(f"  kappa      : {args.kappa}")
    print(f"  seeds / N  : {args.n_seeds}")
    print()
    for N in args.N_values:
        out = _per_n_config_path(int(N), args.variant)
        _generate_one_config(base_cfg, int(N), float(args.kappa),
                             int(args.n_seeds), out, variant=args.variant)
        split = _split_n_into_noise_and_fund(int(N))
        print(f"  N={int(N):>4}  →  N_noise={split['N_noise']:>4}, "
              f"N_fund={split['N_fund']:>4}  ({out.relative_to(REPO_ROOT)})")
    print()
    if args.variant == "knn":
        print("  next: bash scripts/run_n_scaling_knn.sh")
    else:
        print("  next: bash scripts/run_n_scaling.sh")
    return 0


# ---------------------------------------------------------------------------
# Phase 2 — generate the shell wrapper
# ---------------------------------------------------------------------------

def cmd_emit_runner(args: argparse.Namespace) -> int:
    """Emit a shell script that runs parallel_seed_runner once per config.

    Note: ``python -m MAGeomHerd.driver`` has no CLI entrypoint in this
    repo; experiment batches are executed via ``parallel_seed_runner``.
    """
    cfg_paths = [_per_n_config_path(N, args.variant) for N in args.N_values]
    name = "run_n_scaling_knn.sh" if args.variant == "knn" else "run_n_scaling.sh"
    runner = REPO_ROOT / "scripts" / name
    tag = "knn diagnostic (κ̄_OR knn sparsification)" if args.variant == "knn" else "binary threshold headline"
    lines = [
        "#!/bin/bash",
        f"# AUTOGEN by scripts/run_n_scaling.py emit-runner — N-scaling sweep ({tag}).",
        "# Run from the repo root.",
        "set -euo pipefail",
        "cd \"$(dirname \"$0\")/..\"",
        "",
        "# EC2 Amazon Linux often provides only python3.",
        "PYTHON=\"${PYTHON:-python3}\"",
        "",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "",
        "TS=$(date +%Y%m%d_%H%M%S)",
        "LOG_DIR=MAGeomHerd/results/_n_scaling_logs_${TS}",
        "mkdir -p \"$LOG_DIR\"",
        "",
    ]
    for cfg in cfg_paths:
        rel = cfg.relative_to(REPO_ROOT)
        m = re.search(r"_N(\d+)\.yaml$", cfg.name)
        N = int(m.group(1)) if m else int(re.search(r"N(\d+)", cfg.name).group(1))
        lines += [
            f"echo \"[N={N}] starting...\"",
            # macOS: add --serial if ProcessPool workers hang on spawn.
            f"\"$PYTHON\" -m MAGeomHerd.parallel_seed_runner --config {rel} 2>&1 "
            f"| tee \"$LOG_DIR/N{N}.log\"",
            f"echo \"[N={N}] done\"",
            "",
        ]
    agg_variant = f"--variant {args.variant} " if args.variant != "binary" else ""
    lines += [
        "echo \"all N done; aggregating...\"",
        f"\"$PYTHON\" scripts/run_n_scaling.py aggregate "
        f"{agg_variant}"
        f"--N-values {' '.join(str(N) for N in args.N_values)} "
        f"--kappa {args.kappa}",
        "",
    ]
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("\n".join(lines))
    runner.chmod(0o755)
    print(f"  wrote {runner}")
    return 0


# ---------------------------------------------------------------------------
# Phase 3 — aggregation
# ---------------------------------------------------------------------------

def _read_per_traj(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def _try_float(s: Any) -> Optional[float]:
    if s is None or s == "" or s == "nan" or s == "NaN":
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _stats(arr: List[float]) -> Dict[str, Any]:
    import statistics as st
    if not arr:
        return {"n": 0, "median": None, "mean": None, "std": None,
                "ci95_lo": None, "ci95_hi": None}
    try:
        import numpy as np
        v = np.asarray(arr, dtype=float)
        rng = np.random.default_rng(20260505)
        idx = rng.integers(0, v.size, size=(2000, v.size))
        boots = np.median(v[idx], axis=1)
        return {"n": int(v.size), "median": float(np.median(v)),
                "mean": float(np.mean(v)), "std": float(np.std(v)),
                "ci95_lo": float(np.quantile(boots, 0.025)),
                "ci95_hi": float(np.quantile(boots, 0.975))}
    except ImportError:
        return {"n": len(arr), "median": st.median(arr),
                "mean": st.mean(arr), "std": st.pstdev(arr),
                "ci95_lo": None, "ci95_hi": None}


def _geomherd_auroc_from_panel(out_dir: Path) -> Dict[str, Any]:
    """Pool AUROC for ``geomherd_kappa_bar`` from extended_metrics_panel.json."""
    path = out_dir / "extended_metrics_panel.json"
    if not path.exists():
        return {"n": 0, "median": None, "mean": None, "std": None,
                "ci95_lo": None, "ci95_hi": None}
    try:
        blob = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"n": 0, "median": None, "mean": None, "std": None,
                "ci95_lo": None, "ci95_hi": None}
    block = blob.get("geomherd_kappa_bar") or {}
    au = block.get("auroc")
    ci = block.get("auroc_ci") or [None, None]
    lo = ci[0] if isinstance(ci, list) and len(ci) > 0 else None
    hi = ci[1] if isinstance(ci, list) and len(ci) > 1 else None
    if au is None or not isinstance(au, (int, float)) or not math.isfinite(float(au)):
        return {"n": 0, "median": None, "mean": None, "std": None,
                "ci95_lo": None, "ci95_hi": None}
    au_f = float(au)
    return {
        "n": int(block.get("n_super", 0) or 0),
        "median": au_f,
        "mean": au_f,
        "std": None,
        "ci95_lo": float(lo) if lo is not None and math.isfinite(float(lo)) else None,
        "ci95_hi": float(hi) if hi is not None and math.isfinite(float(hi)) else None,
    }


def _pivot_long_per_trajectory(rows: List[Dict[str, str]], kappa: float):
    """Build one record per (substrate, sweep, seed) from long CSV rows."""
    from collections import defaultdict

    groups: Dict[tuple, Dict[str, Any]] = {}
    for r in rows:
        sv = _try_float(r.get("sweep_value"))
        if sv is None or abs(sv - kappa) > 1e-6:
            continue
        sub = r.get("substrate", "")
        seed = int(float(r.get("seed", -1)))
        key = (sub, float(sv), seed)
        if key not in groups:
            et = _try_float(r.get("event_t"))
            ei = int(et) if et is not None and math.isfinite(et) else -1
            groups[key] = {"event_t": ei, "by_diag": {}}
        diag = r.get("diag") or ""
        groups[key]["by_diag"][diag] = {
            "alarm_t": _try_float(r.get("alarm_t")),
            "lead_t": _try_float(r.get("lead_t")),
        }
    return groups


def _aggregate_per_traj(rows: List[Dict[str, str]], kappa: float,
                        out_dir: Path) -> Dict[str, Any]:
    """Support (A) long ``parallel_seed_runner`` CSV and (B) legacy wide rows."""
    LEAD_COL_PRECEDENCE = (
        "lead_kappa_pos_loose",
        "lead_kappa_pos_mean_loose",
        "lead_kbar_pos_loose",
        "kappa_bar_loose_lead",
        "lead_kappa_bar_loose",
        "lead_geomherd_kappa_bar",
    )
    ALARM_COL_PRECEDENCE = (
        "alarm_t_kappa_pos_loose",
        "alarm_t_kappa_pos_mean_loose",
        "alarm_t_geomherd_kappa_bar",
        "alarm_t",
    )
    LEAD_DIAG = "geomherd_kappa_bar"

    if rows and "diag" in rows[0]:
        pivot = _pivot_long_per_trajectory(rows, kappa)
        delta: List[float] = []
        fired_event: List[int] = []
        fired_alarm: List[int] = []
        for pack in pivot.values():
            et = pack["event_t"]
            event_fired = et >= 0
            fired_event.append(1 if event_fired else 0)
            dg = pack["by_diag"].get(LEAD_DIAG, {})
            at = dg.get("alarm_t")
            alarm_fired = at is not None and at >= 0
            fired_alarm.append(1 if alarm_fired else 0)
            if event_fired and alarm_fired:
                lt = dg.get("lead_t")
                if lt is not None and -2000 < lt < 5000:
                    delta.append(float(lt))
        auroc_block = _geomherd_auroc_from_panel(out_dir)
        n_traj = len(pivot)
        return {
            "n_seeds": n_traj,
            "n_super": n_traj,
            "delta": _stats(delta),
            "auroc": auroc_block,
            "frac_event_fired": (sum(fired_event) / len(fired_event)
                                 if fired_event else None),
            "frac_alarm_fired": (sum(fired_alarm) / len(fired_alarm)
                                 if fired_alarm else None),
        }

    # ----- legacy wide-format rows (one row per trajectory) -----
    delta_w: List[float] = []
    auroc_w: List[float] = []
    fired_event_w: List[int] = []
    fired_alarm_w: List[int] = []
    for r in rows:
        sv = _try_float(r.get("sweep_value"))
        if sv is None or abs(sv - kappa) > 1e-6:
            continue
        et = _try_float(r.get("event_t"))
        event_fired = et is not None and et >= 0
        fired_event_w.append(1 if event_fired else 0)

        at = None
        for col in ALARM_COL_PRECEDENCE:
            v = _try_float(r.get(col))
            if v is not None:
                at = v
                break
        alarm_fired = at is not None and at >= 0
        fired_alarm_w.append(1 if alarm_fired else 0)

        if event_fired and alarm_fired:
            for col in LEAD_COL_PRECEDENCE:
                v = _try_float(r.get(col))
                if v is not None and -2000 < v < 5000:
                    delta_w.append(v)
                    break
        v_auroc = _try_float(r.get("auroc_geomherd_kappa_bar"))
        if v_auroc is None:
            v_auroc = _try_float(r.get("auroc"))
        if v_auroc is not None and 0.0 <= v_auroc <= 1.0:
            auroc_w.append(v_auroc)

    return {
        "n_seeds": len(rows),
        "n_super": sum(1 for r in rows
                       if (_try_float(r.get("sweep_value")) is not None
                           and abs(_try_float(r.get("sweep_value")) - kappa) < 1e-6)),
        "delta": _stats(delta_w),
        "auroc": _stats(auroc_w),
        "frac_event_fired": (sum(fired_event_w) / len(fired_event_w)
                             if fired_event_w else None),
        "frac_alarm_fired": (sum(fired_alarm_w) / len(fired_alarm_w)
                             if fired_alarm_w else None),
    }


def cmd_aggregate(args: argparse.Namespace) -> int:
    print(
        "[aggregate] Using local MAGeomHerd/results/E2_* only — "
        "pull from S3 first if EC2 is source of truth "
        "(bash cloud/laptop/sync_e2_n_scaling_results.sh).",
        file=sys.stderr,
    )
    summary: Dict[str, Any] = {
        "kappa": float(args.kappa),
        "variant": args.variant,
        "by_N": {},
    }
    for N in args.N_values:
        out_dir = _per_n_output_dir(int(N), args.variant)
        csv_path = out_dir / "per_trajectory.csv"
        if not csv_path.exists():
            print(f"  [N={N}] missing {csv_path}; skipping")
            summary["by_N"][int(N)] = {"missing": True}
            continue
        rows = _read_per_traj(csv_path)
        agg = _aggregate_per_traj(rows, float(args.kappa), out_dir)
        summary["by_N"][int(N)] = agg
        d = agg["delta"]
        a = agg["auroc"]
        print(f"  N={int(N):>4}  Δ_med = {d.get('median')}  "
              f"AUROC = {a.get('median')}  "
              f"frac_event = {agg.get('frac_event_fired')}")

    if args.variant == "knn":
        out = REPO_ROOT / "MAGeomHerd" / "paper_assets" / "data" / "n_scaling_knn_summary.json"
        macros = REPO_ROOT / "paper" / "auto" / "n_scaling_knn_macros.tex"
    else:
        out = REPO_ROOT / "MAGeomHerd" / "paper_assets" / "data" / "n_scaling_summary.json"
        macros = REPO_ROOT / "paper" / "auto" / "n_scaling_macros.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {out}")

    # Macros
    macros.parent.mkdir(parents=True, exist_ok=True)

    def _f(x, fmt="{:.0f}"):
        return "n/a" if x is None else fmt.format(x)

    lines: list[str] = []
    for N in args.N_values:
        d = summary["by_N"].get(int(N), {}).get("delta", {})
        a = summary["by_N"].get(int(N), {}).get("auroc", {})
        # Names contain digits; define via \csname...\endcsname (see paper/main.tex wrappers).
        ns = str(int(N))
        lines += [
            r"\expandafter\providecommand\csname scaleDeltaN" + ns + r"\endcsname{"
            + _f(d.get("median")) + "}",
            r"\expandafter\providecommand\csname scaleDeltaCIN" + ns + r"\endcsname{"
            + (
                "n/a" if (d.get("ci95_lo") is None or d.get("ci95_hi") is None)
                else f"[{d['ci95_lo']:.0f},\\,{d['ci95_hi']:.0f}]"
            ) + "}",
            r"\expandafter\providecommand\csname scaleAurocN" + ns + r"\endcsname{"
            + _f(a.get("median"), "{:.2f}") + "}",
            r"\expandafter\providecommand\csname scaleNseedsN" + ns + r"\endcsname{"
            + str(summary["by_N"].get(int(N), {}).get("n_super", 0)) + "}",
        ]
    macros.write_text("\n".join(lines) + "\n")
    print(f"  wrote {macros}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate per-N configs.")
    g.add_argument(
        "--variant",
        choices=("binary", "knn"),
        default="binary",
        help="binary=headline threshold κ̄_OR; knn=diagnostic kNN sparsification for κ̄_OR only.",
    )
    g.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help="Optional YAML; defaults from --variant if omitted.",
    )
    g.add_argument("--N-values", nargs="+", type=int, required=True,
                   metavar="N", help="e.g. --N-values 66 200 500")
    g.add_argument("--kappa", type=float, default=1.8,
                   help="Fixed sweep value (κ/κ_c).")
    g.add_argument("--n-seeds", type=int, default=20)
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("emit-runner", help="Emit run_n_scaling.sh or run_n_scaling_knn.sh.")
    e.add_argument("--N-values", nargs="+", type=int, required=True)
    e.add_argument("--kappa", type=float, default=1.8)
    e.add_argument("--variant", choices=("binary", "knn"), default="binary")
    e.set_defaults(func=cmd_emit_runner)

    a = sub.add_parser("aggregate", help="Aggregate per-N results.")
    a.add_argument("--N-values", nargs="+", type=int, required=True)
    a.add_argument("--kappa", type=float, default=1.8)
    a.add_argument("--variant", choices=("binary", "knn"), default="binary")
    a.set_defaults(func=cmd_aggregate)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
