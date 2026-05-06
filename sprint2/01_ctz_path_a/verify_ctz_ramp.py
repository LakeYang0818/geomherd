#!/usr/bin/env python3
"""
verify_ctz_ramp.py — single-seed pre-flight check for the CTZ ramp fix.

Run AFTER applying the patch but BEFORE the full 400-trajectory rerun.
Builds a CTZ model with the new `cap_fn(t)` ramp on a single supercritical
seed (sweep=1.8, seed=0), runs the trajectory, and writes:

  /tmp/ctz_ramp_verification/
    cap_trace.png        max_group_size(t) — should jump at baseline_T
    abs_returns.png      |returns(t)| — should rise after baseline_T
    summary.txt          decision: PASS / FAIL with metrics

PASS criteria:
  1. cap_trace shows the expected step (30 → 90 at t=350)
  2. abs_returns post-baseline median > 1.5 × pre-baseline median
  3. Event detector fires at some t > baseline_T (i.e. event_t > 350)

Run from the repo root:
    python sprint2/01_ctz_path_a/verify_ctz_ramp.py --sweep 1.8 --seed 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except ImportError:
    _HAVE_MPL = False

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import yaml  # noqa: E402
from E1_path_a_runner import _build_ctz, _detect_event_t  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "sprint2/01_ctz_path_a/E1_headtohead_v35_ctz_path_a.yaml",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ctz_ramp_verification"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(args.config.read_text())
    ctz_params = cfg["substrates"]["ctz"]["params"]
    ramp_cfg = cfg["ramp"]
    baseline_T = int(ramp_cfg["baseline_T"])

    print(f"sweep={args.sweep}  seed={args.seed}  baseline_T={baseline_T}")

    model, info = _build_ctz(args.sweep, args.seed, ctz_params, ramp_cfg)
    T = info["T"]
    cap_fn = info["cap_fn"]
    print(f"baseline_cap={info['ctz_baseline_cap']}  target_cap={info['ctz_target_cap']}")

    cap_trace = np.empty(T, dtype=np.int64)
    for t in range(T):
        cap_trace[t] = int(cap_fn(t))
        if info.get("cap_fn") is not None:
            model.params.max_group_size = int(cap_fn(t))
        model._step_timestep(t)

    returns = np.asarray(model.return_history)[:T]
    rm = returns.mean(axis=1) if returns.ndim > 1 else returns
    abs_rm = np.abs(rm)
    pre_med = float(np.median(abs_rm[:baseline_T]))
    post_med = float(np.median(abs_rm[baseline_T:]))
    ratio = post_med / max(pre_med, 1e-12)

    event_t = _detect_event_t(
        returns,
        baseline_T,
        k_sigma=float(ramp_cfg["k_sigma_event"]),
        event_window=int(ramp_cfg.get("event_window", 10)),
    )

    cap_jump_pass = (
        cap_trace[baseline_T - 1] == info["ctz_baseline_cap"]
        and cap_trace[baseline_T + 5] == info["ctz_target_cap"]
    )
    rise_pass = ratio > 1.5
    event_pass = event_t > baseline_T
    overall_pass = cap_jump_pass and rise_pass and event_pass

    summary_lines = [
        f"sweep={args.sweep}  seed={args.seed}",
        f"baseline_T={baseline_T}  T={T}",
        f"baseline_cap={info['ctz_baseline_cap']}  target_cap={info['ctz_target_cap']}",
        "",
        f"cap_trace[baseline_T-1]={cap_trace[baseline_T - 1]}  expected={info['ctz_baseline_cap']}",
        f"cap_trace[baseline_T+5]={cap_trace[baseline_T + 5]}  expected={info['ctz_target_cap']}",
        f"cap_jump_pass: {cap_jump_pass}",
        "",
        f"|r_m| pre-baseline median:  {pre_med:.4e}",
        f"|r_m| post-baseline median: {post_med:.4e}",
        f"ratio (post/pre):           {ratio:.2f}",
        f"rise_pass (ratio > 1.5):    {rise_pass}",
        "",
        f"event_t = {event_t}  (expected > {baseline_T})",
        f"event_pass: {event_pass}",
        "",
        f"OVERALL: {'PASS' if overall_pass else 'FAIL'}",
    ]
    print("\n".join(summary_lines))
    (args.out_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n")

    if _HAVE_MPL:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(cap_trace)
        axes[0].axvline(baseline_T, color="red", linestyle="--", label="baseline_T")
        axes[0].set_ylabel("max_group_size(t)")
        axes[0].set_title("CTZ ramp verification")
        axes[0].legend()
        axes[1].plot(abs_rm)
        axes[1].axvline(baseline_T, color="red", linestyle="--")
        if event_t >= 0:
            axes[1].axvline(event_t, color="green", linestyle=":", label=f"event_t={event_t}")
            axes[1].legend()
        axes[1].set_ylabel("|r_m(t)|")
        axes[1].set_xlabel("t")
        fig.tight_layout()
        fig.savefig(args.out_dir / "cap_and_abs_returns.png", dpi=120)
        print(f"plots → {args.out_dir / 'cap_and_abs_returns.png'}")

    return 0 if overall_pass else 3


if __name__ == "__main__":
    sys.exit(main())
