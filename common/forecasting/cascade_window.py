"""
common/forecasting/cascade_window.py — Cascade-window MAE evaluator.

Paper 1 §4.3 headline metric. The standard MAE on the full token sequence
is dominated by the calm pre-cascade regime (which is easy to predict —
returns ~ N(0, σ_baseline)). To measure whether the conditioning channel
provides predictive value *during* the cascade transition, we restrict
the MAE evaluation window to the quarter-window centered on τ*.

Definition
----------
Given a trajectory with cascade onset τ* and length T, the cascade
window W* := [τ* - L/2, τ* + L/2] where L = T/4 (quarter of the full
trajectory). Cascade-window MAE is the per-step MAE evaluated only in
that window.

Why a quarter rather than full
-------------------------------
A full-trajectory MAE has signal-to-noise issues: the baseline +
post-cascade calm regimes contribute lots of "easy" steps where every
conditioning channel performs identically. The cascade window is exactly
where the conditioning channels SHOULD differ — both sides of τ* show
non-stationary dynamics that the conditioning information might help
resolve.

This is also the natural diagnostic-paper match: if a channel is
informative about cascade onset, its forecasts should be most accurate
near and just-after τ*.

Reporting (with rliable for §4.3 Table 2)
------------------------------------------
For each conditioning channel, we report:
  • cascade-window MAE per trajectory
  • aggregated as IQM with stratified bootstrap 95% CI (rliable convention)
  • performance profile across trajectories
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# Window construction
# =============================================================================


@dataclass
class CascadeWindowConfig:
    """How to define the cascade-window for evaluation.

    Attributes
    ----------
    window_fraction : float
        Fraction of the total trajectory length to use as the window.
        Default 0.25 (the "quarter window").
    center_mode : str
        'tau_star'  — window centered on τ*  (default)
        'left'      — [τ* - L, τ*]            (pre-cascade-only variant)
        'right'     — [τ*, τ* + L]            (post-cascade-only variant)
    skip_initial : int
        Don't evaluate any window crossing into the first `skip_initial`
        steps of the trajectory (avoids the model's burn-in).
    fail_when_no_cascade : bool
        If True, raise an error if τ* < 0 (no cascade). If False, silently
        skip such trajectories — they don't contribute to the aggregate.
    """

    window_fraction: float = 0.25
    center_mode: str = "tau_star"
    skip_initial: int = 50
    fail_when_no_cascade: bool = False


def cascade_window(T: int, tau_star: int, cfg: CascadeWindowConfig
                    ) -> Optional[Tuple[int, int]]:
    """Compute (lo, hi) for the cascade window. Returns None if no cascade
    or window is empty after applying skip_initial and clamping to [0, T].
    """
    if tau_star < 0:
        if cfg.fail_when_no_cascade:
            raise ValueError("τ* < 0 indicates no cascade; can't define window")
        return None
    L = max(1, int(T * cfg.window_fraction))
    if cfg.center_mode == "tau_star":
        half = L // 2
        lo, hi = tau_star - half, tau_star + (L - half)
    elif cfg.center_mode == "left":
        lo, hi = tau_star - L, tau_star
    elif cfg.center_mode == "right":
        lo, hi = tau_star, tau_star + L
    else:
        raise ValueError(f"Unknown center_mode: {cfg.center_mode}")

    lo = max(lo, cfg.skip_initial)
    hi = min(hi, T)
    if hi <= lo:
        return None
    return lo, hi


# =============================================================================
# Per-trajectory and aggregate MAE
# =============================================================================


def cascade_window_mae(
    pred_returns: np.ndarray,
    target_returns: np.ndarray,
    tau_star: int,
    cfg: Optional[CascadeWindowConfig] = None,
) -> Dict:
    """Compute MAE inside the cascade window for one trajectory.

    Parameters
    ----------
    pred_returns   : (T,) float — model's predicted returns
    target_returns : (T,) float — actual returns
    tau_star       : int

    Returns
    -------
    dict with:
        mae               : float (NaN if no window)
        rmse              : float (NaN if no window)
        n_window_steps    : int
        window_lo, window_hi : int
        window_was_valid  : bool
    """
    cfg = cfg or CascadeWindowConfig()
    pred = np.asarray(pred_returns, dtype=np.float64)
    targ = np.asarray(target_returns, dtype=np.float64)
    T = min(len(pred), len(targ))

    win = cascade_window(T, tau_star, cfg)
    if win is None:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "n_window_steps": 0,
            "window_lo": -1,
            "window_hi": -1,
            "window_was_valid": False,
        }
    lo, hi = win
    err = pred[lo:hi] - targ[lo:hi]
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "n_window_steps": hi - lo,
        "window_lo": int(lo),
        "window_hi": int(hi),
        "window_was_valid": True,
    }


# =============================================================================
# Aggregate (across trajectories) with rliable IQM + bootstrap CI
# =============================================================================


def iqm_bootstrap_ci(values: Sequence[float], n_boot: int = 5000,
                       confidence: float = 0.95,
                       seed: int = 0) -> Dict:
    """Interquartile mean (IQM) with stratified bootstrap CI.

    The IQM is the mean of values between the 25th and 75th percentiles —
    this is the rliable-recommended robust aggregate for ML evaluation
    (Agarwal et al. 2021).

    Returns dict with keys 'iqm', 'ci_lower', 'ci_upper', 'mean', 'n'.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"iqm": float("nan"), "ci_lower": float("nan"),
                "ci_upper": float("nan"), "mean": float("nan"), "n": 0}

    def iqm(a):
        if len(a) == 0:
            return float("nan")
        lo, hi = np.percentile(a, [25, 75])
        kept = a[(a >= lo) & (a <= hi)]
        return float(kept.mean()) if len(kept) > 0 else float(a.mean())

    rng = np.random.default_rng(seed)
    boots = np.array([
        iqm(rng.choice(arr, size=n, replace=True))
        for _ in range(n_boot)
    ])
    a_lo = (1 - confidence) / 2 * 100
    a_hi = (1 + confidence) / 2 * 100
    ci_lo, ci_hi = np.percentile(boots, [a_lo, a_hi])
    return {
        "iqm": iqm(arr),
        "ci_lower": float(ci_lo),
        "ci_upper": float(ci_hi),
        "mean": float(arr.mean()),
        "n": int(n),
    }


def aggregate_cascade_window_mae(
    per_traj_results: Sequence[Dict],
    n_boot: int = 5000,
    seed: int = 0,
) -> Dict:
    """Aggregate per-trajectory MAE results with rliable IQM + bootstrap CI.

    Parameters
    ----------
    per_traj_results : list of dicts as returned by `cascade_window_mae`.
    n_boot : int
    seed : int

    Returns
    -------
    dict with 'mae_iqm', 'mae_ci_lower', 'mae_ci_upper',
              'mae_mean', 'rmse_iqm', 'rmse_ci_lower', 'rmse_ci_upper',
              'n_valid', 'n_total'
    """
    valid = [r for r in per_traj_results if r["window_was_valid"]]
    n_total = len(per_traj_results)
    if not valid:
        return {
            "mae_iqm": float("nan"), "mae_ci_lower": float("nan"),
            "mae_ci_upper": float("nan"), "mae_mean": float("nan"),
            "rmse_iqm": float("nan"), "rmse_ci_lower": float("nan"),
            "rmse_ci_upper": float("nan"), "rmse_mean": float("nan"),
            "n_valid": 0, "n_total": n_total,
        }

    mae_vals = [r["mae"] for r in valid]
    rmse_vals = [r["rmse"] for r in valid]
    mae_stats = iqm_bootstrap_ci(mae_vals, n_boot=n_boot, seed=seed)
    rmse_stats = iqm_bootstrap_ci(rmse_vals, n_boot=n_boot, seed=seed + 1)
    return {
        "mae_iqm": mae_stats["iqm"],
        "mae_ci_lower": mae_stats["ci_lower"],
        "mae_ci_upper": mae_stats["ci_upper"],
        "mae_mean": mae_stats["mean"],
        "rmse_iqm": rmse_stats["iqm"],
        "rmse_ci_lower": rmse_stats["ci_lower"],
        "rmse_ci_upper": rmse_stats["ci_upper"],
        "rmse_mean": rmse_stats["mean"],
        "n_valid": len(valid),
        "n_total": n_total,
    }


# =============================================================================
# Pairwise improvement: tests if condition A beats condition B
# =============================================================================


def paired_improvement_ci(
    mae_A: Sequence[float],
    mae_B: Sequence[float],
    n_boot: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict:
    """Bootstrap CI on the median paired improvement (B - A).

    Positive median means A wins (lower MAE). Returns CI; if CI excludes
    0 in the favorable direction we have a significant improvement.
    Uses paired bootstrap to control for trajectory-level confounds.

    Parameters
    ----------
    mae_A, mae_B : sequence of float, same length, paired by trajectory
    n_boot, confidence, seed : standard knobs
    """
    A = np.asarray(mae_A, dtype=np.float64)
    B = np.asarray(mae_B, dtype=np.float64)
    if len(A) != len(B):
        raise ValueError(f"mae_A length {len(A)} != mae_B length {len(B)}")
    valid = np.isfinite(A) & np.isfinite(B)
    A = A[valid]
    B = B[valid]
    n = len(A)
    if n == 0:
        return {"median_improvement": float("nan"),
                "ci_lower": float("nan"), "ci_upper": float("nan"),
                "ci_excludes_zero": False, "n": 0}

    diffs = B - A   # positive => A beats B (A has smaller MAE)
    rng = np.random.default_rng(seed)
    boots = np.array([
        np.median(diffs[rng.integers(0, n, size=n)])
        for _ in range(n_boot)
    ])
    a_lo = (1 - confidence) / 2 * 100
    a_hi = (1 + confidence) / 2 * 100
    ci_lo, ci_hi = np.percentile(boots, [a_lo, a_hi])
    return {
        "median_improvement": float(np.median(diffs)),
        "ci_lower": float(ci_lo),
        "ci_upper": float(ci_hi),
        "ci_excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
        "ci_favors_A": bool(ci_lo > 0),
        "n": int(n),
    }


# =============================================================================
# Smoke test
# =============================================================================


if __name__ == "__main__":
    print("[cascade_window] smoke test")
    rng = np.random.default_rng(0)
    T = 1000
    tau_star = 600

    # Synthetic trajectory: low noise pre-cascade, high noise post-cascade
    target = np.zeros(T)
    target[:tau_star] = rng.normal(0, 0.005, tau_star)
    target[tau_star:] = rng.normal(0, 0.025, T - tau_star)

    # Two predictors:
    pred_good = target + rng.normal(0, 0.001, T)
    pred_bad = rng.normal(0, 0.005, T)

    cfg = CascadeWindowConfig(window_fraction=0.25)
    win = cascade_window(T, tau_star, cfg)
    print(f"   T={T}, τ*={tau_star}, window = {win}")
    assert win == (475, 725), f"unexpected window {win}"

    res_good = cascade_window_mae(pred_good, target, tau_star, cfg)
    res_bad = cascade_window_mae(pred_bad, target, tau_star, cfg)
    print(f"   good predictor MAE in window:  {res_good['mae']:.5f}")
    print(f"   bad  predictor MAE in window:  {res_bad['mae']:.5f}")
    assert res_good["mae"] < res_bad["mae"]

    # Test no-cascade case
    res_no = cascade_window_mae(pred_good, target, -1, cfg)
    print(f"   τ*=-1 result: window_was_valid = {res_no['window_was_valid']}")
    assert not res_no["window_was_valid"]

    # Aggregate over multiple "trajectories"
    per_traj = []
    rng = np.random.default_rng(1)
    n_traj = 30
    for i in range(n_traj):
        tgt = rng.normal(0, 0.01, T)
        prd_a = tgt + rng.normal(0, 0.001, T)  # condition A: better
        prd_b = tgt + rng.normal(0, 0.005, T)  # condition B: worse
        ts = rng.integers(400, 800)
        per_traj.append({
            "A": cascade_window_mae(prd_a, tgt, ts, cfg),
            "B": cascade_window_mae(prd_b, tgt, ts, cfg),
        })

    agg_A = aggregate_cascade_window_mae([r["A"] for r in per_traj])
    agg_B = aggregate_cascade_window_mae([r["B"] for r in per_traj])
    print(f"\n   aggregate (n={n_traj} trajectories):")
    print(f"     condition A: IQM = {agg_A['mae_iqm']:.5f}  "
          f"CI=[{agg_A['mae_ci_lower']:.5f}, {agg_A['mae_ci_upper']:.5f}]")
    print(f"     condition B: IQM = {agg_B['mae_iqm']:.5f}  "
          f"CI=[{agg_B['mae_ci_lower']:.5f}, {agg_B['mae_ci_upper']:.5f}]")

    # Paired improvement
    pi = paired_improvement_ci(
        [r["A"]["mae"] for r in per_traj],
        [r["B"]["mae"] for r in per_traj],
    )
    print(f"\n   paired improvement (A beats B):")
    print(f"     median improvement = {pi['median_improvement']:+.5f}  "
          f"CI=[{pi['ci_lower']:+.5f}, {pi['ci_upper']:+.5f}]")
    print(f"     CI excludes 0:         {pi['ci_excludes_zero']}  "
          f"(favors A: {pi['ci_favors_A']})")
    assert pi["ci_excludes_zero"] and pi["ci_favors_A"]

    print("\n[cascade_window] smoke test PASSED")
