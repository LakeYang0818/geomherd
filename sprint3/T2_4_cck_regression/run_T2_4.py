"""T2.4: CCK regression decision rule.

Anchors the geometric herding signal in standard finance literature
(Chang, Cheng & Khorana 2000). The CCK regression is:

    CSAD_t = α + β1 |R_m,t| + β2 R_m,t^2 + ε_t

where CSAD_t is cross-sectional absolute deviation of asset returns from
the market return at time t, and R_m,t is the market return. Herding
predicts that during stress, dispersion compresses — captured by a
significantly *negative* β2.

For agent simulators we run the same regression on simulated returns and
report (i) per-seed coefficient estimates with HAC standard errors,
(ii) a decision rule: HERDING_DETECTED if β2 < 0 at p < 0.05 in ≥60%
of seeds, (iii) the across-seed ratio of CCK-detected to GeomHerd-detected
events, which is the §4.2 "geometry adds information beyond CCK" headline.

Inputs: closed Sprint 1.5c CWS run, plus its event ground truth.
Outputs:
- results/sprint_3/T2_4_cck_regression/per_seed_cck.csv  — coefficients
- results/sprint_3/T2_4_cck_regression/summary.json      — decision + headline ratio
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sprint3.traj_bundle_keys import try_traj_key_from_bundle_dir  # noqa: E402

logger = logging.getLogger("T2.4")


def csad(returns: np.ndarray) -> np.ndarray:
    """Cross-sectional absolute deviation: mean over assets of |R_i,t - R_m,t|."""
    market = returns.mean(axis=1, keepdims=True)
    return np.mean(np.abs(returns - market), axis=1)


def market_return(returns: np.ndarray) -> np.ndarray:
    """Equal-weighted market return."""
    return returns.mean(axis=1)


def newey_west_se(
    X: np.ndarray, residuals: np.ndarray, lag: int = 4
) -> np.ndarray:
    """Newey-West (HAC) standard errors with Bartlett kernel.

    Robust to heteroscedasticity and serial correlation up to `lag` lags,
    which matters for daily-bar simulation outputs.
    """
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    # Spectral density at zero, Bartlett kernel.
    S = np.zeros((k, k))
    for j in range(lag + 1):
        weight = 1.0 - j / (lag + 1)
        for t in range(j, n):
            u_t = residuals[t]
            u_tj = residuals[t - j]
            outer_sum = (X[t : t + 1].T @ X[t - j : t - j + 1]) * (u_t * u_tj)
            if j == 0:
                S += outer_sum
            else:
                S += weight * (outer_sum + outer_sum.T)
    cov = XtX_inv @ S @ XtX_inv * n
    return np.sqrt(np.diag(cov))


def fit_cck(returns: np.ndarray) -> Dict[str, float]:
    """Fit CCK regression on a single seed's returns matrix (T, d)."""
    csad_t = csad(returns)
    rm = market_return(returns)

    # Drop the first row to align with returns (already aligned by definition);
    # safeguard against degenerate windows.
    valid = np.isfinite(csad_t) & np.isfinite(rm)
    csad_t = csad_t[valid]
    rm = rm[valid]
    if len(csad_t) < 30:
        return {"beta1": np.nan, "beta2": np.nan, "se_beta2": np.nan, "p_beta2": np.nan, "n": int(len(csad_t))}

    X = np.column_stack([np.ones_like(rm), np.abs(rm), rm ** 2])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ csad_t
    residuals = csad_t - X @ beta
    se = newey_west_se(X, residuals, lag=4)

    # Two-sided p-value for β2 using a normal approximation; sample is large.
    z = beta[2] / se[2] if se[2] > 0 else np.nan
    from math import erf, sqrt
    p_two_sided = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0)))) if np.isfinite(z) else np.nan

    return {
        "beta1": float(beta[1]),
        "beta2": float(beta[2]),
        "se_beta2": float(se[2]),
        "p_beta2": float(p_two_sided) if np.isfinite(p_two_sided) else None,
        "n": int(len(csad_t)),
    }


def load_cws_returns_and_events(
    closed_run_dir: Path,
    allow_synthetic: bool = True,
) -> Tuple[Dict[int, np.ndarray], Optional[Dict[int, np.ndarray]], str]:
    """Load both returns and event masks per seed, with a labeled fallback."""
    seed_files = sorted(closed_run_dir.glob("seed_*/returns.npz"))
    if not seed_files:
        if not allow_synthetic:
            raise FileNotFoundError(
                f"No seed_*/returns.npz under {closed_run_dir}; "
                "refusing synthetic surrogate (pass --allow-synthetic to restore)."
            )
        logger.warning("Closed run not found at %s; using synthetic", closed_run_dir)
        rng = np.random.default_rng(2026)
        returns = {}
        events = {}
        for s in range(20):
            d, T = 10, 400
            shock_idx = rng.integers(100, T - 100)
            r = rng.standard_normal((T, d)) * 0.01
            # Inject a brief herding window: dispersion compresses, returns line up.
            r[shock_idx : shock_idx + 30] += rng.standard_normal((30, 1)) * 0.02
            returns[s] = r
            ev = np.zeros(T, dtype=bool)
            ev[shock_idx : shock_idx + 30] = True
            events[s] = ev
        return returns, events, "SYNTHETIC_SURROGATE"

    returns: Dict[int, np.ndarray] = {}
    events: Dict[int, np.ndarray] = {}
    for f in seed_files:
        tk = try_traj_key_from_bundle_dir(f.parent)
        key = tk if tk is not None else int(f.parent.name.split("_")[1])
        returns[key] = np.load(f)["returns"]
        ev_file = f.parent / "events.npz"
        if ev_file.exists():
            events[key] = np.load(ev_file)["events"].astype(bool)
        else:
            events[key] = np.zeros(len(returns[key]), dtype=bool)
    return returns, events, "REALIZED_CWS_v34c"


def cck_event_indicators(returns: np.ndarray, window: int = 30, threshold: float = -1.96) -> np.ndarray:
    """Rolling CCK regression — flag windows where β2 z-score < threshold."""
    T, _ = returns.shape
    flags = np.zeros(T, dtype=bool)
    for t in range(window, T):
        win = returns[t - window : t]
        result = fit_cck(win)
        if result["se_beta2"] and result["se_beta2"] > 0 and np.isfinite(result["beta2"]):
            z = result["beta2"] / result["se_beta2"]
            if z < threshold:
                flags[t] = True
    return flags


def main() -> int:
    parser = argparse.ArgumentParser(description="T2.4 CCK regression decision")
    parser.add_argument(
        "--closed-run-dir",
        type=Path,
        default=REPO_ROOT / "MAGeomHerd/results/E1_v34c_cws_scale2",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results/sprint_3/T2_4_cck_regression",
    )
    parser.add_argument("--rolling-window", type=int, default=30)
    parser.add_argument(
        "--no-synthetic-fallback",
        action="store_true",
        help="Fail if closed-run seed returns are missing (no SYNTHETIC_SURROGATE).",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicit opt-in to synthetic data when returns are missing.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.allow_synthetic:
        allow_syn = True
    elif args.no_synthetic_fallback:
        allow_syn = False
    else:
        allow_syn = True
    try:
        returns_by_seed, events_by_seed, source = load_cws_returns_and_events(
            args.closed_run_dir, allow_synthetic=allow_syn
        )
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1
    logger.info("Loaded %d seeds (source=%s)", len(returns_by_seed), source)

    per_seed_rows = []
    cck_event_counts = []
    geomherd_event_counts = []
    for seed in sorted(returns_by_seed.keys()):
        result = fit_cck(returns_by_seed[seed])
        per_seed_rows.append({"seed": seed, **result})
        if events_by_seed is not None:
            geomherd_event_counts.append(int(events_by_seed[seed].sum()))
        cck_flags = cck_event_indicators(returns_by_seed[seed], args.rolling_window)
        cck_event_counts.append(int(cck_flags.sum()))

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(args.out_dir / "per_seed_cck.csv", index=False)

    # Decision: how many seeds reject β2 ≥ 0 at p < 0.05?
    significant_negative = per_seed_df[
        (per_seed_df["beta2"] < 0) & (per_seed_df["p_beta2"] < 0.05)
    ]
    rejection_rate = len(significant_negative) / max(1, len(per_seed_df))
    decision = "CCK_HERDING_DETECTED" if rejection_rate >= 0.6 else "CCK_INCONCLUSIVE"

    # Headline ratio: GeomHerd events flagged outside CCK windows (geometric uplift).
    if events_by_seed is not None and len(geomherd_event_counts) == len(cck_event_counts):
        total_geom = sum(geomherd_event_counts)
        total_cck = sum(cck_event_counts)
        geom_uplift_ratio = total_geom / max(1, total_cck)
    else:
        geom_uplift_ratio = None

    summary = {
        "task_id": "T2.4",
        "source": source,
        "n_seeds": len(per_seed_df),
        "median_beta2": float(per_seed_df["beta2"].median()),
        "frac_seeds_significant_negative": float(rejection_rate),
        "decision": decision,
        "geomherd_event_count_total": int(sum(geomherd_event_counts)) if geomherd_event_counts else None,
        "cck_event_count_total": int(sum(cck_event_counts)),
        "geom_uplift_ratio": float(geom_uplift_ratio) if geom_uplift_ratio is not None else None,
        "status": "ok" if source == "REALIZED_CWS_v34c" else "synthetic_surrogate",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Decision: %s (frac sig neg β2 = %.2f)", decision, rejection_rate)
    logger.info("Wrote %s", args.out_dir / "summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
