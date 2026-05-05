"""T3.2: V_eff baselines on CWS substrate.

Compares V_eff (effective volatility from the agent-graph geometry) against
four standard covariance estimators on the same forecasting task that §4.3
reports for the GeomHerd head:

- Realized covariance over the same rolling window
- Ledoit-Wolf shrinkage (sklearn)
- Oracle Approximating Shrinkage (sklearn)
- Graphical Lasso with cross-validated penalty (sklearn)

For each estimator we (a) form the implied volatility forecast for h=10 bars,
(b) compute MAE against realized volatility on held-out windows, and (c)
report the relative improvement of V_eff over each baseline. The §4.2 claim
that V_eff dominates is validated when V_eff has lower MAE than every
baseline at p < 0.05 by paired bootstrap.

Inputs: closed Sprint 1.5c CWS run (returns + V_eff outputs).
Outputs:
- results/sprint_3/T3_2_veff_baselines/per_seed_baselines.csv
- results/sprint_3/T3_2_veff_baselines/summary.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sprint3.traj_bundle_keys import try_traj_key_from_bundle_dir  # noqa: E402

logger = logging.getLogger("T3.2")


def realized_volatility_forecast(returns: np.ndarray, t_w: int, h: int) -> np.ndarray:
    """Persistence forecast: vol_t,h ≈ vol(t-t_w:t). Returns (T - t_w - h, d)."""
    T, d = returns.shape
    out = []
    for t in range(t_w, T - h):
        win = returns[t - t_w : t]
        out.append(win.std(axis=0))
    return np.array(out)


def ledoit_wolf_forecast(returns: np.ndarray, t_w: int, h: int) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance → diagonal vol forecast."""
    try:
        from sklearn.covariance import LedoitWolf
    except ImportError:
        return np.full((max(0, len(returns) - t_w - h), returns.shape[1]), np.nan)

    out = []
    for t in range(t_w, len(returns) - h):
        win = returns[t - t_w : t]
        try:
            cov = LedoitWolf().fit(win).covariance_
            out.append(np.sqrt(np.diag(cov)))
        except Exception:
            out.append(np.full(returns.shape[1], np.nan))
    return np.array(out) if out else np.zeros((0, returns.shape[1]))


def oas_forecast(returns: np.ndarray, t_w: int, h: int) -> np.ndarray:
    """Oracle Approximating Shrinkage covariance → diagonal vol forecast."""
    try:
        from sklearn.covariance import OAS
    except ImportError:
        return np.full((max(0, len(returns) - t_w - h), returns.shape[1]), np.nan)

    out = []
    for t in range(t_w, len(returns) - h):
        win = returns[t - t_w : t]
        try:
            cov = OAS().fit(win).covariance_
            out.append(np.sqrt(np.diag(cov)))
        except Exception:
            out.append(np.full(returns.shape[1], np.nan))
    return np.array(out) if out else np.zeros((0, returns.shape[1]))


def glasso_forecast(returns: np.ndarray, t_w: int, h: int) -> np.ndarray:
    """Graphical Lasso CV → covariance → diagonal vol forecast."""
    try:
        from sklearn.covariance import GraphicalLassoCV
    except ImportError:
        return np.full((max(0, len(returns) - t_w - h), returns.shape[1]), np.nan)

    out = []
    for t in range(t_w, len(returns) - h):
        win = returns[t - t_w : t]
        try:
            cov = GraphicalLassoCV(max_iter=200).fit(win).covariance_
            out.append(np.sqrt(np.diag(cov)))
        except Exception:
            # GLASSO can fail when ill-conditioned — fall back to sample diagonal.
            out.append(win.std(axis=0))
    return np.array(out) if out else np.zeros((0, returns.shape[1]))


def veff_forecast_bundle(bundle_dir: Path, t_w: int, h: int) -> np.ndarray:
    """Load pre-computed V_eff from the same directory as ``returns.npz``."""
    veff_file = bundle_dir / "veff.npz"
    if veff_file.exists():
        veff = np.load(veff_file)["veff"]
        return np.array([np.sqrt(np.diag(v)) for v in veff[:-h]])
    return np.zeros((0, 0))


def veff_forecast(closed_run_dir: Path, seed: int, t_w: int, h: int) -> np.ndarray:
    """Legacy layout: ``seed_<n>/veff.npz`` under closed_run_dir."""
    veff_file = closed_run_dir / f"seed_{seed}/veff.npz"
    if veff_file.exists():
        veff = np.load(veff_file)["veff"]
        return np.array([np.sqrt(np.diag(v)) for v in veff[:-h]])
    for alt in sorted(closed_run_dir.glob(f"seed_{seed:03d}_kappa_*/veff.npz")):
        veff = np.load(alt)["veff"]
        return np.array([np.sqrt(np.diag(v)) for v in veff[:-h]])
    return np.zeros((0, 0))


def realized_target(returns: np.ndarray, t_w: int, h: int) -> np.ndarray:
    """The thing we're forecasting: rolling vol over the next h bars."""
    out = []
    for t in range(t_w, len(returns) - h):
        next_h = returns[t : t + h]
        out.append(next_h.std(axis=0))
    return np.array(out)


def mae(forecast: np.ndarray, target: np.ndarray) -> float:
    """Mean absolute error, robust to NaNs."""
    if forecast.shape != target.shape:
        n = min(len(forecast), len(target))
        forecast = forecast[:n]
        target = target[:n]
    diff = np.abs(forecast - target)
    return float(np.nanmean(diff))


def paired_bootstrap_p_value(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> float:
    """One-sided test: P(MAE_a >= MAE_b)."""
    rng = np.random.default_rng(seed)
    diffs = a - b
    boot = np.array(
        [np.mean(rng.choice(diffs, len(diffs), replace=True)) for _ in range(n_boot)]
    )
    return float(np.mean(boot <= 0))


def load_cws_returns(closed_run_dir: Path) -> Tuple[Dict[int, np.ndarray], str]:
    seed_files = sorted(closed_run_dir.glob("seed_*/returns.npz"))
    if not seed_files:
        rng = np.random.default_rng(2026)
        return {s: rng.standard_normal((400, 10)) * 0.01 for s in range(20)}, "SYNTHETIC_SURROGATE"
    out: Dict[int, np.ndarray] = {}
    for f in seed_files:
        tk = try_traj_key_from_bundle_dir(f.parent)
        key = tk if tk is not None else int(f.parent.name.split("_")[1])
        out[key] = np.load(f)["returns"]
    return out, "REALIZED_CWS_v34c"


def main() -> int:
    parser = argparse.ArgumentParser(description="T3.2 V_eff baselines")
    parser.add_argument(
        "--closed-run-dir",
        type=Path,
        default=REPO_ROOT / "MAGeomHerd/results/E1_v34c_cws_scale2",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "MAGeomHerd/results/sprint_3/T3_2_veff_baselines",
    )
    parser.add_argument("--t-w", type=int, default=120)
    parser.add_argument("--h", type=int, default=10)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    returns_by_seed, source = load_cws_returns(args.closed_run_dir)
    logger.info("Loaded %d trajectories (source=%s)", len(returns_by_seed), source)

    rows: list = []
    if source == "SYNTHETIC_SURROGATE":
        for seed, returns in returns_by_seed.items():
            target = realized_target(returns, args.t_w, args.h)
            forecasts = {
                "realized_cov": realized_volatility_forecast(returns, args.t_w, args.h),
                "ledoit_wolf": ledoit_wolf_forecast(returns, args.t_w, args.h),
                "oas":          oas_forecast(returns, args.t_w, args.h),
                "glasso":       glasso_forecast(returns, args.t_w, args.h),
                "veff":         veff_forecast(args.closed_run_dir, seed, args.t_w, args.h),
            }
            forecasts = {k: v for k, v in forecasts.items() if v.size > 0}
            for name, fc in forecasts.items():
                rows.append({"seed": seed, "estimator": name, "mae": mae(fc, target)})
            logger.info("seed=%s estimators=%s", seed, list(forecasts.keys()))
    else:
        for f in sorted(args.closed_run_dir.glob("seed_*/returns.npz")):
            bundle = f.parent
            tk = try_traj_key_from_bundle_dir(bundle)
            key = tk if tk is not None else int(bundle.name.split("_")[1])
            returns = np.load(f)["returns"]
            target = realized_target(returns, args.t_w, args.h)
            forecasts = {
                "realized_cov": realized_volatility_forecast(returns, args.t_w, args.h),
                "ledoit_wolf": ledoit_wolf_forecast(returns, args.t_w, args.h),
                "oas":          oas_forecast(returns, args.t_w, args.h),
                "glasso":       glasso_forecast(returns, args.t_w, args.h),
                "veff":         veff_forecast_bundle(bundle, args.t_w, args.h),
            }
            if forecasts["veff"].size == 0:
                z = np.load(f)
                if "job_seed" in z.files:
                    js = int(z["job_seed"])
                else:
                    js = int(bundle.name.split("_")[1])
                forecasts["veff"] = veff_forecast(args.closed_run_dir, js, args.t_w, args.h)
            forecasts = {k: v for k, v in forecasts.items() if v.size > 0}
            for name, fc in forecasts.items():
                rows.append({"seed": key, "estimator": name, "mae": mae(fc, target)})
            logger.info("traj_key=%s estimators=%s", key, list(forecasts.keys()))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "per_seed_baselines.csv", index=False)

    # Aggregate: median MAE per estimator + paired-bootstrap p of V_eff vs each.
    summary_rows = []
    for est, sub in df.groupby("estimator"):
        summary_rows.append({"estimator": est, "median_mae": float(sub["mae"].median())})
    summary_df = pd.DataFrame(summary_rows).sort_values("median_mae").reset_index(drop=True)

    p_values = {}
    if "veff" in df["estimator"].unique():
        veff_seeds = df[df["estimator"] == "veff"].set_index("seed")["mae"]
        for est in df["estimator"].unique():
            if est == "veff":
                continue
            est_seeds = df[df["estimator"] == est].set_index("seed")["mae"]
            common = veff_seeds.index.intersection(est_seeds.index)
            if len(common) >= 5:
                p = paired_bootstrap_p_value(
                    est_seeds.loc[common].to_numpy(),
                    veff_seeds.loc[common].to_numpy(),
                )
                p_values[f"veff_better_than_{est}"] = p

    summary = {
        "task_id": "T3.2",
        "source": source,
        "n_seeds": int(df["seed"].nunique()),
        "by_estimator": summary_df.to_dict(orient="records"),
        "p_values": p_values,
        "decision": (
            "VEFF_DOMINATES"
            if all(p < 0.05 for p in p_values.values()) and len(p_values) >= 3
            else "VEFF_PARTIAL"
        ),
        "status": "ok" if source == "REALIZED_CWS_v34c" else "synthetic_surrogate",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Decision: %s", summary["decision"])
    logger.info("Wrote %s", args.out_dir / "summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
