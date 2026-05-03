#!/usr/bin/env python3
"""
augmented_cck.py — fit the augmented CCK regression with κ̄_OR as
the third regressor, on the regenerated v34d trajectory cache.

The base CCK specification (Chang, Cheng & Khorana 2000):
    CSAD_t = α + β1 |R_m,t| + β2 R_m,t^2 + ε_t
Herding ⇒ β2 < 0 ("dispersion compresses under coordination").

The augmented specification §5.cck-augmented predicts:
    CSAD_t = α + β1 |R_m,t| + β2 R_m,t^2 + γ_3 κ̄_OR(t) + ε_t
GeomHerd's claim: γ_3 < 0 with significance, AND |γ_3| materially
absorbs the β2 coefficient — i.e., the geometric signal explains the
herding non-linearity that price-only CCK leaves to β2.

Per-seed: HAC (Newey-West, lag=4) standard errors, two-sided p-values.
Cross-seed: bootstrap on the median γ_3 across supercritical seeds.

Inputs : cache built by regenerate_v34d_traces.py.
Outputs:
    <out-dir>/per_seed_aug_cck.csv
    <out-dir>/summary.json
    paper/auto/cck_augmented_macros.tex   (TeX macros for §5.cck-augmented)

Usage:
    python scripts/augmented_cck.py \\
        --cache-root MAGeomHerd/results/v34d_traces_cache \\
        --out-dir   MAGeomHerd/results/v34d_aug_cck \\
        --tex-out   paper/auto/cck_augmented_macros.tex
"""
from __future__ import annotations

import argparse
import json
from math import erf, sqrt
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _csad(returns: np.ndarray) -> np.ndarray:
    """Cross-sectional absolute deviation: mean over assets of |R_i,t - R_m,t|."""
    market = returns.mean(axis=1, keepdims=True)
    return np.mean(np.abs(returns - market), axis=1)


def _market_return(returns: np.ndarray) -> np.ndarray:
    return returns.mean(axis=1)


def _newey_west_se(X: np.ndarray, residuals: np.ndarray, lag: int = 4) -> np.ndarray:
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    S = np.zeros((k, k))
    for j in range(lag + 1):
        weight = 1.0 - j / (lag + 1)
        for t in range(j, n):
            u_t = residuals[t]
            u_tj = residuals[t - j]
            outer = (X[t : t + 1].T @ X[t - j : t - j + 1]) * (u_t * u_tj)
            if j == 0:
                S += outer
            else:
                S += weight * (outer + outer.T)
    cov = XtX_inv @ S @ XtX_inv * n
    return np.sqrt(np.diag(cov))


def _two_sided_p(z: float) -> float:
    if not np.isfinite(z):
        return float("nan")
    return float(2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0)))))


def fit_cck(
    returns: np.ndarray,
    kappa_bar_aligned: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Returns coefficient estimates for both base and augmented CCK.

    If kappa_bar_aligned is provided, it must already be aligned to returns
    (same time axis, same length).
    """
    csad_t = _csad(returns)
    rm = _market_return(returns)
    valid = np.isfinite(csad_t) & np.isfinite(rm)
    if kappa_bar_aligned is not None:
        valid = valid & np.isfinite(kappa_bar_aligned)
    if int(valid.sum()) < 30:
        return {
            "n": int(valid.sum()),
            "beta2": float("nan"),
            "se_beta2": float("nan"),
            "p_beta2": float("nan"),
            "gamma3": float("nan"),
            "se_gamma3": float("nan"),
            "p_gamma3": float("nan"),
            "beta2_aug": float("nan"),
            "se_beta2_aug": float("nan"),
        }
    csad_t = csad_t[valid]
    rm = rm[valid]
    n_obs = int(csad_t.size)

    X_base = np.column_stack([np.ones_like(rm), np.abs(rm), rm**2])
    XtX_inv = np.linalg.inv(X_base.T @ X_base)
    beta = XtX_inv @ X_base.T @ csad_t
    resid_base = csad_t - X_base @ beta
    se_base = _newey_west_se(X_base, resid_base, lag=4)
    z_b2 = beta[2] / se_base[2] if se_base[2] > 0 else float("nan")

    out: Dict[str, Any] = {
        "n": n_obs,
        "beta2": float(beta[2]),
        "se_beta2": float(se_base[2]),
        "p_beta2": _two_sided_p(z_b2),
    }

    if kappa_bar_aligned is not None:
        kbar = kappa_bar_aligned[valid]
        kbar_z = (kbar - np.nanmean(kbar)) / (np.nanstd(kbar) + 1e-12)
        X_aug = np.column_stack([np.ones_like(rm), np.abs(rm), rm**2, kbar_z])
        try:
            XtX_inv_aug = np.linalg.inv(X_aug.T @ X_aug)
            beta_aug = XtX_inv_aug @ X_aug.T @ csad_t
            resid_aug = csad_t - X_aug @ beta_aug
            se_aug = _newey_west_se(X_aug, resid_aug, lag=4)
            z_g3 = beta_aug[3] / se_aug[3] if se_aug[3] > 0 else float("nan")
            out.update(
                {
                    "beta2_aug": float(beta_aug[2]),
                    "se_beta2_aug": float(se_aug[2]),
                    "gamma3": float(beta_aug[3]),
                    "se_gamma3": float(se_aug[3]),
                    "p_gamma3": _two_sided_p(z_g3),
                    "kbar_centered": True,
                }
            )
        except np.linalg.LinAlgError:
            out.update(
                {
                    "beta2_aug": float("nan"),
                    "se_beta2_aug": float("nan"),
                    "gamma3": float("nan"),
                    "se_gamma3": float("nan"),
                    "p_gamma3": float("nan"),
                    "kbar_centered": False,
                }
            )

    return out


def _expand_kbar_to_T(kappa_bar: np.ndarray, snap_times: np.ndarray, T: int) -> np.ndarray:
    """Forward-fill the snapshot trace to a per-step series of length T."""
    out = np.full(T, np.nan, dtype=np.float64)
    for i in range(len(snap_times)):
        t = int(snap_times[i])
        if 0 <= t < T:
            out[t] = float(kappa_bar[i])
    last = float("nan")
    for t in range(T):
        if np.isfinite(out[t]):
            last = out[t]
        else:
            out[t] = last
    return out


def _bootstrap_median(
    values: np.ndarray, n_boot: int = 5000, ci: float = 0.95, seed: int = 7
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if values.size < 4:
        return {
            "median": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "n": int(values.size),
        }
    n = values.size
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.median(values[idx]))
    alpha = (1 - ci) / 2
    return {
        "median": float(np.median(values)),
        "ci_lower": float(np.quantile(boot, alpha)),
        "ci_upper": float(np.quantile(boot, 1 - alpha)),
        "n": int(n),
    }


def _returns_from_prices(prices: np.ndarray) -> np.ndarray:
    """Log-returns; first row dropped vs price rows."""
    p = np.asarray(prices, dtype=float)
    log_p = np.log(np.maximum(p, 1e-12))
    return np.diff(log_p, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tex-out", type=Path, default=None)
    ap.add_argument("--super-cutoff", type=float, default=1.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.cache_root.glob("seed_*_sweep_*.npz"))
    if not files:
        print(f"ERROR: no cache files under {args.cache_root}")
        return 2

    rows: List[Dict[str, Any]] = []
    for f in files:
        try:
            stem = f.stem
            parts = stem.split("_")
            seed = int(parts[1])
            sv = float(parts[3])
        except Exception:
            print(f"  skip (bad filename): {f.name}")
            continue
        with np.load(f) as Z:
            prices = np.asarray(Z["prices"])
            kappa_bar = np.asarray(Z["kappa_bar"])
            snap_t = np.asarray(Z["snap_times"])
            event_t = int(Z["event_t"]) if "event_t" in Z else -1

        rets = _returns_from_prices(prices)
        T_full = prices.shape[0]
        kbar_t = _expand_kbar_to_T(kappa_bar, snap_t, T_full)[1:]
        result = fit_cck(rets, kappa_bar_aligned=kbar_t)
        result.update(
            {
                "seed": seed,
                "sweep_value": sv,
                "supercritical": (sv >= args.super_cutoff),
                "event_t": event_t,
            }
        )
        rows.append(result)

    n = len(rows)
    n_super = sum(1 for r in rows if r["supercritical"])
    print(f"\n  fitted CCK on {n} trajectories ({n_super} supercritical)")

    csv_path = args.out_dir / "per_seed_aug_cck.csv"
    cols = [
        "seed",
        "sweep_value",
        "supercritical",
        "event_t",
        "n",
        "beta2",
        "se_beta2",
        "p_beta2",
        "beta2_aug",
        "se_beta2_aug",
        "gamma3",
        "se_gamma3",
        "p_gamma3",
    ]
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    print(f"  wrote {csv_path}")

    super_rows = [r for r in rows if r["supercritical"]]
    gamma3_super = np.asarray([r.get("gamma3", float("nan")) for r in super_rows])
    beta2_base = np.asarray([r.get("beta2", float("nan")) for r in super_rows])
    beta2_aug = np.asarray([r.get("beta2_aug", float("nan")) for r in super_rows])

    boot_g3 = _bootstrap_median(gamma3_super)
    boot_b2_base = _bootstrap_median(beta2_base)
    boot_b2_aug = _bootstrap_median(beta2_aug)

    p_sig = []
    for r in super_rows:
        p_g3 = r.get("p_gamma3", float("nan"))
        g3 = r.get("gamma3", float("nan"))
        if np.isfinite(p_g3) and np.isfinite(g3) and g3 < 0 and p_g3 < 0.05:
            p_sig.append(1)
        else:
            p_sig.append(0)
    frac_sig_neg = float(np.mean(p_sig)) if p_sig else float("nan")

    abs_shrink_pct = float("nan")
    if (
        np.isfinite(boot_b2_base["median"])
        and abs(boot_b2_base["median"]) > 1e-12
        and np.isfinite(boot_b2_aug["median"])
    ):
        abs_shrink_pct = (
            1 - abs(boot_b2_aug["median"]) / abs(boot_b2_base["median"])
        ) * 100

    summary = {
        "n_trajectories": n,
        "n_supercritical": n_super,
        "median_gamma3": boot_g3,
        "median_beta2_base": boot_b2_base,
        "median_beta2_augmented": boot_b2_aug,
        "frac_seeds_gamma3_neg_sig": frac_sig_neg,
        "beta2_abs_shrink_pct_after_kappa": abs_shrink_pct,
        "notes": (
            "γ_3 sign+significance is the §5.cck-augmented headline. "
            "abs_shrink quantifies how much of CCK's herding non-linearity "
            "the curvature regressor absorbs."
        ),
    }
    sum_path = args.out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {sum_path}")
    print("\n  ===== HEADLINE =====")
    print(
        f"  median γ_3 = {boot_g3['median']:.4g}  "
        f"CI [{boot_g3['ci_lower']:.4g}, {boot_g3['ci_upper']:.4g}]  n={boot_g3['n']}"
    )
    print(f"  fraction supercritical seeds with γ_3<0 at p<0.05: {frac_sig_neg:.2f}")
    if np.isfinite(abs_shrink_pct):
        print(f"  |β_2| shrinks by {abs_shrink_pct:.1f}% after adding κ̄_OR")

    if args.tex_out is not None:
        args.tex_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "% Augmented CCK headline macros (auto-generated)",
            "% Source: scripts/augmented_cck.py",
            "",
        ]

        def _emit(name: str, value: str) -> None:
            lines.append(rf"\newcommand{{\{name}}}{{{value}\xspace}}")

        def _fmt(x: float, prec: int) -> str:
            return "n/a" if not np.isfinite(x) else f"{x:.{prec}g}"

        _emit("gammaThreeMedian", _fmt(boot_g3["median"], 3))
        _emit(
            "gammaThreeCI",
            f"[{_fmt(boot_g3['ci_lower'], 3)},\\,{_fmt(boot_g3['ci_upper'], 3)}]",
        )
        _emit("gammaThreeNSeeds", f"{boot_g3['n']}")
        _emit("gammaThreeFracSig", _fmt(frac_sig_neg, 2))
        _emit("betaTwoBaseMedian", _fmt(boot_b2_base["median"], 3))
        _emit("betaTwoAugMedian", _fmt(boot_b2_aug["median"], 3))
        _emit("betaTwoAbsShrinkPct", _fmt(abs_shrink_pct, 1))
        args.tex_out.write_text("\n".join(lines) + "\n")
        print(f"  wrote {args.tex_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
