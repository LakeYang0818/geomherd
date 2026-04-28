"""
CSAD ↔ kappa_bar bridge (Chang-Cheng-Khorana augmented regression).

The role of this module in the agent-saturated-market narrative is
explicitly negative: CSAD is the *baseline* herding measure whose
discriminative power we expect to decay as the agent-saturation level
s = kappa/kappa_c increases. The value of this module is to pin down,
empirically and via Granger causality, where and how fast CSAD loses to
the geometric measure kappa_bar.

CSAD-Curvature Bridge (Contribution C2)
=======================================

Drop-in replacement for the previous csad_bridge.py.

New in this revision
--------------------
  * bootstrap_null()  — Dang-Lin (2017) style wild bootstrap for the
    γ₃ coefficient in the augmented CSAD regression. Gives a
    heteroskedasticity-robust p-value without parametric assumptions
    about the CSAD noise.  This is the enabler for gate G3
    ("γ₃ p<0.05 in ≥2 regimes") that experiments/run_csad_bridge.py
    reports on.

All other public functions are unchanged in name, signature, and
return shape.  You can swap this file in without touching any caller.

In the agent-saturated regime (``s >> 1``) the CSAD signal is expected to
compress toward zero (all agents move together, statistical dispersion
collapses). κ̄, measuring geometric rather than statistical dispersion,
does not suffer the same collapse. This is the qualitative prediction
that the agent-saturation sweep (``experiments/03_agent_saturation_sweep.py``)
tests.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# 1) Theoretical bridge:  CSAD  ≈  a (1 − κ̄)^b  +  c    with b ≈ ½
# ---------------------------------------------------------------------------
def validate_csad_curvature_bridge(csad_values, kappa_values):
    """Fit CSAD = a(1-κ̄)^b + c. Target: b≈0.5, R²>0.8."""
    csad = np.asarray(csad_values, dtype=float)
    kappa = np.asarray(kappa_values, dtype=float)
    valid = np.isfinite(csad) & np.isfinite(kappa) & (1 - kappa > 0)
    if np.sum(valid) < 3:
        return {"r_squared": 0, "a": np.nan, "b": np.nan, "c": np.nan,
                "bridge_validated": False}
    cv, kv = csad[valid], kappa[valid]

    def model(k, a, b, c):
        return a * np.power(np.maximum(1 - k, 1e-10), b) + c

    try:
        popt, _ = curve_fit(
            model, kv, cv, p0=[0.01, 0.5, 0],
            maxfev=5000, bounds=([0, 0, -1], [10, 5, 1])
        )
        pred = model(kv, *popt)
        ss_res = np.sum((cv - pred) ** 2)
        ss_tot = np.sum((cv - np.mean(cv)) ** 2)
        r2 = 1 - ss_res / max(ss_tot, 1e-10)
        return {
            "a": popt[0], "b": popt[1], "c": popt[2],
            "r_squared": r2,
            "bridge_validated": r2 > 0.5 and 0.1 < popt[1] < 2.0,
        }
    except (RuntimeError, ValueError, TypeError):
        return {"a": np.nan, "b": np.nan, "c": np.nan, "r_squared": 0,
                "bridge_validated": False}


# ---------------------------------------------------------------------------
# 2) Augmented CSAD regression:  CSAD = α + γ₁|Rm| + γ₂Rm² + γ₃κ̄
#    γ₃ < 0 significantly  →  curvature carries herding information
#    beyond the standard CCK (2000) specification.
# ---------------------------------------------------------------------------
def augmented_csad_regression(csad, r_market, kappa_bar):
    """Standard CSAD (CCK) plus an additive κ̄ term.

    Returns dict with both parametric (t-test) p-values AND fitted
    coefficients.  See bootstrap_null() for a robust p-value that does
    not rely on the Gaussian/homoskedasticity assumption.
    """
    csad = np.asarray(csad, dtype=float)
    r_market = np.asarray(r_market, dtype=float)
    kappa_bar = np.asarray(kappa_bar, dtype=float)
    T = len(csad)
    X_std = np.column_stack([np.ones(T), np.abs(r_market), r_market**2])
    X_aug = np.column_stack([X_std, kappa_bar])
    try:
        b_s, _, _, _ = np.linalg.lstsq(X_std, csad, rcond=None)
        r_s = csad - X_std @ b_s
        r2_s = 1 - np.sum(r_s**2) / max(np.sum((csad - np.mean(csad)) ** 2), 1e-10)

        b_a, _, _, _ = np.linalg.lstsq(X_aug, csad, rcond=None)
        r_a = csad - X_aug @ b_a
        r2_a = 1 - np.sum(r_a**2) / max(np.sum((csad - np.mean(csad)) ** 2), 1e-10)
        mse = np.sum(r_a**2) / max(T - 4, 1)
        cov = mse * np.linalg.inv(X_aug.T @ X_aug)
        se = np.sqrt(np.diag(cov))
        t_st = b_a / np.maximum(se, 1e-10)
        pv = 2 * (1 - stats.t.cdf(np.abs(t_st), max(T - 4, 1)))
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return {
            "standard": {"r_squared": 0},
            "augmented": {"r_squared": 0, "gamma3": np.nan},
            "r_squared_improvement": 0.0,
        }
    return {
        "standard": {"gamma2": b_s[2], "r_squared": r2_s,
                     "alpha": b_s[0], "gamma1": b_s[1]},
        "augmented": {
            "alpha":  b_a[0],
            "gamma1": b_a[1],
            "gamma2": b_a[2],
            "gamma3": b_a[3],
            "standard_errors": se,
            "t_stats": t_st,
            "p_values": pv,
            "r_squared": r2_a,
            "gamma3_significant": bool(pv[3] < 0.05) if len(pv) > 3 else False,
        },
        "r_squared_improvement": r2_a - r2_s,
    }


# ---------------------------------------------------------------------------
# 3) NEW: wild-bootstrap null distribution for γ₃
#     Dang, Foulley, Lin (2017).  The wild bootstrap is robust to
#     heteroskedasticity, which is exactly what we have in CSAD data
#     (volatility clusters → residual scale varies across regimes).
# ---------------------------------------------------------------------------
def bootstrap_null(
    csad,
    r_market,
    kappa_bar,
    n_boot: int = 1000,
    seed: Optional[int] = 0,
    multiplier: str = "rademacher",
) -> Dict[str, Any]:
    """Wild-bootstrap test of H₀: γ₃ = 0 in the augmented CSAD regression.

    Protocol (Davidson & Flachaire 2008; Dang, Foulley, Lin 2017)
    -------------------------------------------------------------
      1. Fit the restricted model  ŷ_t = α + γ₁|Rm_t| + γ₂Rm²_t
         and keep the residuals  ê_t.
      2. For b = 1..n_boot:
           - Draw multipliers  w_t ∈ {-1, +1} i.i.d. Rademacher (or
             two-point Mammen).
           - Build bootstrap CSAD*_t = ŷ_t + w_t · ê_t.
           - Refit the augmented model  CSAD* = α + γ₁|Rm| + γ₂Rm² + γ₃κ̄
             and store γ̂₃*_b.
      3. Two-sided p-value:
           p = 2 · min( P(γ̂₃*_b ≥ γ̂₃),  P(γ̂₃*_b ≤ γ̂₃) )
         clipped to [1/(n_boot+1),  1].

    Parameters
    ----------
    csad, r_market, kappa_bar : 1-D arrays of equal length T.
    n_boot : number of bootstrap replications (1000 is standard).
    seed : RNG seed for reproducibility.
    multiplier : 'rademacher' (default) or 'mammen'.

    Returns
    -------
    dict with
        gamma3_hat     : point estimate of γ₃ from augmented fit
        p_boot         : bootstrap two-sided p-value
        ci95           : (low, high) 95% percentile CI of γ₃ under H₀
        null_samples   : the full (n_boot,) vector of γ̂₃*_b
        significant_at : dict[str,bool] at common α levels
        n_boot         : echo of the argument
        multiplier     : echo of the argument
    """
    csad = np.asarray(csad, dtype=float)
    r_market = np.asarray(r_market, dtype=float)
    kappa_bar = np.asarray(kappa_bar, dtype=float)

    # Drop any non-finite rows so the lstsq is clean
    finite = np.isfinite(csad) & np.isfinite(r_market) & np.isfinite(kappa_bar)
    csad, r_market, kappa_bar = csad[finite], r_market[finite], kappa_bar[finite]
    T = len(csad)
    if T < 20:
        return {
            "gamma3_hat": np.nan, "p_boot": np.nan,
            "ci95": (np.nan, np.nan), "null_samples": np.zeros(0),
            "significant_at": {"0.01": False, "0.05": False, "0.10": False},
            "n_boot": n_boot, "multiplier": multiplier,
            "error": f"T={T} < 20",
        }

    # ---- augmented fit on the real data ---------------------------------
    X_std = np.column_stack([np.ones(T), np.abs(r_market), r_market**2])
    X_aug = np.column_stack([X_std, kappa_bar])
    try:
        b_aug, _, _, _ = np.linalg.lstsq(X_aug, csad, rcond=None)
        gamma3_hat = float(b_aug[3])
    except np.linalg.LinAlgError:
        return {
            "gamma3_hat": np.nan, "p_boot": np.nan,
            "ci95": (np.nan, np.nan), "null_samples": np.zeros(0),
            "significant_at": {"0.01": False, "0.05": False, "0.10": False},
            "n_boot": n_boot, "multiplier": multiplier,
            "error": "singular design matrix",
        }

    # ---- restricted fit (standard CCK, no κ̄) --------------------------
    b_std, _, _, _ = np.linalg.lstsq(X_std, csad, rcond=None)
    y_hat = X_std @ b_std
    resid = csad - y_hat

    # Precompute the (X_aug' X_aug)^-1 X_aug' projector so each bootstrap
    # refit is one matrix multiply — keeps n_boot=1000 fast.
    try:
        XtX_inv = np.linalg.inv(X_aug.T @ X_aug)
        proj = XtX_inv @ X_aug.T           # (4, T)
    except np.linalg.LinAlgError:
        return {
            "gamma3_hat": gamma3_hat, "p_boot": np.nan,
            "ci95": (np.nan, np.nan), "null_samples": np.zeros(0),
            "significant_at": {"0.01": False, "0.05": False, "0.10": False},
            "n_boot": n_boot, "multiplier": multiplier,
            "error": "X_aug singular",
        }

    rng = np.random.default_rng(seed)

    if multiplier == "rademacher":
        # ±1 with prob ½ each.
        W = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, T))
    elif multiplier == "mammen":
        # Mammen's two-point distribution: pr1 at v1, pr2 at v2.
        phi = (1 + np.sqrt(5)) / 2
        v1, v2 = -(phi - 1), phi
        pr1 = phi / np.sqrt(5)
        draws = rng.random(size=(n_boot, T))
        W = np.where(draws < pr1, v1, v2)
    else:
        raise ValueError(f"unknown multiplier {multiplier!r}; "
                         f"use 'rademacher' or 'mammen'")

    # Bootstrap CSAD matrix: (n_boot, T)
    Y_star = y_hat[np.newaxis, :] + W * resid[np.newaxis, :]

    # γ̂₃*_b  =  (proj @ Y_star.T)[3]   →  shape (n_boot,)
    beta_star = Y_star @ proj.T                # (n_boot, 4)
    gamma3_star = beta_star[:, 3]

    # Two-sided p-value with the usual +1/+1 finite-sample correction.
    p_hi = (1 + np.sum(gamma3_star >= gamma3_hat)) / (1 + n_boot)
    p_lo = (1 + np.sum(gamma3_star <= gamma3_hat)) / (1 + n_boot)
    p_boot = 2 * min(p_hi, p_lo)
    p_boot = float(min(max(p_boot, 1.0 / (n_boot + 1)), 1.0))

    ci_low, ci_high = np.percentile(gamma3_star, [2.5, 97.5])

    return {
        "gamma3_hat": gamma3_hat,
        "p_boot": p_boot,
        "ci95": (float(ci_low), float(ci_high)),
        "null_samples": gamma3_star.astype(np.float32),
        "significant_at": {
            "0.01": bool(p_boot < 0.01),
            "0.05": bool(p_boot < 0.05),
            "0.10": bool(p_boot < 0.10),
        },
        "n_boot": int(n_boot),
        "multiplier": multiplier,
    }


# ---------------------------------------------------------------------------
# 4) Granger causality  κ̄ → CSAD
# ---------------------------------------------------------------------------
def granger_causality_test(x, y, max_lag=20):
    """Test whether x Granger-causes y.  x, y: 1-D arrays."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    T = min(len(x), len(y))
    x, y = x[:T], y[:T]
    results = {}
    for lag in [1, 5, 10]:
        if lag >= T // 3:
            continue
        Y = y[lag:]
        n = len(Y)
        X_r = np.column_stack(
            [np.ones(n)] + [y[lag - j: T - j] for j in range(1, lag + 1)]
        )
        X_u = np.column_stack(
            [X_r] + [x[lag - j: T - j] for j in range(1, lag + 1)]
        )
        try:
            b_r, *_ = np.linalg.lstsq(X_r, Y, rcond=None)
            ss_r = np.sum((Y - X_r @ b_r) ** 2)
            b_u, *_ = np.linalg.lstsq(X_u, Y, rcond=None)
            ss_u = np.sum((Y - X_u @ b_u) ** 2)
            df1 = X_u.shape[1] - X_r.shape[1]
            df2 = n - X_u.shape[1]
            F = ((ss_r - ss_u) / df1) / (ss_u / df2) if df2 > 0 and ss_u > 0 else 0
            p = 1 - stats.f.cdf(F, df1, df2)
            results[lag] = {"F": F, "p": p, "sig": p < 0.05}
        except (np.linalg.LinAlgError, ValueError, TypeError):
            results[lag] = {"F": 0, "p": 1, "sig": False}
    sig_lags = [l for l, r in results.items() if r["sig"]]
    return {"results": results, "granger_causes": len(sig_lags) > 0,
            "sig_lags": sig_lags}


# ---------------------------------------------------------------------------
# 5) Theoretical stylised form (mean-field reference)
# ---------------------------------------------------------------------------
def csad_curvature_theoretical(kappa_bar: np.ndarray, sigma_eps: float = 0.02) -> np.ndarray:
    """Theoretical bridge CSAD ≈ σ_ε √(1 − κ̄) (mean-field stylised form)."""
    kb = np.asarray(kappa_bar, dtype=float)
    return sigma_eps * np.sqrt(np.maximum(1.0 - kb, 1e-12))


# ---------------------------------------------------------------------------
# 6) Pretty-print
# ---------------------------------------------------------------------------
def print_bridge_report(
    regression: Dict[str, Any],
    granger: Dict[str, Any],
    fit: Dict[str, Any],
    bootstrap: Optional[Dict[str, Any]] = None,
) -> None:
    """Console summary for temporal + cross-sectional bridge diagnostics."""
    print("\n--- CSAD–curvature bridge report ---")
    if fit:
        print(f"  Power-law fit R² = {fit.get('r_squared', float('nan')):.4f}")
        print(f"  bridge_validated = {fit.get('bridge_validated', False)}")
    if regression:
        aug = regression.get("augmented", {})
        std = regression.get("standard", {})
        print(f"  Standard CSAD R² = {std.get('r_squared', float('nan')):.4f}")
        print(f"  Augmented R²     = {aug.get('r_squared', float('nan')):.4f}")
        print(f"  ΔR²              = {regression.get('r_squared_improvement', 0):.4f}")
        print(f"  γ₃ (parametric)  = {aug.get('gamma3', float('nan')):+.4g} "
              f"(p = {aug.get('p_values', [1, 1, 1, 1])[3]:.4f})")
        print(f"  γ₃ significant   = {aug.get('gamma3_significant', False)}")
    if bootstrap is not None:
        print(f"  γ₃ bootstrap p   = {bootstrap.get('p_boot', float('nan')):.4f} "
              f"[wild-{bootstrap.get('multiplier', '?')}, "
              f"B={bootstrap.get('n_boot', '?')}]")
        lo, hi = bootstrap.get("ci95", (np.nan, np.nan))
        print(f"  95% null CI      = [{lo:+.4g}, {hi:+.4g}]")
    if granger:
        print(
            f"  Granger (κ̄ → CSAD): {granger.get('granger_causes', False)}  "
            f"sig_lags={granger.get('sig_lags', [])}"
        )
    print("--- end report ---\n")


