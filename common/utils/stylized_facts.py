"""
Stylized Facts Measurement & Validation
Target: Cont (2001) canonical regularities
"""

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
from typing import Dict


def _hill_estimator(data: np.ndarray, tail_fraction: float = 0.05) -> float:
    """Hill estimator for tail index α. P(X>x) ~ x^{-α}."""
    x = np.sort(data)[::-1]
    k = max(int(len(x) * tail_fraction), 10)
    k = min(k, len(x) - 1)
    if k < 5:
        return np.nan
    x_tail = x[:k]
    x_threshold = x[k]
    if x_threshold <= 0:
        return np.nan
    log_ratios = np.log(x_tail / x_threshold)
    log_ratios = log_ratios[log_ratios > 0]
    if len(log_ratios) < 5:
        return np.nan
    return len(log_ratios) / np.sum(log_ratios)


def fat_tail_exponent(returns: np.ndarray, tail_fraction: float = 0.05) -> Dict:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    result = {"kurtosis": stats.kurtosis(r, fisher=True), "skewness": stats.skew(r)}
    r_pos = r[r > 0]
    result["alpha_pos"] = _hill_estimator(r_pos, tail_fraction) if len(r_pos) > 20 else np.nan
    r_neg = -r[r < 0]
    result["alpha_neg"] = _hill_estimator(r_neg, tail_fraction) if len(r_neg) > 20 else np.nan
    r_abs = np.abs(r)
    result["alpha_abs"] = _hill_estimator(r_abs, tail_fraction) if len(r_abs) > 20 else np.nan
    return result


def volatility_clustering(returns: np.ndarray, max_lag: int = 100, measure: str = "abs") -> Dict:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    vol = np.abs(r) if measure == "abs" else r**2
    vol_c = vol - np.mean(vol)
    var = np.var(vol)
    if var < 1e-20:
        return {
            "lags": np.arange(max_lag),
            "acf": np.zeros(max_lag),
            "beta": np.nan,
            "r_squared": 0.0,
        }
    n = len(vol)
    acf = np.array(
        [
            np.mean(vol_c[: n - lag] * vol_c[lag:]) / var if lag < n - 1 else 0
            for lag in range(max_lag)
        ]
    )
    lags = np.arange(max_lag)
    valid = (lags > 0) & (acf > 0)
    if np.sum(valid) < 5:
        return {"lags": lags, "acf": acf, "beta": np.nan, "r_squared": 0.0}
    try:
        slope, _, r_val, _, _ = stats.linregress(np.log(lags[valid]), np.log(acf[valid]))
        return {"lags": lags, "acf": acf, "beta": -slope, "r_squared": r_val**2}
    except:
        return {"lags": lags, "acf": acf, "beta": np.nan, "r_squared": 0.0}


def leverage_effect(returns: np.ndarray, max_lag: int = 100) -> Dict:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    vol_sq = r**2
    r_mean, vs_mean = np.mean(r), np.mean(vol_sq)
    denom = np.std(r) * np.std(vol_sq)
    if denom < 1e-20:
        return {
            "lags": np.arange(max_lag),
            "L_tau": np.zeros(max_lag),
            "amplitude": 0.0,
            "timescale": np.nan,
            "is_leverage": False,
        }
    L_tau = np.array(
        [
            np.mean((r[: n - tau] - r_mean) * (vol_sq[tau:] - vs_mean)) / denom
            if tau < n - 1
            else 0
            for tau in range(max_lag)
        ]
    )
    lags = np.arange(max_lag)
    try:

        def exp_f(x, c, t0):
            return c * np.exp(-x / max(t0, 0.1))

        popt, _ = curve_fit(exp_f, lags[1:], L_tau[1:], p0=[L_tau[1], 20.0], maxfev=5000)
        return {
            "lags": lags,
            "L_tau": L_tau,
            "amplitude": popt[0],
            "timescale": popt[1],
            "is_leverage": popt[0] < 0,
        }
    except:
        amp = np.mean(L_tau[1:10]) if len(L_tau) > 10 else 0
        return {
            "lags": lags,
            "L_tau": L_tau,
            "amplitude": amp,
            "timescale": np.nan,
            "is_leverage": amp < 0,
        }


def return_autocorrelation(returns: np.ndarray, max_lag: int = 50) -> Dict:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    r_c = r - np.mean(r)
    var = np.var(r)
    if var < 1e-20:
        return {
            "lags": np.arange(max_lag),
            "acf": np.zeros(max_lag),
            "ljung_box_stat": 0,
            "ljung_box_pvalue": 1.0,
        }
    acf = np.array(
        [np.mean(r_c[: n - lag] * r_c[lag:]) / var if lag < n - 1 else 0 for lag in range(max_lag)]
    )
    k = min(20, max_lag)
    Q = n * (n + 2) * np.sum(acf[1:k] ** 2 / (n - np.arange(1, k)))
    p_val = 1 - stats.chi2.cdf(Q, df=k - 1)
    return {"lags": np.arange(max_lag), "acf": acf, "ljung_box_stat": Q, "ljung_box_pvalue": p_val}


def csad_measure(returns_cross_section: np.ndarray) -> Dict:
    """CSAD regression: CSAD = α + γ₁|Rm| + γ₂Rm² + ε. γ₂<0 → herding."""
    R = np.asarray(returns_cross_section, dtype=np.float64)
    T, N = R.shape
    r_m = np.mean(R, axis=1)
    csad = np.mean(np.abs(R - r_m[:, np.newaxis]), axis=1)
    X = np.column_stack([np.ones(T), np.abs(r_m), r_m**2])
    try:
        beta, _, _, _ = np.linalg.lstsq(X, csad, rcond=None)
        resid = csad - X @ beta
        mse = np.sum(resid**2) / max(T - 3, 1)
        cov = mse * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        t_stat = beta[2] / se[2] if se[2] > 0 else 0
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), T - 3))
    except:
        beta = [np.nan] * 3
        p_val = 1.0
    return {
        "csad": csad,
        "r_market": r_m,
        "alpha": beta[0],
        "gamma1": beta[1],
        "gamma2": beta[2],
        "gamma2_pvalue": p_val,
        "herding_detected": beta[2] < 0 and p_val < 0.05,
    }


def compute_all_stylized_facts(returns, prices=None) -> Dict:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    return {
        "fat_tails": fat_tail_exponent(r),
        "vol_clustering_abs": volatility_clustering(r, measure="abs"),
        "vol_clustering_sq": volatility_clustering(r, measure="sq"),
        "leverage": leverage_effect(r),
        "return_acf": return_autocorrelation(r),
        "basic": {
            "mean": np.mean(r),
            "std": np.std(r),
            "kurtosis": stats.kurtosis(r, fisher=True),
            "skewness": stats.skew(r),
            "n_obs": len(r),
        },
    }


def stylized_facts_fidelity(facts, targets=None):
    if targets is None:
        targets = {"alpha_abs": 3.0, "vol_beta": 0.3, "leverage_amplitude": -0.3, "kurtosis": 10.0}
    dists = []
    a = facts.get("fat_tails", {}).get("alpha_pos", np.nan)
    if np.isfinite(a):
        dists.append(min(abs(a - targets["alpha_abs"]) / targets["alpha_abs"], 2))
    b = facts.get("vol_clustering_abs", {}).get("beta", np.nan)
    if np.isfinite(b):
        dists.append(min(abs(b - targets["vol_beta"]) / max(targets["vol_beta"], 0.01), 2))
    k = facts.get("basic", {}).get("kurtosis", np.nan)
    if np.isfinite(k):
        dists.append(min(abs(k - targets["kurtosis"]) / max(targets["kurtosis"], 1), 2))
    return max(0, 1 - np.mean(dists)) if dists else 0.0


def print_stylized_facts_report(facts, label="Simulation"):
    print(f"\n{'=' * 60}")
    print(f"  STYLIZED FACTS: {label}")
    print(f"{'=' * 60}")
    b = facts.get("basic", {})
    print(
        f"  N={b.get('n_obs', '?')}  std={b.get('std', 0):.5f}  "
        f"kurtosis={b.get('kurtosis', 0):.1f}  skew={b.get('skewness', 0):.3f}"
    )
    ft = facts.get("fat_tails", {})
    print(
        f"  Fat tails: α+={ft.get('alpha_pos', float('nan')):.2f}  "
        f"α-={ft.get('alpha_neg', float('nan')):.2f}  (target ≈ 3.0)"
    )
    vc = facts.get("vol_clustering_abs", {})
    print(f"  Vol clustering: β={vc.get('beta', float('nan')):.3f}  (target 0.2-0.4)")
    lv = facts.get("leverage", {})
    print(
        f"  Leverage: amp={lv.get('amplitude', 0):.4f}  "
        f"τ={lv.get('timescale', float('nan')):.1f}  "
        f"{'LEVERAGE' if lv.get('is_leverage') else 'no leverage'}"
    )
    ra = facts.get("return_acf", {})
    no_acf = ra.get("ljung_box_pvalue", 0) > 0.05
    print(f"  Return ACF absent: {no_acf}")
    print(f"{'=' * 60}")


