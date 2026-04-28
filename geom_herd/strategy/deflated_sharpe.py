"""
Deflated Sharpe Ratio (Bailey & López de Prado, JPM 2014)
==========================================================

Why we need this
----------------
The vanilla Sharpe ratio test assumes (a) Gaussian returns and (b) a
SINGLE strategy being evaluated.  Neither is true for GeomHerd.  We
compare a curvature-*blind* strategy against a curvature-*aware*
strategy, and we do so on multiple assets — i.e. we run N > 1 trials
and then pick the best.  Under any sensible null (both strategies
equally useless), the expected max Sharpe grows with N, and returns
are skewed and fat-tailed.  The Deflated Sharpe Ratio (DSR) corrects
both problems in closed form.

Reference
---------
Bailey, D. H., & López de Prado, M. (2014).  "The Deflated Sharpe
Ratio: Correcting for Selection Bias, Backtest Overfitting, and
Non-Normality".  Journal of Portfolio Management, 40(5), 94–107.

Used by
-------
experiments/run_strategy_comparison.py  (gate G5)
"""

from __future__ import annotations

import math
import numpy as np
from scipy import stats
from typing import Dict


# Euler–Mascheroni constant, used in the expected-max-order-statistic
# approximation.
_EULER_GAMMA = 0.5772156649015329


def sharpe_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio with zero risk-free rate.

    Parameters
    ----------
    returns : 1-D array of per-period returns (e.g. daily).
    periods_per_year : 252 for daily equities, 365 for crypto, 252*6.5*60
        for minute bars, etc.  Annualisation factor = √periods_per_year.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(r) / sd * math.sqrt(periods_per_year))


def expected_max_sharpe(n_trials: int) -> float:
    """Expected maximum of N i.i.d. standard-normal draws — the Sharpe
    null that a researcher who has tried N strategies needs to beat.

    Uses the Bailey–López de Prado (2014) eq. (8) approximation:

        E[max_N] ≈ (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))

    where γ is Euler–Mascheroni.  This is tight to ~2 decimals for
    N ≥ 2 and avoids the need to simulate.

    Parameters
    ----------
    n_trials : number of strategies / backtests that were evaluated.
        For our blind-vs-aware comparison across `k` assets, set
        n_trials = 2k (two strategies per asset).
    """
    n = int(n_trials)
    if n <= 1:
        # Single trial → no selection bias.  Returning 0 is the natural
        # limit of the formula (and avoids Φ⁻¹(0) = −∞ for N = 1).
        return 0.0
    q1 = stats.norm.ppf(1.0 - 1.0 / n)
    q2 = stats.norm.ppf(1.0 - 1.0 / (n * math.e))
    return float((1.0 - _EULER_GAMMA) * q1 + _EULER_GAMMA * q2)


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int = 1,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """Probabilistic / Deflated Sharpe ratio.

    Steps
    -----
    1. Compute observed Sharpe SR_hat.
    2. Compute SR_null = E[max SR | H₀, N trials]  (selection bias).
    3. Standardise:
           z = (SR_hat − SR_null) · √(T − 1)
               ─────────────────────────────────────────
               √(1 − γ₃ · SR_hat + (γ₄ − 1)/4 · SR_hat²)

       where γ₃ = skew(r), γ₄ = kurtosis(r) (Pearson, i.e. 3 for Normal).
       This is Bailey-LdP eq. (7); the denominator absorbs the
       non-Gaussian moments of the return distribution.
    4. DSR = Φ(z) ∈ [0, 1].

    Interpretation
    --------------
    DSR > 0.5  →  Sharpe is statistically above the selection-bias-
    adjusted null.  We use DSR > 0.95 (z > 1.645) as gate G5's
    single-sided floor — i.e. "the aware strategy's Sharpe is
    implausibly high under the null that aware ≡ blind".

    Parameters
    ----------
    returns : 1-D per-period returns.
    n_trials : number of backtests the researcher has tried.
    periods_per_year : annualisation factor (Sharpe is an annualised
        quantity in this module).

    Returns
    -------
    dict with sharpe, sharpe_null, z, dsr, t_ratio, skew, kurt_excess.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 10:
        return {
            "sharpe": 0.0, "sharpe_null": float("nan"),
            "z": float("nan"), "dsr": float("nan"),
            "skew": float("nan"), "kurt_excess": float("nan"),
            "n_obs": T, "n_trials": n_trials,
            "error": "T < 10",
        }

    sr_hat = sharpe_ratio(r, periods_per_year)
    # Convert to per-period units for the moment correction:
    sr_per = sr_hat / math.sqrt(periods_per_year)

    g3 = float(stats.skew(r))
    # scipy kurtosis() default returns EXCESS kurtosis (γ₄ − 3), which is
    # the quantity Bailey-LdP write as (γ₄ − 1) after adjustment.
    # Their denominator is  1 − γ₃·SR + (γ₄ − 1)/4 · SR²  with γ₄ = Pearson.
    k_excess = float(stats.kurtosis(r, fisher=True))
    g4_pearson = k_excess + 3.0

    # E[Z_N] — max of N unit normals — is the expected value of the MAX
    # of N i.i.d. standardised Sharpe-test statistics.  A Sharpe estimator
    # under H₀ has standard error 1/√T (for i.i.d. returns), so:
    #   E[max SR_per]_H0  =  E[Z_N] / √T
    # That's the per-period null we have to beat.
    ez_n = expected_max_sharpe(n_trials)
    sr_null_per = ez_n / math.sqrt(max(T, 1))
    sr_null = sr_null_per * math.sqrt(periods_per_year)   # annualised for display

    denom_sq = 1.0 - g3 * sr_per + ((g4_pearson - 1.0) / 4.0) * sr_per**2
    denom = math.sqrt(max(denom_sq, 1e-12))

    z = (sr_per - sr_null_per) * math.sqrt(max(T - 1, 1)) / denom
    dsr = float(stats.norm.cdf(z))

    # Also compute a vanilla t-ratio (no multiplicity correction) for
    # the per-asset diagnostic.
    t_ratio = sr_per * math.sqrt(max(T - 1, 1)) / denom

    return {
        "sharpe":      sr_hat,
        "sharpe_null": sr_null,
        "expected_max_z": float(ez_n),
        "z":           float(z),
        "dsr":         dsr,
        "t_ratio":     float(t_ratio),
        "skew":        g3,
        "kurt_excess": k_excess,
        "n_obs":       int(T),
        "n_trials":    int(n_trials),
    }


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    sr_benchmark: float = 0.0,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """PSR — companion to DSR when we have a single explicit benchmark
    instead of a trial-count correction.  Useful for sanity-checking
    "aware beats blind" directly without invoking the E[max] correction.

        PSR(SR_b) = Φ( (SR_hat − SR_b) · √(T−1) / √(denom) )

    See Bailey-LdP 2014 eq. (5).
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 10:
        return {"psr": float("nan"), "sharpe": 0.0, "n_obs": T,
                "error": "T < 10"}

    sr_hat = sharpe_ratio(r, periods_per_year)
    sr_per = sr_hat / math.sqrt(periods_per_year)
    sr_b_per = sr_benchmark / math.sqrt(periods_per_year)

    g3 = float(stats.skew(r))
    k_excess = float(stats.kurtosis(r, fisher=True))
    g4_pearson = k_excess + 3.0
    denom_sq = 1.0 - g3 * sr_per + ((g4_pearson - 1.0) / 4.0) * sr_per**2
    denom = math.sqrt(max(denom_sq, 1e-12))
    z = (sr_per - sr_b_per) * math.sqrt(max(T - 1, 1)) / denom
    return {
        "psr": float(stats.norm.cdf(z)),
        "sharpe": sr_hat,
        "sharpe_benchmark": sr_benchmark,
        "z": float(z),
        "n_obs": int(T),
    }


def summarise_dsr(dsr_result: Dict[str, float], label: str = "strategy") -> str:
    """Pretty-print a one-line DSR summary."""
    return (
        f"{label:>20s}:  SR={dsr_result['sharpe']:+.3f}   "
        f"SR_null={dsr_result.get('sharpe_null', float('nan')):+.3f}   "
        f"skew={dsr_result.get('skew', float('nan')):+.2f}   "
        f"kurt_x={dsr_result.get('kurt_excess', float('nan')):+.2f}   "
        f"DSR={dsr_result.get('dsr', float('nan')):.3f}   "
        f"(N_trials={dsr_result.get('n_trials', '?')}, T={dsr_result.get('n_obs', '?')})"
    )


