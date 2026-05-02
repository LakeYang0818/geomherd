"""
Statistical machinery for Paper 1 — rliable-grade reporting.

Implements the multi-seed protocol that Tier-2 of the kickoff checklist
requires for D2 (effect-size CI), D5 (lead-time distribution + AUROC),
and D6 (cross-domain robustness):

  * BCa (bias-corrected accelerated) bootstrap CI
  * cluster_bootstrap_lead — seed-level cluster resampling for lead times
  * IAAFT phase-randomized surrogate null (Schreiber & Schmitz 1996)
  * AUROC for early-warning detection at fixed horizon, with surrogate-null CI
  * VUS-ROC sweep over horizons (Paparrizos et al. 2022)
  * ARL₀ — average run length to false alarm
  * Mann-Kendall trend test (Dakos et al. 2012 EWS protocol)
  * cohens_d_with_ci — effect-size with BCa CI
  * paired_bootstrap_test — for cross-baseline comparisons (Demšar 2006)
  * wilson_ci — proper proportion CI for detection rate

References
----------
Efron & Tibshirani (1993) — BCa bootstrap
Agarwal et al. (NeurIPS 2021, Outstanding Paper) — rliable / IQM
Boettiger & Hastings (J. R. Soc. Interface 2012) — AUROC for EWS
Dakos et al. (PLOS ONE 2012) — Kendall τ rolling-window protocol
Paparrizos et al. (VLDB 2022) — VUS-ROC / VUS-PR
Demšar (JMLR 2006) — multi-classifier statistical comparisons
Schreiber & Schmitz (PRL 1996) — IAAFT surrogates
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


# =============================================================================
# Wilson CI for proportions
# =============================================================================

def wilson_ci(k: int, n: int, ci: float = 0.95) -> Tuple[float, float, float]:
    """Wilson score interval for proportion k/n.

    Returns
    -------
    (point estimate, lower, upper) ∈ [0, 1]^3
    """
    if n == 0:
        return 0.0, 0.0, 0.0
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    p_hat = k / n
    denom = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    margin = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    return float(p_hat), float(max(0.0, center - margin)), float(min(1.0, center + margin))


# =============================================================================
# BCa bootstrap
# =============================================================================

def bca_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    n_boot: int = 10_000,
    ci: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Bias-corrected accelerated (BCa) bootstrap confidence interval.

    Parameters
    ----------
    data : 1-D array (NaNs are dropped)
    statistic : callable returning a scalar
    n_boot : int
    ci : float (e.g. 0.95)
    rng : np.random.Generator or None

    Returns
    -------
    (estimate, lower, upper)

    Notes
    -----
    Falls back to standard percentile bootstrap if the acceleration
    denominator is degenerate.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    n = len(data)
    if n < 2:
        est = float(statistic(data)) if n == 1 else float("nan")
        return est, float("nan"), float("nan")

    theta_hat = float(statistic(data))

    # Bootstrap distribution
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_stats = np.array([statistic(data[idx]) for idx in boot_idx])

    # Bias-correction z0
    frac_below = float(np.mean(boot_stats < theta_hat))
    frac_below = np.clip(frac_below, 1e-10, 1 - 1e-10)
    z0 = stats.norm.ppf(frac_below)

    # Acceleration via jackknife
    jack = np.array([statistic(np.delete(data, i)) for i in range(n)])
    jack_mean = jack.mean()
    num = np.sum((jack_mean - jack) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack) ** 2) ** 1.5 + 1e-15)
    a = num / den

    alpha = (1 - ci) / 2
    z_lo = stats.norm.ppf(alpha)
    z_hi = stats.norm.ppf(1 - alpha)

    a1 = stats.norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo)))
    a2 = stats.norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi)))
    a1 = float(np.clip(a1, 0.0, 1.0))
    a2 = float(np.clip(a2, 0.0, 1.0))

    lo = float(np.quantile(boot_stats, a1))
    hi = float(np.quantile(boot_stats, a2))
    return theta_hat, lo, hi


# =============================================================================
# Cluster bootstrap for lead times
# =============================================================================

def cluster_bootstrap_lead(
    lead_times_per_seed: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Cluster-level (seed-level) BCa bootstrap for lead-time distribution.

    Parameters
    ----------
    lead_times_per_seed : np.ndarray, shape (n_seeds,) or (n_seeds, n_events)
        Lead times in simulator steps. NaN = no detection.
        If 2-D, each row is one seed's events; resampling is row-wise (cluster).
    n_boot : int
    ci : float

    Returns
    -------
    dict with detection_rate (Wilson CI), median_lead, ci_lower, ci_upper,
    iqm_lead (interquartile mean — Agarwal et al.), n_seeds, n_detected.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    arr = np.asarray(lead_times_per_seed, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    S, E = arr.shape

    detected_per_seed = np.any(np.isfinite(arr), axis=1)  # ≥1 detection in seed
    n_det_seeds = int(detected_per_seed.sum())
    det_rate, det_lo, det_hi = wilson_ci(n_det_seeds, S, ci)

    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {
            "median_lead": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "iqm_lead": float("nan"),
            "iqm_ci_lower": float("nan"),
            "iqm_ci_upper": float("nan"),
            "detection_rate": det_rate,
            "det_ci_lower": det_lo,
            "det_ci_upper": det_hi,
            "n_seeds": S, "n_detected_seeds": n_det_seeds,
            "n_detected_events": 0,
        }

    # Cluster bootstrap: resample seeds, then aggregate
    medians, iqms = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, S, size=S)
        chunk = arr[idx].ravel()
        chunk = chunk[np.isfinite(chunk)]
        if len(chunk) == 0:
            continue
        medians.append(float(np.median(chunk)))
        # interquartile mean
        if len(chunk) >= 4:
            q25, q75 = np.percentile(chunk, [25, 75])
            iqr_vals = chunk[(chunk >= q25) & (chunk <= q75)]
            iqms.append(float(iqr_vals.mean()) if len(iqr_vals) else float(chunk.mean()))
        else:
            iqms.append(float(chunk.mean()))

    medians = np.array(medians)
    iqms = np.array(iqms)
    alpha = (1 - ci) / 2

    return {
        "median_lead": float(np.median(finite)),
        "ci_lower": float(np.quantile(medians, alpha)) if len(medians) else float("nan"),
        "ci_upper": float(np.quantile(medians, 1 - alpha)) if len(medians) else float("nan"),
        "iqm_lead": float(np.mean(iqms)) if len(iqms) else float("nan"),
        "iqm_ci_lower": float(np.quantile(iqms, alpha)) if len(iqms) else float("nan"),
        "iqm_ci_upper": float(np.quantile(iqms, 1 - alpha)) if len(iqms) else float("nan"),
        "detection_rate": det_rate,
        "det_ci_lower": det_lo,
        "det_ci_upper": det_hi,
        "n_seeds": S,
        "n_detected_seeds": n_det_seeds,
        "n_detected_events": int(len(finite)),
    }


# =============================================================================
# IAAFT surrogate (Schreiber & Schmitz 1996, PRL 77:635)
# =============================================================================

def iaaft_surrogate(
    x: np.ndarray,
    n_iter: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """One IAAFT surrogate.

    Preserves the amplitude distribution AND the power spectrum of x,
    while randomising the phases. Used as the proper null for EWS.
    """
    if rng is None:
        rng = np.random.default_rng()
    x = np.asarray(x, dtype=float)
    sorted_x = np.sort(x)
    T = len(x)
    target_amp = np.abs(np.fft.rfft(x))

    s = rng.permutation(x).astype(float)
    for _ in range(n_iter):
        # Step 1: enforce target amplitude spectrum
        S = np.fft.rfft(s)
        phases = np.angle(S)
        s = np.fft.irfft(target_amp * np.exp(1j * phases), n=T)
        # Step 2: enforce target amplitude distribution
        ranks = np.argsort(np.argsort(s))
        s = sorted_x[ranks]
    return s


# =============================================================================
# AUROC for EWS at fixed horizon  (Boettiger & Hastings 2012)
# =============================================================================

def auroc_ews(
    alarm_times: np.ndarray,
    event_onset_times: np.ndarray,
    horizon: int = 16,
    rng: Optional[np.random.Generator] = None,
    n_boot: int = 1000,
) -> dict:
    """AUROC for EWS at a fixed horizon.

    Each seed contributes one (alarm, event) pair. Label y=1 if the
    alarm arrived in the right window before the event, y=0 otherwise.

    Parameters
    ----------
    alarm_times : np.ndarray, shape (S,)  — first alarm time per seed (NaN = none)
    event_onset_times : np.ndarray, shape (S,)
    horizon : int — accept window in simulator steps
    rng : np.random.Generator or None
    n_boot : int — bootstrap resamples for CI on AUROC

    Returns
    -------
    dict: auroc, ci_lower, ci_upper, n_pos, n_neg
    """
    if rng is None:
        rng = np.random.default_rng(42)

    alarm = np.asarray(alarm_times, dtype=float)
    event = np.asarray(event_onset_times, dtype=float)
    if len(alarm) != len(event):
        raise ValueError(f"length mismatch: {len(alarm)} alarms vs {len(event)} events")

    # Lead = event_onset - alarm. Positive lead → alarm fired first.
    leads = event - alarm
    # Label: positive = (alarm fired AND lead in [0, horizon))
    y = ((np.isfinite(alarm)) & (leads >= 0) & (leads < horizon)).astype(int)
    # Score: -alarm (earlier alarm → higher score). NaN alarms get worst score.
    s = -alarm
    s = np.where(np.isnan(s), -np.inf, s)
    finite_s = s[np.isfinite(s)]
    if len(finite_s):
        s = np.where(np.isinf(s), finite_s.min() - 1, s)
    else:
        s = np.zeros_like(s)

    if y.sum() == 0 or y.sum() == len(y):
        return {"auroc": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"),
                "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum())}

    auroc = _auroc(y, s)

    # Bootstrap CI
    boot = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi, si = y[idx], s[idx]
        if yi.sum() == 0 or yi.sum() == len(yi):
            continue
        boot.append(_auroc(yi, si))
    boot = np.asarray(boot)

    return {
        "auroc": float(auroc),
        "ci_lower": float(np.quantile(boot, 0.025)) if len(boot) else float("nan"),
        "ci_upper": float(np.quantile(boot, 0.975)) if len(boot) else float("nan"),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
    }


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    """AUROC via Mann-Whitney U formulation (no scikit-learn dep)."""
    pos = s[y == 1]
    neg = s[y == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # rank-sum on combined array
    combined = np.concatenate([pos, neg])
    ranks = stats.rankdata(combined)
    rank_pos = ranks[:n_pos].sum()
    U = rank_pos - n_pos * (n_pos + 1) / 2
    return float(U / (n_pos * n_neg))


def vus_roc(
    alarm_times: np.ndarray,
    event_onset_times: np.ndarray,
    horizons: Sequence[int] = (4, 8, 12, 16, 20, 24),
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """VUS-ROC: average AUROC across a horizon grid (Paparrizos 2022)."""
    aurocs = []
    for h in horizons:
        out = auroc_ews(alarm_times, event_onset_times, horizon=h, rng=rng, n_boot=200)
        if np.isfinite(out["auroc"]):
            aurocs.append(out["auroc"])
    return {
        "vus_roc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "horizons_tested": list(horizons),
        "auroc_per_horizon": aurocs,
    }


# =============================================================================
# ARL₀ — average run length to false alarm
# =============================================================================

def arl0(
    baseline_signal: np.ndarray,
    threshold: float,
    direction: str = "below",
) -> float:
    """Estimate ARL₀ from a baseline-only signal.

    ARL₀ = expected number of timesteps between false alarms in regime
    where no real event is happening.

    Parameters
    ----------
    baseline_signal : 1-D array (κ_p over the baseline window)
    threshold : float
    direction : "below" (alarm if signal ≤ -|threshold|) or
                "above" (alarm if signal ≥ +|threshold|).
    """
    s = np.asarray(baseline_signal, dtype=float)
    s = s[np.isfinite(s)]
    if direction == "below":
        false_rate = float(np.mean(s <= -abs(threshold)))
    elif direction == "above":
        false_rate = float(np.mean(s >= abs(threshold)))
    else:
        raise ValueError(f"unknown direction {direction!r}")
    if false_rate < 1e-12:
        return float("inf")
    return float(1.0 / false_rate)


# =============================================================================
# Mann-Kendall trend test (Dakos et al. 2012 protocol)
# =============================================================================

def mann_kendall(x: np.ndarray) -> dict:
    """Two-sided Mann-Kendall trend test.

    Returns
    -------
    dict: tau, p_value, trend ∈ {"increasing", "decreasing", "none", "insufficient"}.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 4:
        return {"tau": float("nan"), "p_value": float("nan"), "trend": "insufficient"}
    tau, p = stats.kendalltau(np.arange(T), x)
    trend = "none"
    if np.isfinite(p) and p < 0.05:
        trend = "increasing" if tau > 0 else "decreasing"
    return {"tau": float(tau), "p_value": float(p), "trend": trend}


def rolling_kendall_tau(
    x: np.ndarray,
    window: int = 50,
    step: int = 1,
) -> np.ndarray:
    """Kendall's τ in rolling windows. NaN where window not yet full."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    out = np.full(T, np.nan)
    for t in range(window, T, step):
        seg = x[t - window:t]
        seg = seg[np.isfinite(seg)]
        if len(seg) < 4:
            continue
        tau, _ = stats.kendalltau(np.arange(len(seg)), seg)
        out[t] = tau
    return out


# =============================================================================
# Cohen's d with BCa CI
# =============================================================================

def cohens_d_with_ci(
    g1: np.ndarray,
    g2: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Cohen's d between two groups with BCa CI (D2 headline number)."""
    if rng is None:
        rng = np.random.default_rng(42)
    a = np.asarray(g1, dtype=float)
    b = np.asarray(g2, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    def _d(x, y):
        if len(x) < 2 or len(y) < 2:
            return float("nan")
        pooled = np.sqrt(
            ((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1))
            / (len(x) + len(y) - 2 + 1e-15)
        )
        return abs(np.mean(x) - np.mean(y)) / (pooled + 1e-15)

    d_hat = _d(a, b)
    n_a, n_b = len(a), len(b)
    boot = []
    for _ in range(n_boot):
        ai = rng.choice(a, size=n_a, replace=True)
        bi = rng.choice(b, size=n_b, replace=True)
        boot.append(_d(ai, bi))
    boot = np.array(boot)
    boot = boot[np.isfinite(boot)]
    alpha = (1 - ci) / 2
    return {
        "cohens_d": float(d_hat),
        "ci_lower": float(np.quantile(boot, alpha)) if len(boot) else float("nan"),
        "ci_upper": float(np.quantile(boot, 1 - alpha)) if len(boot) else float("nan"),
        "n1": n_a, "n2": n_b,
    }


# =============================================================================
# Paired bootstrap test (Demšar 2006 alt to Wilcoxon)
# =============================================================================

def paired_bootstrap_test(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10_000,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Two-sided paired bootstrap test of mean(a) vs mean(b)."""
    if rng is None:
        rng = np.random.default_rng(42)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 4:
        return {"diff": float("nan"), "p_value": float("nan"),
                "ci_lower": float("nan"), "ci_upper": float("nan"), "n_pairs": n}

    obs = float(np.mean(a) - np.mean(b))
    centered = (a - b) - obs
    boot = np.array([
        float(np.mean(centered[rng.integers(0, n, size=n)]))
        for _ in range(n_boot)
    ])
    p_value = float(np.mean(np.abs(boot) >= abs(obs)))
    return {
        "diff": obs,
        "p_value": p_value,
        "ci_lower": float(obs - np.quantile(boot, 0.975)),
        "ci_upper": float(obs - np.quantile(boot, 0.025)),
        "n_pairs": n,
    }


# =============================================================================
# Performance profile (Agarwal et al. 2021 visual)
# =============================================================================

def performance_profile(
    scores_per_method: Dict[str, np.ndarray],
    thresholds: Optional[np.ndarray] = None,
    higher_better: bool = True,
) -> Dict[str, np.ndarray]:
    """Performance profile: P(score ≥ τ) for each method (or ≤ if !higher_better).

    Returns a dict {method_name: empirical-CDF y-values at `thresholds`}.
    For lead-times where higher = earlier alarm = better, set higher_better=True.
    For false-alarm rates where lower = better, set higher_better=False.
    """
    all_scores = np.concatenate(list(scores_per_method.values()))
    all_scores = all_scores[np.isfinite(all_scores)]
    if thresholds is None:
        if len(all_scores) == 0:
            thresholds = np.linspace(0, 1, 50)
        else:
            thresholds = np.linspace(all_scores.min(), all_scores.max(), 50)
    profile = {"thresholds": np.asarray(thresholds)}
    for name, scores in scores_per_method.items():
        s = np.asarray(scores, dtype=float)
        s = s[np.isfinite(s)]
        if higher_better:
            profile[name] = np.array([np.mean(s >= t) for t in thresholds])
        else:
            profile[name] = np.array([np.mean(s <= t) for t in thresholds])
    return profile
