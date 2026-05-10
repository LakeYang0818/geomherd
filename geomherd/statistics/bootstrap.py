"""Bootstrap confidence intervals and paired-difference tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def wilson_ci(k: int, n: int, ci: float = 0.95) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    p_hat = k / n
    denom = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    margin = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    return float(p_hat), float(max(0.0, center - margin)), float(min(1.0, center + margin))


def bca_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    n_boot: int = 10_000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    rng = rng or np.random.default_rng(42)
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    n = len(data)
    if n < 2:
        est = float(statistic(data)) if n == 1 else float("nan")
        return est, float("nan"), float("nan")

    theta_hat = float(statistic(data))

    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_stats = np.array([float(statistic(data[idx])) for idx in boot_idx])

    frac_below = float(np.mean(boot_stats < theta_hat))
    frac_below = float(np.clip(frac_below, 1e-10, 1 - 1e-10))
    z0 = stats.norm.ppf(frac_below)

    jack = np.array([float(statistic(np.delete(data, i))) for i in range(n)])
    jack_mean = jack.mean()
    num = float(np.sum((jack_mean - jack) ** 3))
    den = 6.0 * (float(np.sum((jack_mean - jack) ** 2)) ** 1.5 + 1e-15)
    a = num / den

    alpha = (1 - ci) / 2
    z_lo = stats.norm.ppf(alpha)
    z_hi = stats.norm.ppf(1 - alpha)

    a1 = float(stats.norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo))))
    a2 = float(stats.norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi))))
    a1 = float(np.clip(a1, 0.0, 1.0))
    a2 = float(np.clip(a2, 0.0, 1.0))

    lo = float(np.quantile(boot_stats, a1))
    hi = float(np.quantile(boot_stats, a2))
    return theta_hat, lo, hi


def cluster_bootstrap_lead(
    lead_times_per_seed: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    rng = rng or np.random.default_rng(42)
    arr = np.asarray(lead_times_per_seed, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    S, _ = arr.shape

    detected_per_seed = np.any(np.isfinite(arr), axis=1)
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
            "n_seeds": S,
            "n_detected_seeds": n_det_seeds,
            "n_detected_events": 0,
        }

    medians: list[float] = []
    iqms: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, S, size=S)
        chunk = arr[idx].ravel()
        chunk = chunk[np.isfinite(chunk)]
        if len(chunk) == 0:
            continue
        medians.append(float(np.median(chunk)))
        if len(chunk) >= 4:
            q25, q75 = np.percentile(chunk, [25, 75])
            mid = chunk[(chunk >= q25) & (chunk <= q75)]
            iqms.append(float(mid.mean()) if len(mid) else float(chunk.mean()))
        else:
            iqms.append(float(chunk.mean()))

    medians_arr = np.asarray(medians) if medians else np.array([])
    iqms_arr = np.asarray(iqms) if iqms else np.array([])
    alpha = (1 - ci) / 2
    return {
        "median_lead": float(np.median(finite)),
        "ci_lower": float(np.quantile(medians_arr, alpha)) if medians_arr.size else float("nan"),
        "ci_upper": float(np.quantile(medians_arr, 1 - alpha)) if medians_arr.size else float("nan"),
        "iqm_lead": float(np.mean(iqms_arr)) if iqms_arr.size else float("nan"),
        "iqm_ci_lower": float(np.quantile(iqms_arr, alpha)) if iqms_arr.size else float("nan"),
        "iqm_ci_upper": float(np.quantile(iqms_arr, 1 - alpha)) if iqms_arr.size else float("nan"),
        "detection_rate": det_rate,
        "det_ci_lower": det_lo,
        "det_ci_upper": det_hi,
        "n_seeds": S,
        "n_detected_seeds": n_det_seeds,
        "n_detected_events": int(len(finite)),
    }


def paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    rng = rng or np.random.default_rng(42)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 4:
        return {
            "diff": float("nan"), "p_value": float("nan"),
            "ci_lower": float("nan"), "ci_upper": float("nan"),
            "n_pairs": int(n),
        }

    diffs = a - b
    obs = float(statistic(diffs))
    centered = diffs - obs

    boot = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[k] = float(statistic(centered[idx]))

    p_value = float(np.mean(np.abs(boot) >= abs(obs)))
    return {
        "diff": obs,
        "p_value": p_value,
        "ci_lower": float(obs - np.quantile(boot, 0.975)),
        "ci_upper": float(obs - np.quantile(boot, 0.025)),
        "n_pairs": int(n),
    }


def paired_bootstrap_median_diff(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10_000,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    return paired_bootstrap_diff(a, b, statistic=np.median, n_boot=n_boot, rng=rng)
