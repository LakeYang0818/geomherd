"""Chang-Cheng-Khorana (2000) CSAD baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def csad_g2(returns_window: np.ndarray) -> float:
    R = returns_window
    if R.shape[0] < 5:
        return float("nan")
    Rm = R.mean(axis=1)
    csad = np.abs(R - Rm[:, None]).mean(axis=1)
    X = np.column_stack([np.ones_like(Rm), np.abs(Rm), Rm ** 2])
    if X.shape[0] < X.shape[1] + 1:
        return float("nan")
    beta, *_ = np.linalg.lstsq(X, csad, rcond=None)
    return float(beta[2])


@dataclass
class CsadCckConfig:
    window: int = 100
    snap_every: int = 50
    k_sigma: float = 3.0
    direction: str = "down"


def csad_cck_alarm(
    prices: np.ndarray,
    baseline_T: int,
    cfg: CsadCckConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or CsadCckConfig()
    T = prices.shape[0]
    rets = np.diff(np.log(np.maximum(prices, 1e-12)), axis=0)

    snap_times: list[int] = []
    g2_trace: list[float] = []
    for t in range(cfg.window, T, cfg.snap_every):
        win = rets[max(0, t - cfg.window) : t]
        if win.shape[0] < cfg.window // 2:
            snap_times.append(t)
            g2_trace.append(float("nan"))
            continue
        snap_times.append(t)
        g2_trace.append(csad_g2(win))
    snap_times_arr = np.asarray(snap_times, dtype=np.int64)
    g2_arr = np.asarray(g2_trace, dtype=np.float64)

    base_mask = snap_times_arr < baseline_T
    base_vals = g2_arr[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "trace": g2_arr, "snap_times": snap_times_arr, "method": "csad_cck",
        }

    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    threshold = mu - cfg.k_sigma * sigma if cfg.direction == "down" else mu + cfg.k_sigma * sigma

    alarm_t = -1
    for i, t in enumerate(snap_times_arr):
        if t < baseline_T or not np.isfinite(g2_arr[i]):
            continue
        crossed = (cfg.direction == "down" and g2_arr[i] <= threshold) or \
                  (cfg.direction == "up" and g2_arr[i] >= threshold)
        if crossed:
            alarm_t = int(t)
            break

    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "trace": g2_arr,
        "snap_times": snap_times_arr,
        "method": "csad_cck",
    }
