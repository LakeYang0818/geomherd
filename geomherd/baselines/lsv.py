"""Lakonishok-Shleifer-Vishny (1992) herding statistic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def lsv_statistic_per_window(actions_window: np.ndarray) -> np.ndarray:
    if actions_window.ndim != 3:
        raise ValueError(f"expected (T_w, N, n_a); got shape {actions_window.shape}")
    sign_arr = np.sign(actions_window).astype(np.int8)
    cumulative = sign_arr.sum(axis=0)

    buy_label = (cumulative > 0).astype(np.float64)
    active_label = (cumulative != 0).astype(np.float64)

    n_active = active_label.sum(axis=0)
    n_buyers = buy_label.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n_active > 0, n_buyers / n_active, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return np.full(actions_window.shape[2], np.nan, dtype=np.float64)

    p_bar = float(np.nanmean(p))
    with np.errstate(divide="ignore", invalid="ignore"):
        af = np.where(
            n_active > 0,
            np.sqrt(np.clip(p_bar * (1.0 - p_bar), 0.0, None) / n_active),
            np.nan,
        )
    return np.abs(p - p_bar) - af


def lsv_trace(
    actions: np.ndarray,
    window: int = 100,
) -> np.ndarray:
    T = actions.shape[0]
    out = np.full(T, np.nan, dtype=np.float64)
    if T < window:
        return out
    for t in range(window, T + 1):
        win = actions[t - window : t]
        h = lsv_statistic_per_window(win)
        out[t - 1] = float(np.nanmean(h))
    return out


@dataclass
class LsvConfig:
    window: int = 100
    baseline_window: int = 200
    k_sigma: float = 2.0
    direction: str = "up"


def lsv_alarm(
    actions: np.ndarray,
    baseline_T: int,
    cfg: LsvConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or LsvConfig()
    if actions.ndim == 2:
        actions = actions[..., None]
    trace = lsv_trace(actions, window=cfg.window)
    T = trace.size

    if T <= cfg.window + cfg.baseline_window:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "trace": trace, "method": "lsv",
        }

    base = trace[cfg.window : cfg.window + cfg.baseline_window]
    base = base[np.isfinite(base)]
    if base.size < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "trace": trace, "method": "lsv",
        }
    mu = float(base.mean())
    sigma = float(base.std(ddof=1) + 1e-12)
    if cfg.direction == "up":
        threshold = mu + cfg.k_sigma * sigma
    else:
        threshold = mu - cfg.k_sigma * sigma

    alarm_t = -1
    for t in range(max(cfg.window, baseline_T), T):
        x = trace[t]
        if not np.isfinite(x):
            continue
        if cfg.direction == "up" and x >= threshold:
            alarm_t = int(t); break
        if cfg.direction == "down" and x <= threshold:
            alarm_t = int(t); break
        if cfg.direction == "abs" and abs(x - mu) >= cfg.k_sigma * sigma:
            alarm_t = int(t); break

    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "trace": trace,
        "method": "lsv",
    }
