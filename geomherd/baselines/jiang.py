"""Jiang-Zhao-Zhang-Luo (2023) systemic-risk detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _cross_excitation_matrix(actions_window: np.ndarray) -> np.ndarray:
    if actions_window.ndim == 3:
        actions_window = actions_window.sum(axis=2)
    if actions_window.ndim != 2:
        raise ValueError(f"expected (T_w, N); got shape {actions_window.shape}")
    mu = actions_window.mean(axis=0, keepdims=True)
    sd = actions_window.std(axis=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    z = (actions_window - mu) / sd
    n = z.shape[0]
    C = (z.T @ z) / n
    np.fill_diagonal(C, 0.0)
    return C


def _orc_mean_dense(W: np.ndarray, threshold: float = 0.3, alpha: float = 0.5) -> float:
    A = np.where(np.abs(W) > threshold, np.abs(W), 0.0)
    deg = A.sum(axis=1, keepdims=True)
    deg[deg < 1e-12] = 1.0
    P = A / deg

    n = A.shape[0]
    edges = np.argwhere(np.triu(A > 0, k=1))
    if edges.size == 0:
        return float("nan")

    mu = (1 - alpha) * P + alpha * np.eye(n)
    curvatures = np.empty(edges.shape[0], dtype=np.float64)
    for k, (i, j) in enumerate(edges):
        l1 = float(np.sum(np.abs(mu[i] - mu[j])))
        curvatures[k] = 1.0 - 0.5 * l1
    return float(np.mean(curvatures))


def jiang_trace(
    actions: np.ndarray,
    window: int = 100,
    stride: int = 5,
    threshold: float = 0.3,
    alpha_lazy: float = 0.5,
) -> np.ndarray:
    T = actions.shape[0]
    out = np.full(T, np.nan, dtype=np.float64)
    if T < window:
        return out

    last = float("nan")
    for t in range(window, T + 1, stride):
        win = actions[t - window : t]
        W = _cross_excitation_matrix(win)
        kappa_mean = _orc_mean_dense(W, threshold=threshold, alpha=alpha_lazy)
        last = kappa_mean
        end = min(T, t + stride)
        out[t - 1 : end] = last
    return out


@dataclass
class JiangConfig:
    window: int = 100
    stride: int = 5
    threshold: float = 0.3
    alpha_lazy: float = 0.5
    baseline_window: int = 200
    k_sigma: float = 2.0
    direction: str = "down"


def jiang_alarm(
    actions: np.ndarray,
    baseline_T: int,
    cfg: JiangConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or JiangConfig()
    trace = jiang_trace(
        actions, window=cfg.window, stride=cfg.stride,
        threshold=cfg.threshold, alpha_lazy=cfg.alpha_lazy,
    )
    T = trace.size
    if T <= cfg.window + cfg.baseline_window:
        return {
            "alarm_t": -1, "trace": trace, "method": "jiang",
        }

    alarm_t = -1
    for t in range(max(cfg.window + cfg.baseline_window, baseline_T), T):
        base_lo = max(cfg.window, t - cfg.baseline_window)
        base = trace[base_lo:t]
        base = base[np.isfinite(base)]
        if base.size < cfg.baseline_window // 2:
            continue
        mu = float(np.mean(base))
        sd = float(np.std(base))
        if sd < 1e-12 or not np.isfinite(trace[t]):
            continue
        z = (trace[t] - mu) / sd
        crossed = (cfg.direction == "down" and z <= -cfg.k_sigma) or \
                  (cfg.direction == "up" and z >= cfg.k_sigma)
        if crossed:
            alarm_t = int(t); break
    return {
        "alarm_t": alarm_t,
        "trace": trace,
        "method": "jiang",
    }
