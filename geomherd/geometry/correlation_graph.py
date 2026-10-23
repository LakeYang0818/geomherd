
"""Price-correlation graph -- the substrate the geometric baselines read.

This is deliberately the *downstream* object: it exists so Sandhu- and
Srinivasan-style comparators can be run on the same trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CorrelationGraphConfig:
    window: int = 100
    threshold: float = 0.3
    weight_fn: str = "abs"
    use_returns: bool = True


def build_correlation_graph(returns_window: np.ndarray, cfg: CorrelationGraphConfig) -> np.ndarray:
    X = np.asarray(returns_window, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] < 3 or X.shape[1] < 2:
        return np.zeros((max(X.shape[1], 1), max(X.shape[1], 1)))
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    C = np.corrcoef((X - X.mean(axis=0)) / sd, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)
    W = np.abs(C) if cfg.weight_fn == "abs" else np.clip(C, 0.0, None)
    W[W < cfg.threshold] = 0.0
    np.fill_diagonal(W, 0.0)
    return W


def correlation_graph_trajectory(returns: np.ndarray, snap_every: int,
                                 cfg: CorrelationGraphConfig) -> dict:
    R = np.asarray(returns, dtype=float)
    T = R.shape[0]
    times, graphs = [], []
    t = cfg.window
    while t <= T:
        graphs.append(build_correlation_graph(R[t - cfg.window:t], cfg))
        times.append(t)
        t += snap_every
    return {"snap_times": np.asarray(times, dtype=int), "graphs": graphs}



