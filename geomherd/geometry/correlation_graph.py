"""Price correlation graph construction and discrete Ricci geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

from geomherd.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    compute_geometric_metrics,
)


@dataclass
class CorrelationGraphConfig:

    window: int = 100
    threshold: float = 0.3
    weight_fn: str = "abs"
    use_returns: bool = True


def _returns_window(
    prices: np.ndarray,
    t: int,
    window: int,
    use_returns: bool = True,
) -> np.ndarray:
    start = max(0, t - window + 1)
    if start >= t:
        return np.empty((0, prices.shape[1]))
    seg = prices[start : t + 1]
    if not use_returns:
        return seg
    seg_safe = np.maximum(seg, 1e-12)
    return np.diff(np.log(seg_safe), axis=0)


def build_correlation_graph(
    prices: np.ndarray,
    t: int,
    cfg: CorrelationGraphConfig | None = None,
) -> nx.Graph:
    cfg = cfg or CorrelationGraphConfig()
    n_assets = prices.shape[1]
    G = nx.Graph()
    G.add_nodes_from(range(n_assets))

    R = _returns_window(prices, t, cfg.window, cfg.use_returns)
    if R.shape[0] < 2:
        return G

    R_centered = R - R.mean(axis=0, keepdims=True)
    R_std = R_centered.std(axis=0, keepdims=True)
    if (R_std < 1e-12).any():
        return G
    R_norm = R_centered / (R_std + 1e-12)
    n_obs = R_norm.shape[0]
    C = (R_norm.T @ R_norm) / max(n_obs - 1, 1)
    np.clip(C, -1.0, 1.0, out=C)

    if cfg.weight_fn == "abs":
        W = np.abs(C)
    elif cfg.weight_fn == "sq":
        W = C ** 2
    elif cfg.weight_fn == "1m":
        W = 1.0 - np.abs(C)
    else:
        raise ValueError(f"Unknown weight_fn: {cfg.weight_fn!r}")

    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            include = abs(C[i, j]) > cfg.threshold if cfg.weight_fn == "1m" else W[i, j] > cfg.threshold
            if include:
                G.add_edge(i, j, weight=float(W[i, j]))

    return G


def correlation_graph_trajectory(
    prices: np.ndarray,
    snap_every: int = 10,
    cfg: CorrelationGraphConfig | None = None,
    orc: OllivierRicciCurvature | None = None,
) -> dict[str, Any]:
    cfg = cfg or CorrelationGraphConfig()
    orc = orc or OllivierRicciCurvature()

    T, n_assets = prices.shape
    snap_times: list[int] = []
    kappa_bar: list[float] = []
    kappa_var: list[float] = []
    n_edges: list[int] = []
    full_curvatures: list[dict[tuple[int, int], float]] = []

    for t in range(0, T, snap_every):
        G = build_correlation_graph(prices, t, cfg)
        if G.number_of_edges() < 2:
            snap_times.append(t)
            kappa_bar.append(np.nan)
            kappa_var.append(np.nan)
            n_edges.append(G.number_of_edges())
            full_curvatures.append({})
            continue

        metrics = compute_geometric_metrics(G, curvature_computer=orc)

        snap_times.append(t)
        kappa_bar.append(float(metrics["kappa_mean"]))
        kappa_var.append(float(metrics["kappa_var"]))
        n_edges.append(int(metrics["n_edges"]))
        full_curvatures.append(dict(metrics["full_curvatures"]))

    return {
        "snap_times": np.asarray(snap_times, dtype=np.int64),
        "kappa_bar": np.asarray(kappa_bar, dtype=np.float64),
        "kappa_var": np.asarray(kappa_var, dtype=np.float64),
        "n_edges": np.asarray(n_edges, dtype=np.int64),
        "full_curvatures": full_curvatures,
    }
