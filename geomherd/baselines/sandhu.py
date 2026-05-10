"""Sandhu (2016) baseline: Forman-Ricci curvature on the correlation graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from geomherd.geometry.correlation_graph import (
    CorrelationGraphConfig,
    build_correlation_graph,
)


def augmented_forman_ricci_edge(
    G: nx.Graph,
    u: int,
    v: int,
    w_node: dict[int, float] | None = None,
) -> float:
    if not G.has_edge(u, v):
        return 0.0
    w_e = float(G[u][v].get("weight", 1.0))
    if w_e <= 0:
        return 0.0
    w_u = w_node[u] if w_node else float(G.degree(u, weight="weight"))
    w_v = w_node[v] if w_node else float(G.degree(v, weight="weight"))
    if w_u <= 0 or w_v <= 0:
        return 0.0

    term = w_u / w_e + w_v / w_e
    sum_u = 0.0
    for f in G.neighbors(u):
        if f == v:
            continue
        w_f = float(G[u][f].get("weight", 1.0))
        if w_f > 0:
            sum_u += w_u / np.sqrt(w_e * w_f)
    sum_v = 0.0
    for f in G.neighbors(v):
        if f == u:
            continue
        w_f = float(G[v][f].get("weight", 1.0))
        if w_f > 0:
            sum_v += w_v / np.sqrt(w_e * w_f)
    return float(w_e * (term - sum_u - sum_v))


def forman_ricci_mean(G: nx.Graph) -> float:
    if G.number_of_edges() == 0:
        return float("nan")
    w_node = {n: float(G.degree(n, weight="weight")) for n in G.nodes()}
    vals = [augmented_forman_ricci_edge(G, u, v, w_node) for u, v in G.edges()]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def forman_ricci_trajectory(
    prices: np.ndarray,
    snap_every: int = 50,
    cfg: CorrelationGraphConfig | None = None,
) -> dict[str, np.ndarray]:
    cfg = cfg or CorrelationGraphConfig()
    T = prices.shape[0]
    snap_times: list[int] = []
    F_bar: list[float] = []
    n_edges: list[int] = []
    for t in range(0, T, snap_every):
        G = build_correlation_graph(prices, t, cfg)
        snap_times.append(t)
        if G.number_of_edges() < 2:
            F_bar.append(float("nan"))
            n_edges.append(G.number_of_edges())
            continue
        F_bar.append(forman_ricci_mean(G))
        n_edges.append(G.number_of_edges())
    return {
        "snap_times": np.asarray(snap_times, dtype=np.int64),
        "F_bar": np.asarray(F_bar, dtype=np.float64),
        "n_edges": np.asarray(n_edges, dtype=np.int64),
    }


@dataclass
class SandhuConfig:
    corr_cfg: CorrelationGraphConfig = field(default_factory=CorrelationGraphConfig)
    snap_every: int = 50
    k_sigma: float = 3.0
    direction: str = "down"


def sandhu_alarm(
    prices: np.ndarray,
    baseline_T: int,
    cfg: SandhuConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or SandhuConfig()
    traj = forman_ricci_trajectory(prices, snap_every=cfg.snap_every, cfg=cfg.corr_cfg)
    snap_times = traj["snap_times"]
    F_bar = traj["F_bar"]

    if len(F_bar) == 0:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "traj": traj, "method": "sandhu",
        }

    base_mask = snap_times < baseline_T
    base_vals = F_bar[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "traj": traj, "method": "sandhu",
        }

    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    threshold = mu - cfg.k_sigma * sigma if cfg.direction == "down" else mu + cfg.k_sigma * sigma

    alarm_t = -1
    for i in range(len(snap_times)):
        if snap_times[i] < baseline_T:
            continue
        v = F_bar[i]
        if not np.isfinite(v):
            continue
        crossed = (cfg.direction == "down" and v <= threshold) or \
                  (cfg.direction == "up" and v >= threshold)
        if crossed:
            alarm_t = int(snap_times[i])
            break

    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "traj": traj,
        "method": "sandhu",
    }
