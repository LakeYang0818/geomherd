"""Sandhu 2016 baseline: Forman-Ricci curvature on the correlation graph as a fragility/EWS indicator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from GeomHerd.common.geometry.correlation_graph import (
    CorrelationGraphConfig,
    build_correlation_graph,
)


def augmented_forman_ricci_edge(G: nx.Graph, u, v, w_node: Dict = None) -> float:
    """Augmented Forman-Ricci curvature of edge (u, v).

    Parameters
    ----------
    G : nx.Graph (weighted via 'weight' edge attribute)
    u, v : nodes
    w_node : optional dict {node: weight}; if None, use degree.

    Returns
    -------
    float — Forman-Ricci curvature of the edge.
    """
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
    """Graph-mean Forman-Ricci curvature."""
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
    cfg: Optional[CorrelationGraphConfig] = None,
) -> Dict[str, np.ndarray]:
    """Compute graph-mean Forman-Ricci curvature over time on the
    rolling-window correlation graph."""
    cfg = cfg or CorrelationGraphConfig()
    T = prices.shape[0]
    snap_times: List[int] = []
    F_bar: List[float] = []
    n_edges: List[int] = []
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
        "snap_times": np.asarray(snap_times),
        "F_bar": np.asarray(F_bar),
        "n_edges": np.asarray(n_edges),
    }


@dataclass
class Sandhu2016Config:
    corr_cfg: CorrelationGraphConfig = None
    snap_every: int = 50
    k_sigma: float = 3.0
    direction: str = "down"

    def __post_init__(self):
        if self.corr_cfg is None:
            self.corr_cfg = CorrelationGraphConfig()


def sandhu2016_alarm(
    prices: np.ndarray,
    baseline_T: int,
    cfg: Optional[Sandhu2016Config] = None,
) -> Dict:
    """Trigger alarm when F_bar deviates k_sigma from baseline mean.

    Sandhu's 2016 paper observes Ricci curvature DROPS during fragility
    (intuition: market becomes less robustly connected). We default to
    direction="down" but expose direction="up" for completeness.

    Returns
    -------
    dict:
        alarm_t        : int simulator-step alarm time (-1 if no alarm)
        baseline_mean  : float
        baseline_std   : float
        threshold      : float
        traj           : forman_ricci_trajectory output
        method         : "sandhu2016"
    """
    cfg = cfg or Sandhu2016Config()
    traj = forman_ricci_trajectory(prices, snap_every=cfg.snap_every, cfg=cfg.corr_cfg)
    snap_times = traj["snap_times"]
    F_bar = traj["F_bar"]

    if len(F_bar) == 0:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "traj": traj, "method": "sandhu2016",
        }

    base_mask = snap_times < baseline_T
    base_vals = F_bar[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "traj": traj, "method": "sandhu2016",
        }

    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    if cfg.direction == "down":
        threshold = mu - cfg.k_sigma * sigma
    else:
        threshold = mu + cfg.k_sigma * sigma

    alarm_t = -1
    for i in range(len(snap_times)):
        if snap_times[i] < baseline_T:
            continue
        v = F_bar[i]
        if not np.isfinite(v):
            continue
        if (cfg.direction == "down" and v <= threshold) or \
           (cfg.direction == "up" and v >= threshold):
            alarm_t = int(snap_times[i])
            break

    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "traj": traj,
        "method": "sandhu2016",
    }


def _self_test() -> None:
    """Smoke test."""
    print("[sandhu2016] self-test")
    np.random.seed(1)
    T, n = 600, 6
    half = T // 2
    base = np.random.randn(T, n) * 0.01
    factor = np.random.randn(T, 1) * 0.02
    prices = np.cumprod(1.0 + base, axis=0) * 100.0
    prices[half:] = np.cumprod(1.0 + base[half:] + factor[half:], axis=0) * prices[half - 1]

    res = sandhu2016_alarm(prices, baseline_T=half)
    print(f"   baseline_mean = {res['baseline_mean']:.4f}")
    print(f"   baseline_std  = {res['baseline_std']:.4f}")
    print(f"   threshold     = {res['threshold']:.4f}")
    print(f"   alarm_t       = {res['alarm_t']}")
    print("[sandhu2016] self-test OK")


if __name__ == "__main__":
    _self_test()
