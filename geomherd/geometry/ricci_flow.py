"""Discrete Ricci flow and tau_sing first-passage detector."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

from geomherd.geometry.agent_graph import (
    AgentGraphConfig,
    agent_graph_trajectory,
)
from geomherd.geometry.correlation_graph import (
    CorrelationGraphConfig,
    correlation_graph_trajectory,
)
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature


@dataclass
class RicciFlowConfig:

    epsilon: float = 0.1
    max_iter: int = 200
    pinch_threshold: float = -10.0
    eta: float = 0.05


@dataclass
class PinchConfig:

    eta: float = 0.05
    kappa_plus_quantile: float = 0.67
    kappa_minus_quantile: float = 0.33
    baseline_pct: float = 99.0
    baseline_window: int = 50
    ewma_lambda: float = 0.10
    ewma_k_sigma: float = 3.0


class RicciFlow:

    def __init__(
        self,
        cfg: RicciFlowConfig | None = None,
        orc: OllivierRicciCurvature | None = None,
    ):
        self.cfg = cfg or RicciFlowConfig()
        self.orc = orc or OllivierRicciCurvature()

    def step(self, G: nx.Graph) -> nx.Graph:
        if G.number_of_edges() == 0:
            return G.copy()
        kappa = self.orc.compute(G)
        H = G.copy()
        eps = self.cfg.epsilon
        for u, v in G.edges():
            k = kappa.get((u, v), 0.0)
            w_old = float(G[u][v].get("weight", 1.0))
            w_new = w_old * (1.0 - eps * k)
            if w_new < 1e-12:
                w_new = 1e-12
            H[u][v]["weight"] = float(w_new)
        return H

    def run_until_pinch(self, G: nx.Graph) -> tuple[int, float]:
        H = G.copy()
        for it in range(self.cfg.max_iter):
            kappa = self.orc.compute(H)
            if not kappa:
                return it, float("inf")
            kmin = min(kappa.values())
            if kmin < self.cfg.pinch_threshold:
                return it, float(kmin)
            H = self.step(H)
        return self.cfg.max_iter, float(kmin)


def _canonical_curvature_dict(
    kappa: dict[tuple[Hashable, Hashable], float],
) -> dict[tuple[Hashable, Hashable], float]:
    canon: dict[tuple[Hashable, Hashable], float] = {}
    for (u, v), k in kappa.items():
        key = (u, v) if u <= v else (v, u)
        canon[key] = k
    return canon


def detect_pinch_points(
    G: nx.Graph,
    kappa: dict[tuple[Hashable, Hashable], float],
    cfg: PinchConfig | None = None,
) -> tuple[list[tuple[Hashable, Hashable]], float]:
    cfg = cfg or PinchConfig()
    if not kappa:
        return [], float("inf")

    canon = _canonical_curvature_dict(kappa)
    vals = np.fromiter(canon.values(), dtype=float)
    if len(vals) < 2:
        return [], float("inf")

    kappa_minus = float(np.quantile(vals, cfg.kappa_minus_quantile))
    kappa_plus = float(np.quantile(vals, cfg.kappa_plus_quantile))

    pos_edges = [e for e, k in canon.items() if k >= kappa_plus]
    pos_subgraph = G.edge_subgraph(pos_edges).copy() if pos_edges else nx.Graph()
    if not pos_edges:
        pos_subgraph.add_nodes_from(G.nodes())

    comp_sizes: dict[Hashable, int] = {}
    for comp in nx.connected_components(pos_subgraph):
        sz = len(comp)
        for v in comp:
            comp_sizes[v] = sz
    for v in G.nodes():
        if v not in comp_sizes:
            comp_sizes[v] = max(1, G.degree(v))

    N = G.number_of_nodes()
    min_comp_size = max(2, int(cfg.eta * N))

    pinch_edges: list[tuple[Hashable, Hashable]] = []
    for (u, v), k in canon.items():
        if k > kappa_minus:
            continue
        if comp_sizes.get(u, 0) < min_comp_size or comp_sizes.get(v, 0) < min_comp_size:
            continue
        if pos_subgraph.has_node(u) and pos_subgraph.has_node(v):
            if not nx.has_path(pos_subgraph, u, v):
                pinch_edges.append((u, v))
        else:
            pinch_edges.append((u, v))

    if not pinch_edges:
        return [], float("inf")
    kappa_p = min(canon[e] for e in pinch_edges)
    return pinch_edges, float(kappa_p)


class TauSingDetector:

    def __init__(self, cfg: PinchConfig | None = None):
        self.cfg = cfg or PinchConfig()
        self._baseline_kp: list[float] = []
        self._kappa_star: float | None = None
        self._ewma_mean: float | None = None
        self._ewma_std: float | None = None
        self._ewma: float | None = None
        self._calibrated = False
        self.tau_sing: int | None = None

    def update_baseline(self, kappa_p: float) -> None:
        if np.isfinite(kappa_p):
            self._baseline_kp.append(float(kappa_p))

    def calibrate(self) -> float:
        if not self._baseline_kp:
            raise RuntimeError("No baseline data; call update_baseline() first.")
        arr = np.asarray(self._baseline_kp, dtype=float)
        self._kappa_star = float(np.percentile(np.abs(arr), self.cfg.baseline_pct))
        self._ewma_mean = float(arr.mean())
        self._ewma_std = float(arr.std(ddof=1) + 1e-12) if len(arr) >= 2 else 1e-12
        self._ewma = self._ewma_mean
        self._calibrated = True
        return self._kappa_star

    def step(self, kappa_p: float, t: int) -> int | None:
        if not self._calibrated:
            raise RuntimeError("Call calibrate() before step().")
        if self.tau_sing is not None:
            return self.tau_sing
        if not np.isfinite(kappa_p):
            return None
        assert self._kappa_star is not None
        assert self._ewma is not None
        assert self._ewma_mean is not None
        assert self._ewma_std is not None

        direct_alarm = kappa_p <= -self._kappa_star

        lam = self.cfg.ewma_lambda
        self._ewma = lam * kappa_p + (1 - lam) * self._ewma
        n_eff = max(1, t + 1)
        var_factor = lam / (2 - lam) * (1.0 - (1.0 - lam) ** (2 * n_eff))
        lower = self._ewma_mean - self.cfg.ewma_k_sigma * self._ewma_std * np.sqrt(var_factor)
        ewma_alarm = self._ewma <= lower

        if direct_alarm or ewma_alarm:
            self.tau_sing = int(t)
            return int(t)
        return None

    @property
    def kappa_star(self) -> float | None:
        return self._kappa_star


def _kappa_p_from_curvatures(
    G: nx.Graph,
    full_curvatures: dict[tuple[Hashable, Hashable], float],
    pinch_cfg: PinchConfig,
) -> float:
    _, kp = detect_pinch_points(G, full_curvatures, pinch_cfg)
    return float(kp)


def tau_sing_agent_graph(
    actions: np.ndarray,
    baseline_T: int,
    snap_every: int = 50,
    cfg: AgentGraphConfig | None = None,
    pinch_cfg: PinchConfig | None = None,
    holdings: np.ndarray | None = None,
    social_adj: np.ndarray | None = None,
) -> dict[str, Any]:
    pinch_cfg = pinch_cfg or PinchConfig()
    traj = agent_graph_trajectory(
        actions, snap_every=snap_every, cfg=cfg,
        holdings=holdings, social_adj=social_adj,
    )

    snap_times = traj["snap_times"]
    full_curvatures = traj["full_curvatures"]
    if len(snap_times) == 0:
        return {
            "traj": traj, "alarm_t": -1, "alarm_idx": -1,
            "kappa_star": float("nan"), "baseline_snaps": 0,
        }

    kappa_p = np.full(len(snap_times), np.inf, dtype=np.float64)
    for i, t in enumerate(snap_times):
        kdict = full_curvatures[i]
        if not kdict:
            continue
        from geomherd.geometry.agent_graph import build_agent_graph
        G = build_agent_graph(actions, int(t), cfg, holdings=holdings, social_adj=social_adj)
        kappa_p[i] = _kappa_p_from_curvatures(G, kdict, pinch_cfg)

    baseline_snaps = max(2, int(np.sum(snap_times < baseline_T)))

    det = TauSingDetector(pinch_cfg)
    for i in range(min(baseline_snaps, len(kappa_p))):
        det.update_baseline(kappa_p[i])
    try:
        kappa_star = det.calibrate()
    except RuntimeError:
        return {
            "traj": traj, "alarm_t": -1, "alarm_idx": -1,
            "kappa_star": float("nan"), "baseline_snaps": baseline_snaps,
        }

    alarm_t = -1
    alarm_idx = -1
    for i in range(baseline_snaps, len(kappa_p)):
        alarm = det.step(kappa_p[i], int(snap_times[i]))
        if alarm is not None:
            alarm_t = int(snap_times[i])
            alarm_idx = i
            break

    return {
        "traj": traj,
        "alarm_t": alarm_t,
        "alarm_idx": alarm_idx,
        "kappa_star": float(kappa_star),
        "baseline_snaps": baseline_snaps,
        "kappa_p": kappa_p,
    }


def tau_sing_correlation_graph(
    prices: np.ndarray,
    baseline_T: int,
    snap_every: int = 10,
    cfg: CorrelationGraphConfig | None = None,
    pinch_cfg: PinchConfig | None = None,
) -> dict[str, Any]:
    pinch_cfg = pinch_cfg or PinchConfig()
    traj = correlation_graph_trajectory(prices, snap_every=snap_every, cfg=cfg)

    snap_times = traj["snap_times"]
    full_curvatures = traj["full_curvatures"]
    if len(snap_times) == 0:
        return {
            "traj": traj, "alarm_t": -1, "alarm_idx": -1,
            "kappa_star": float("nan"), "baseline_snaps": 0,
        }

    kappa_p = np.full(len(snap_times), np.inf, dtype=np.float64)
    for i, t in enumerate(snap_times):
        kdict = full_curvatures[i]
        if not kdict:
            continue
        G = build_correlation_graph(prices, int(t), cfg)
        kappa_p[i] = _kappa_p_from_curvatures(G, kdict, pinch_cfg)

    baseline_snaps = max(2, int(np.sum(snap_times < baseline_T)))

    det = TauSingDetector(pinch_cfg)
    for i in range(min(baseline_snaps, len(kappa_p))):
        det.update_baseline(kappa_p[i])
    try:
        kappa_star = det.calibrate()
    except RuntimeError:
        return {
            "traj": traj, "alarm_t": -1, "alarm_idx": -1,
            "kappa_star": float("nan"), "baseline_snaps": baseline_snaps,
        }

    alarm_t = -1
    alarm_idx = -1
    for i in range(baseline_snaps, len(kappa_p)):
        alarm = det.step(kappa_p[i], int(snap_times[i]))
        if alarm is not None:
            alarm_t = int(snap_times[i])
            alarm_idx = i
            break

    return {
        "traj": traj,
        "alarm_t": alarm_t,
        "alarm_idx": alarm_idx,
        "kappa_star": float(kappa_star),
        "baseline_snaps": baseline_snaps,
        "kappa_p": kappa_p,
    }


from geomherd.geometry.correlation_graph import build_correlation_graph
