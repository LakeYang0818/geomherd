"""Agent interaction graph with explicit five-axis design space."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from geomherd.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    compute_geometric_metrics,
)


@dataclass
class AgentGraphConfig:

    edge_semantic: str = "action_corr"
    edge_weight: str = "binary"
    window: int = 100
    sparsification: str = "threshold"
    threshold: float = 0.5
    knn_k: int = 20
    top_pct: float = 0.10
    action_alphabet: list[int] | None = field(default=None)


def _action_corr_binary(actions_window: np.ndarray) -> np.ndarray:
    Tw, N = actions_window.shape
    if Tw == 0:
        return np.zeros((N, N))
    agree = (actions_window[:, :, None] == actions_window[:, None, :]).astype(np.float32)
    W = agree.mean(axis=0)
    np.fill_diagonal(W, 0.0)
    return W


def _action_corr_cosine(
    actions_window: np.ndarray,
    alphabet: list[int] | None = None,
) -> np.ndarray:
    Tw, N = actions_window.shape
    if Tw == 0:
        return np.zeros((N, N))
    if alphabet is None:
        vals = np.unique(actions_window)
        alphabet_arr = vals
    else:
        alphabet_arr = np.asarray(alphabet)
    K = len(alphabet_arr)
    lift = np.zeros((Tw, N, K), dtype=np.float32)
    for k, v in enumerate(alphabet_arr):
        lift[..., k] = (actions_window == v).astype(np.float32)
    feats = lift.transpose(1, 0, 2).reshape(N, Tw * K)
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    feats_n = feats / norms
    W = feats_n @ feats_n.T
    np.fill_diagonal(W, 0.0)
    return W


def _holdings_overlap(holdings_window: np.ndarray) -> np.ndarray:
    H = holdings_window.mean(axis=0)
    norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-12
    Hn = H / norms
    W = Hn @ Hn.T
    np.fill_diagonal(W, 0.0)
    return W


def _sparsify(W: np.ndarray, cfg: AgentGraphConfig) -> np.ndarray:
    Wsp = W.copy()
    if cfg.sparsification == "threshold":
        Wsp[Wsp <= cfg.threshold] = 0.0
    elif cfg.sparsification == "knn":
        N = Wsp.shape[0]
        k = min(cfg.knn_k, N - 1)
        if k <= 0:
            np.fill_diagonal(Wsp, 0.0)
            return np.zeros_like(Wsp)
        keep = np.zeros_like(Wsp, dtype=bool)
        for i in range(N):
            row = Wsp[i].copy()
            row[i] = -np.inf
            top_idx = np.argpartition(-row, k)[:k]
            keep[i, top_idx] = True
        keep = keep | keep.T
        Wsp = np.where(keep, Wsp, 0.0)
    elif cfg.sparsification == "top_percentile":
        N = Wsp.shape[0]
        iu, ju = np.triu_indices(N, k=1)
        vals = Wsp[iu, ju]
        if len(vals) == 0:
            return Wsp
        cutoff = np.quantile(vals, 1.0 - cfg.top_pct)
        mask = Wsp >= cutoff
        np.fill_diagonal(mask, False)
        Wsp = np.where(mask, Wsp, 0.0)
    else:
        raise ValueError(f"Unknown sparsification: {cfg.sparsification!r}")
    np.fill_diagonal(Wsp, 0.0)
    return Wsp


def build_agent_graph(
    actions: np.ndarray,
    t: int,
    cfg: AgentGraphConfig | None = None,
    holdings: np.ndarray | None = None,
    social_adj: np.ndarray | None = None,
) -> nx.Graph:
    cfg = cfg or AgentGraphConfig()
    T, N = actions.shape
    start = max(0, t - cfg.window + 1)
    end = t + 1
    if start >= end:
        G = nx.Graph()
        G.add_nodes_from(range(N))
        return G

    aw = actions[start:end]

    if cfg.edge_semantic == "action_corr":
        if cfg.edge_weight == "binary":
            W = _action_corr_binary(aw)
        elif cfg.edge_weight == "cosine":
            W = _action_corr_cosine(aw, cfg.action_alphabet)
        else:
            raise ValueError(f"Unknown edge_weight: {cfg.edge_weight!r}")

    elif cfg.edge_semantic == "holdings_overlap":
        if holdings is None:
            raise ValueError(
                "holdings input required for edge_semantic='holdings_overlap'"
            )
        hw = holdings[start:end]
        W = _holdings_overlap(hw)

    elif cfg.edge_semantic == "action_corr+social":
        if social_adj is None:
            raise ValueError(
                "social_adj input required for edge_semantic='action_corr+social'"
            )
        if cfg.edge_weight == "binary":
            W_act = _action_corr_binary(aw)
        else:
            W_act = _action_corr_cosine(aw, cfg.action_alphabet)
        W = W_act * social_adj.astype(np.float32)

    else:
        raise ValueError(f"Unknown edge_semantic: {cfg.edge_semantic!r}")

    W = _sparsify(W, cfg)

    G = nx.Graph()
    G.add_nodes_from(range(N))
    iu, ju = np.where(np.triu(W, k=1) > 0)
    for i, j in zip(iu, ju, strict=True):
        G.add_edge(int(i), int(j), weight=float(W[i, j]))

    return G


def agent_graph_trajectory(
    actions: np.ndarray,
    snap_every: int = 50,
    cfg: AgentGraphConfig | None = None,
    orc: OllivierRicciCurvature | None = None,
    holdings: np.ndarray | None = None,
    social_adj: np.ndarray | None = None,
    kappa_pos_threshold: float = 0.0,
) -> dict[str, Any]:
    cfg = cfg or AgentGraphConfig()
    orc = orc or OllivierRicciCurvature()

    T, N = actions.shape
    snap_times: list[int] = []
    kappa_bar: list[float] = []
    kappa_pos_mean: list[float] = []
    kappa_var: list[float] = []
    n_edges: list[int] = []
    full_curvatures: list[dict[tuple[int, int], float]] = []

    for t in range(0, T, snap_every):
        G = build_agent_graph(
            actions, t, cfg, holdings=holdings, social_adj=social_adj,
        )
        if G.number_of_edges() < 2:
            snap_times.append(t)
            kappa_bar.append(np.nan)
            kappa_pos_mean.append(np.nan)
            kappa_var.append(np.nan)
            n_edges.append(G.number_of_edges())
            full_curvatures.append({})
            continue

        metrics = compute_geometric_metrics(G, curvature_computer=orc)
        ks = np.asarray(metrics["kappa_distribution"], dtype=np.float64)
        ks = ks[np.isfinite(ks)]

        if ks.size == 0:
            kpm = float("nan")
        else:
            pos = ks[ks > kappa_pos_threshold]
            kpm = float(np.mean(pos)) if pos.size > 0 else float("nan")

        snap_times.append(t)
        kappa_bar.append(float(metrics["kappa_mean"]))
        kappa_pos_mean.append(kpm)
        kappa_var.append(float(metrics["kappa_var"]))
        n_edges.append(int(metrics["n_edges"]))
        full_curvatures.append(dict(metrics["full_curvatures"]))

    return {
        "snap_times": np.asarray(snap_times, dtype=np.int64),
        "kappa_bar": np.asarray(kappa_bar, dtype=np.float64),
        "kappa_pos_mean": np.asarray(kappa_pos_mean, dtype=np.float64),
        "kappa_var": np.asarray(kappa_var, dtype=np.float64),
        "n_edges": np.asarray(n_edges, dtype=np.int64),
        "full_curvatures": full_curvatures,
    }
