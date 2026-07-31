"""Agent interaction graph built from an action stream.

Nodes are individual agents -- not persona super-nodes (which average away the
heterogeneity that creates structure) and not assets (which would rebuild the
price-correlation graph the method exists to get upstream of).
Edges are windowed action agreement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature


@dataclass
class AgentGraphConfig:
    edge_semantic: str = "action_corr"
    edge_weight: str = "binary"
    window: int = 100
    sparsification: str = "threshold"
    threshold: float = 0.25
    knn_k: int = 20
    top_pct: float = 0.10
    min_coactive: int = 1


def _agreement_binary(A: np.ndarray) -> np.ndarray:
    """Fraction of window steps on which each pair took the identical action."""
    T, N = A.shape
    vals = np.unique(A)
    W = np.zeros((N, N), dtype=np.float64)
    for v in vals:
        ind = (A == v).astype(np.float64)
        W += ind.T @ ind
    W /= max(T, 1)
    np.fill_diagonal(W, 0.0)
    return W


def _agreement_coactive(A: np.ndarray, min_coactive: int = 1) -> np.ndarray:
    """Agreement *conditional on both agents acting*.

    Unconditional agreement saturates near the sparsification threshold when
    agents are inactive most of the time, so the herding clique never densifies.
    Conditioning on co-activity restores the disorder-to-alignment separation.
    """
    T, N = A.shape
    act = (A != 0).astype(np.float64)
    both = act.T @ act
    vals = np.unique(A[A != 0])
    agree = np.zeros((N, N), dtype=np.float64)
    for v in vals:
        ind = (A == v).astype(np.float64)
        agree += ind.T @ ind
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.where(both >= max(min_coactive, 1), agree / np.maximum(both, 1e-12), 0.0)
    np.fill_diagonal(W, 0.0)
    return W


def _agreement_cosine(A: np.ndarray) -> np.ndarray:
    X = A.astype(np.float64)
    norms = np.linalg.norm(X, axis=0)
    norms[norms == 0] = 1.0
    W = (X.T @ X) / np.outer(norms, norms)
    np.fill_diagonal(W, 0.0)
    return np.clip(W, 0.0, None)


def _sparsify(W: np.ndarray, cfg: AgentGraphConfig) -> np.ndarray:
    S = W.copy()
    mode = cfg.sparsification
    if mode == "threshold":
        S[S < cfg.threshold] = 0.0
    elif mode == "knn":
        k = min(cfg.knn_k, S.shape[0] - 1)
        keep = np.zeros_like(S, dtype=bool)
        for i in range(S.shape[0]):
            idx = np.argsort(S[i])[::-1][:k]
            keep[i, idx] = True
        keep |= keep.T
        S = np.where(keep, S, 0.0)
    elif mode == "top_pct":
        iu = np.triu_indices(S.shape[0], 1)
        v = S[iu]
        nz = v[v > 0]
        if nz.size:
            cut = np.quantile(nz, 1.0 - cfg.top_pct)
            S[S < cut] = 0.0
    elif mode != "none":
        raise ValueError(f"unknown sparsification {mode!r}")
    np.fill_diagonal(S, 0.0)
    return S


def build_agent_graph(actions_window: np.ndarray, cfg: AgentGraphConfig) -> np.ndarray:
    A = np.asarray(actions_window)
    if cfg.edge_semantic == "coactive_agreement":
        W = _agreement_coactive(A, cfg.min_coactive)
    elif cfg.edge_weight == "cosine":
        W = _agreement_cosine(A)
    else:
        W = _agreement_binary(A)
    return _sparsify(W, cfg)


def agent_graph_trajectory(
    actions: np.ndarray,
    snap_every: int = 50,
    cfg: AgentGraphConfig | None = None,
    orc: OllivierRicciCurvature | None = None,
    kappa_pos_threshold: float = 0.1,
) -> dict:
    """One geometry pass: curvature of every snapshot graph along a trajectory."""
    cfg = cfg or AgentGraphConfig()
    orc = orc or OllivierRicciCurvature()
    A = np.asarray(actions)
    T = A.shape[0]
    snap_times, curvatures, kpm, dens = [], [], [], []
    t = cfg.window
    while t <= T:
        W = build_agent_graph(A[t - cfg.window:t], cfg)
        K = orc.compute(W)
        iu = np.triu_indices(W.shape[0], 1)
        vals = K[iu]
        vals = vals[np.isfinite(vals)]
        snap_times.append(t)
        curvatures.append(vals)
        pos = vals[vals > kappa_pos_threshold]
        kpm.append(float(pos.mean()) if pos.size else 0.0)
        dens.append(float((W[iu] > 0).mean()))
        t += snap_every
    return {
        "snap_times": np.asarray(snap_times, dtype=int),
        "full_curvatures": curvatures,
        "kappa_pos_mean": np.asarray(kpm, dtype=float),
        "density": np.asarray(dens, dtype=float),
    }

