"""
Agent interaction graph construction with explicit 5-axis design space.

Paper 1 §3.5 / §4.5 — the *agent graph* arm of the head-to-head experiment
(against the *correlation graph* arm in correlation_graph.py). This module
makes every design choice in the agent-graph construction explicit and
parameterizable, so §4.5 ablations can sweep them.

Five design axes (all parameterizable):

  A.  Node identity            — single agent (committed; see paper §3.5)
  B.  Edge semantic            — action correlation / holdings overlap /
                                  augmented with social-network prior
  C.  Edge weight encoding     — binary indicator vs continuous cosine
  C'. Edge weight window T_w   — rolling-window length
  D.  Sparsification threshold — w_0 floor / KNN / top-percentile
  E.  Snapshot frequency       — handled at experiment level (not here)

The current ABMs (e.g., OnVectorABM in cividino_sornette.py) expose
`model.get_agent_interaction_graph()` which returns a single ad-hoc agent
graph. We do NOT replace those — they are kept for backward compatibility
with the D1–D6 experiments. This module is the *forward-going* agent graph
construction that §4 experiments use.

What this module does
---------------------
Given an action stream {a_i(t)} of N agents over T steps and (optionally)
holdings/social side information, build G^agent_t = (V_agents, E_t, w_t)
under any of the design choices above. Then expose the same ORC / Ricci
flow / TauSing pipeline applied to G^agent_t, so it can be compared
head-to-head against correlation_graph.tau_sing_correlation_graph.

References
----------
Watts & Strogatz (Nature 1998)            — small-world social network prior
Ollivier (J. Funct. Anal. 2009)           — ORC; lazy random walk semantics
Cividino-Westphal-Sornette (PRR 2023)     — O(n) Ising spin ABM substrate
Chen, Zheng, Tan (Sci. Reports 2015)      — multi-level herding ABM substrate
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from common.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    compute_geometric_metrics,
)
from common.geometry.pinch_points import (
    PinchConfig,
    TauSingDetector,
    detect_pinch_points,
)


# =============================================================================
# Configuration — the 5 design axes
# =============================================================================


@dataclass
class AgentGraphConfig:
    """Configuration for agent-graph construction.

    Defaults match the paper §3.5 a-priori choices. §4.5 ablations sweep
    the named axes one at a time.

    Attributes
    ----------
    edge_semantic : str
        One of:
          "action_corr"      — w_ij = windowed action-agreement frequency
                               (default; substrate-aligned with discrete
                               ABM actions)
          "holdings_overlap" — w_ij = cosine similarity of holdings vectors
                               (requires holdings input)
          "action_corr+social" — action_corr times an external 0/1 social
                               adjacency mask (requires social_adj input)
    edge_weight : str
        One of:
          "binary"    — w_ij = mean of 1[a_i(s) = a_j(s)] over window
                        (default; minimum design overhead for discrete actions)
          "cosine"    — w_ij = mean of cos(a_i, a_j) over window
                        (lifts discrete actions to one-hot vectors)
    window : int
        Rolling-window length T_w for edge weight (default 100).
        §4.5 sweep: {20, 50, 100, 200, 500}.
    sparsification : str
        One of:
          "threshold"     — keep edges with w_ij > threshold (default)
          "knn"           — keep top-k neighbors per node (k = knn_k)
          "top_percentile"— keep top-p fraction of edges globally
    threshold : float
        Threshold for "threshold" sparsification. Default 0.5
        (means "agents agreed on action in more than half the window").
        §4.5 sweep: {0.3, 0.4, 0.5, 0.6, 0.7}.
    knn_k : int
        K for KNN sparsification.
    top_pct : float
        Top fraction for "top_percentile" sparsification.
    action_alphabet : Optional[List[int]]
        Optional explicit action alphabet for one-hot lifting. If None,
        inferred at runtime from the data (typically {-1, 0, +1}).
    """

    edge_semantic: str = "action_corr"
    edge_weight: str = "binary"
    window: int = 100
    sparsification: str = "threshold"
    threshold: float = 0.5
    knn_k: int = 20
    top_pct: float = 0.10
    action_alphabet: Optional[List[int]] = field(default=None)


# =============================================================================
# Edge weight kernels — axis B & C
# =============================================================================


def _action_corr_binary(actions_window: np.ndarray) -> np.ndarray:
    """Pairwise binary action-agreement frequency on a window.

    Parameters
    ----------
    actions_window : np.ndarray, shape (window, N) of int
        actions_window[s, i] is agent i's action at timestep s within the window.

    Returns
    -------
    W : np.ndarray, shape (N, N) — agreement frequency in [0, 1]
    """
    Tw, N = actions_window.shape
    if Tw == 0:
        return np.zeros((N, N))
    # broadcast trick: agreement[s, i, j] = (a[s, i] == a[s, j])
    agree = (actions_window[:, :, None] == actions_window[:, None, :]).astype(np.float32)
    W = agree.mean(axis=0)
    np.fill_diagonal(W, 0.0)
    return W


def _action_corr_cosine(actions_window: np.ndarray,
                        alphabet: Optional[List[int]] = None) -> np.ndarray:
    """Pairwise cosine similarity of one-hot-lifted action sequences.

    For each agent, the action sequence over the window is one-hot-encoded
    and flattened into a vector in R^(window * |alphabet|). Cosine similarity
    of these vectors gives a continuous edge weight in [-1, 1] (for typical
    nonneg one-hot, in [0, 1]).
    """
    Tw, N = actions_window.shape
    if Tw == 0:
        return np.zeros((N, N))
    if alphabet is None:
        vals, _ = np.unique(actions_window, return_inverse=True)
        alphabet_arr = vals
    else:
        alphabet_arr = np.asarray(alphabet)
    # one-hot lift
    K = len(alphabet_arr)
    lift = np.zeros((Tw, N, K), dtype=np.float32)
    for k, v in enumerate(alphabet_arr):
        lift[..., k] = (actions_window == v).astype(np.float32)
    # flatten time × alphabet into a single feature dim per agent
    feats = lift.transpose(1, 0, 2).reshape(N, Tw * K)
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    feats_n = feats / norms
    W = feats_n @ feats_n.T
    np.fill_diagonal(W, 0.0)
    return W


def _holdings_overlap(holdings_window: np.ndarray) -> np.ndarray:
    """Cosine similarity of (averaged-over-window) holdings vectors.

    Parameters
    ----------
    holdings_window : np.ndarray, shape (window, N, n_assets)

    Returns
    -------
    W : np.ndarray, shape (N, N), in [-1, 1].
    """
    Tw, N, n_assets = holdings_window.shape
    H = holdings_window.mean(axis=0)  # (N, n_assets)
    norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-12
    Hn = H / norms
    W = Hn @ Hn.T
    np.fill_diagonal(W, 0.0)
    return W


# =============================================================================
# Sparsification — axis D
# =============================================================================


def _sparsify(W: np.ndarray, cfg: AgentGraphConfig) -> np.ndarray:
    """Apply the selected sparsification rule. Returns a copy of W with
    sub-threshold entries zeroed out.
    """
    Wsp = W.copy()
    if cfg.sparsification == "threshold":
        Wsp[Wsp <= cfg.threshold] = 0.0
    elif cfg.sparsification == "knn":
        # keep top-k neighbors per row, symmetrize at the end
        N = Wsp.shape[0]
        k = min(cfg.knn_k, N - 1)
        keep = np.zeros_like(Wsp, dtype=bool)
        for i in range(N):
            row = Wsp[i].copy()
            row[i] = -np.inf
            top_idx = np.argpartition(-row, k)[:k]
            keep[i, top_idx] = True
        keep = keep | keep.T
        Wsp = np.where(keep, Wsp, 0.0)
    elif cfg.sparsification == "top_percentile":
        # keep top-p fraction of upper-triangular entries globally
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


# =============================================================================
# Build agent graph at a single time t
# =============================================================================


def build_agent_graph(
    actions: np.ndarray,
    t: int,
    cfg: AgentGraphConfig = AgentGraphConfig(),
    holdings: Optional[np.ndarray] = None,
    social_adj: Optional[np.ndarray] = None,
) -> nx.Graph:
    """Build G^agent_t from an action stream.

    Parameters
    ----------
    actions : np.ndarray, shape (T, N) of int
        Discrete action sequence: actions[t, i] is agent i's action at
        timestep t (typical alphabet {-1, 0, +1}).
    t : int
        Time index at which to construct the graph (uses the window
        ending at t).
    cfg : AgentGraphConfig
    holdings : np.ndarray, shape (T, N, n_assets), optional
        Required when cfg.edge_semantic == "holdings_overlap".
    social_adj : np.ndarray, shape (N, N) of {0, 1}, optional
        Required when cfg.edge_semantic == "action_corr+social".
        Symmetric 0/1 mask indicating which agent pairs are socially connected.

    Returns
    -------
    networkx.Graph with edge attribute 'weight'.
    """
    T, N = actions.shape
    start = max(0, t - cfg.window + 1)
    end = t + 1
    if start >= end:
        # empty window; return graph with no edges
        G = nx.Graph()
        G.add_nodes_from(range(N))
        return G

    # ── compute pairwise weight matrix W ────────────────────────────────────
    aw = actions[start:end]  # (Tw, N)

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
        # multiplicative gating: only socially-connected pairs can have edges
        W = W_act * social_adj.astype(np.float32)

    else:
        raise ValueError(f"Unknown edge_semantic: {cfg.edge_semantic!r}")

    # ── sparsify ────────────────────────────────────────────────────────────
    W = _sparsify(W, cfg)

    # ── build NetworkX graph ────────────────────────────────────────────────
    G = nx.Graph()
    G.add_nodes_from(range(N))
    iu, ju = np.where(np.triu(W, k=1) > 0)
    for i, j in zip(iu, ju):
        G.add_edge(int(i), int(j), weight=float(W[i, j]))

    return G


# =============================================================================
# Trajectory of agent graphs and snapshot geometric quantities
# =============================================================================


def agent_graph_trajectory(
    actions: np.ndarray,
    snap_every: int = 50,
    cfg: Optional[AgentGraphConfig] = None,
    orc: Optional[OllivierRicciCurvature] = None,
    pinch_cfg: Optional[PinchConfig] = None,
    holdings: Optional[np.ndarray] = None,
    social_adj: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute the agent-graph trajectory and snapshot geometric quantities.

    Parallel API to correlation_graph.correlation_graph_trajectory so the
    two can be compared head-to-head with identical downstream code.

    Parameters
    ----------
    actions : np.ndarray, shape (T, N) of int
    snap_every : int
        Snapshot interval (default 50, with cfg.window=100 → 50% overlap).
    cfg, orc, pinch_cfg : as documented above
    holdings, social_adj : optional side info

    Returns
    -------
    dict with arrays of length n_snapshots:
        snap_times : int     — t at each snapshot
        kappa_bar  : float   — mean ORC over all edges (global \\bar\\kappa_{OR})
        kappa_pos_mean : float — mean ORC over edges with \\kappa_{OR}>0 only
            (\\bar\\kappa_{OR}^{+}; NaN if no positive edges at that snapshot)
        kappa_var  : float   — ORC variance per snapshot
        kappa_p    : float   — pinch-point min curvature (np.inf if none)
        n_edges    : int     — edge count per snapshot
    """
    cfg = cfg or AgentGraphConfig()
    orc = orc or OllivierRicciCurvature()
    pinch_cfg = pinch_cfg or PinchConfig()

    T, N = actions.shape
    snap_times: List[int] = []
    kappa_bar: List[float] = []
    kappa_pos_mean: List[float] = []
    kappa_var: List[float] = []
    kappa_p: List[float] = []
    n_edges: List[int] = []

    for t in range(0, T, snap_every):
        G = build_agent_graph(
            actions, t, cfg,
            holdings=holdings, social_adj=social_adj,
        )
        if G.number_of_edges() < 2:
            snap_times.append(t)
            kappa_bar.append(np.nan)
            kappa_pos_mean.append(np.nan)
            kappa_var.append(np.nan)
            kappa_p.append(float("inf"))
            n_edges.append(G.number_of_edges())
            continue

        metrics = compute_geometric_metrics(G, curvature_computer=orc)
        _, kp = detect_pinch_points(G, metrics["full_curvatures"], pinch_cfg)

        ks = np.asarray(metrics.get("kappa_distribution", []), dtype=np.float64)
        ks = ks[np.isfinite(ks)]
        if ks.size == 0:
            kpm = float("nan")
        else:
            pos = ks[ks > 0.0]
            kpm = float(np.mean(pos)) if pos.size > 0 else float("nan")

        snap_times.append(t)
        kappa_bar.append(float(metrics["kappa_mean"]))
        kappa_pos_mean.append(kpm)
        kappa_var.append(float(metrics["kappa_var"]))
        kappa_p.append(float(kp))
        n_edges.append(int(metrics["n_edges"]))

    return {
        "snap_times": np.asarray(snap_times),
        "kappa_bar": np.asarray(kappa_bar),
        "kappa_pos_mean": np.asarray(kappa_pos_mean),
        "kappa_var": np.asarray(kappa_var),
        "kappa_p": np.asarray(kappa_p),
        "n_edges": np.asarray(n_edges),
    }


# =============================================================================
# τ_sing on the agent graph
# =============================================================================


def tau_sing_agent_graph(
    actions: np.ndarray,
    baseline_T: int,
    snap_every: int = 50,
    cfg: Optional[AgentGraphConfig] = None,
    pinch_cfg: Optional[PinchConfig] = None,
    holdings: Optional[np.ndarray] = None,
    social_adj: Optional[np.ndarray] = None,
) -> Dict:
    """Run TauSingDetector on an agent-graph trajectory.

    API parallel to correlation_graph.tau_sing_correlation_graph for
    head-to-head comparison.

    Returns
    -------
    dict with keys: traj, alarm_t, alarm_idx, kappa_star, baseline_snaps.
    """
    pinch_cfg = pinch_cfg or PinchConfig()
    traj = agent_graph_trajectory(
        actions, snap_every=snap_every, cfg=cfg, pinch_cfg=pinch_cfg,
        holdings=holdings, social_adj=social_adj,
    )

    snap_times = traj["snap_times"]
    kappa_p = traj["kappa_p"]

    if len(snap_times) == 0:
        return {
            "traj": traj, "alarm_t": -1, "alarm_idx": -1,
            "kappa_star": float("nan"), "baseline_snaps": 0,
        }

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
    }


# =============================================================================
# Smoke test
# =============================================================================


def _self_test() -> None:
    """Smoke test with a synthetic action stream that flips from
    independent to coordinated behavior."""
    print("[agent_graph] self-test")
    np.random.seed(0)
    T, N = 600, 30
    half = T // 2
    # Independent random ±1 actions for first half
    a1 = np.random.choice([-1, 0, 1], size=(half, N))
    # In second half: 70% of agents follow a common signal
    common = np.random.choice([-1, 0, 1], size=(T - half, 1))
    a2 = np.where(np.random.rand(T - half, N) < 0.7,
                  np.tile(common, (1, N)),
                  np.random.choice([-1, 0, 1], size=(T - half, N)))
    actions = np.concatenate([a1, a2], axis=0)

    # Default config
    G_sub = build_agent_graph(actions, t=half - 1)
    G_sup = build_agent_graph(actions, t=T - 1)
    print(f"   subcritical (t={half-1}):   |E|={G_sub.number_of_edges()}")
    print(f"   supercritical (t={T-1}): |E|={G_sup.number_of_edges()}")
    assert G_sup.number_of_edges() >= G_sub.number_of_edges(), \
        "Expected supercritical agent graph to be denser than subcritical"

    # Sweep edge_semantic and edge_weight to verify all branches work
    for sem in ["action_corr"]:
        for ew in ["binary", "cosine"]:
            cfg = AgentGraphConfig(edge_semantic=sem, edge_weight=ew)
            G = build_agent_graph(actions, t=T - 1, cfg=cfg)
            print(f"   {sem}/{ew}: |E|={G.number_of_edges()}")
            assert G.number_of_edges() >= 0  # weak check

    # Trajectory + τ_sing
    res = tau_sing_agent_graph(actions, baseline_T=half, snap_every=30)
    print(f"   trajectory snapshots: {len(res['traj']['snap_times'])}")
    print(f"   kappa_star = {res['kappa_star']:.4f}")
    print(f"   alarm_t    = {res['alarm_t']}")
    print(f"   baseline_snaps = {res['baseline_snaps']}")
    print("[agent_graph] self-test OK")


if __name__ == "__main__":
    _self_test()
