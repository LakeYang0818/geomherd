"""Price correlation graph construction and Ricci geometry on it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from GeomHerd.common.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    compute_geometric_metrics,
)
from GeomHerd.common.geometry.pinch_points import (
    PinchConfig,
    TauSingDetector,
    detect_pinch_points,
)


@dataclass
class CorrelationGraphConfig:
    """Configuration for rolling-window correlation graph construction.

    Attributes
    ----------
    window : int
        Rolling-window length (in simulator steps) used to estimate the
        return correlation matrix. 100 is the default to match the agent
        graph T_w in §3.5; sensitivity to this in §F.
    threshold : float
        Edges retained iff |corr(r_i, r_j)| > threshold. Default 0.3
        is consistent with Srinivasan 2026 / Samal 2021 conventions for
        avoiding spurious correlation edges.
    weight_fn : str
        How to map correlation to edge weight. One of:
          "abs"   : w_ij = |corr(r_i, r_j)|              (default)
          "sq"    : w_ij = corr(r_i, r_j)**2
          "1m"    : w_ij = 1 - |corr(r_i, r_j)|         (Sandhu 2016 distance)
        For ORC, "abs" is the most direct similarity weight; "1m" is a
        distance metric. We use "abs" by default to mirror the agent graph
        which is also similarity-weighted; "1m" is provided for Sandhu-style
        baselines in baselines/sandhu2016.py.
    use_returns : bool
        If True, correlate log-returns. If False, correlate raw prices
        (typically less stationary, kept for completeness).
    """

    window: int = 100
    threshold: float = 0.3
    weight_fn: str = "abs"
    use_returns: bool = True


def _returns_window(prices: np.ndarray, t: int, window: int,
                    use_returns: bool = True) -> np.ndarray:
    """Slice a (window, n_assets) returns matrix ending at time t.

    Parameters
    ----------
    prices : np.ndarray, shape (T, n_assets)
    t : int
        End-of-window index (inclusive).
    window : int
    use_returns : bool

    Returns
    -------
    np.ndarray of shape (≤window, n_assets) — empty (0, n) if t < 1.
    """
    start = max(0, t - window + 1)
    if start >= t:
        return np.empty((0, prices.shape[1]))
    seg = prices[start : t + 1]
    if not use_returns:
        return seg
    eps = 1e-12
    seg_safe = np.maximum(seg, eps)
    return np.diff(np.log(seg_safe), axis=0)


def build_correlation_graph(
    prices: np.ndarray,
    t: int,
    cfg: CorrelationGraphConfig = CorrelationGraphConfig(),
) -> nx.Graph:
    """Build G^corr_t = (V_assets, E_t, w_t) from a price series.

    Parameters
    ----------
    prices : np.ndarray, shape (T, n_assets)
    t : int
        Time index at which to construct the graph (uses the window
        ending at t).
    cfg : CorrelationGraphConfig

    Returns
    -------
    networkx.Graph with edge attribute 'weight'.

    Notes
    -----
    Returns an EMPTY graph (no edges, no nodes added beyond V) if the
    rolling window is too short or all returns are degenerate (e.g.,
    constant prices). Downstream ORC code handles this gracefully.
    """
    n_assets = prices.shape[1]
    G = nx.Graph()
    for i in range(n_assets):
        G.add_node(i)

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
            if cfg.weight_fn == "1m":
                if abs(C[i, j]) > cfg.threshold:
                    G.add_edge(i, j, weight=float(W[i, j]))
            else:
                if W[i, j] > cfg.threshold:
                    G.add_edge(i, j, weight=float(W[i, j]))

    return G


def correlation_graph_trajectory(
    prices: np.ndarray,
    snap_every: int = 10,
    cfg: Optional[CorrelationGraphConfig] = None,
    orc: Optional[OllivierRicciCurvature] = None,
    pinch_cfg: Optional[PinchConfig] = None,
) -> Dict[str, np.ndarray]:
    """Compute the correlation-graph trajectory and snapshot geometric
    quantities — analogous to what archive/experiments_legacy/D5_tausign_ews.py does for
    the agent graph, so the two can be compared head-to-head.

    Parameters
    ----------
    prices : np.ndarray, shape (T, n_assets)
    snap_every : int
        Snapshot interval (in simulator steps). Should match the agent-
        graph snapshot frequency for clean head-to-head.
    cfg : CorrelationGraphConfig
    orc : OllivierRicciCurvature
        Reused across snapshots.
    pinch_cfg : PinchConfig
        For computing kappa_p (pinch-point min curvature) per snapshot.

    Returns
    -------
    dict with arrays of length n_snapshots:
        snap_times   : np.ndarray of int — t at which each snapshot taken
        kappa_bar    : np.ndarray of float — mean ORC per snapshot
        kappa_var    : np.ndarray of float — ORC variance per snapshot
        kappa_p      : np.ndarray of float — min pinch-point curvature
                       (np.inf if no pinch points detected)
        n_edges      : np.ndarray of int — edge count per snapshot
    """
    cfg = cfg or CorrelationGraphConfig()
    orc = orc or OllivierRicciCurvature()
    pinch_cfg = pinch_cfg or PinchConfig()

    T, n_assets = prices.shape
    snap_times: List[int] = []
    kappa_bar: List[float] = []
    kappa_var: List[float] = []
    kappa_p: List[float] = []
    n_edges: List[int] = []

    for t in range(0, T, snap_every):
        G = build_correlation_graph(prices, t, cfg)
        if G.number_of_edges() < 2:
            snap_times.append(t)
            kappa_bar.append(np.nan)
            kappa_var.append(np.nan)
            kappa_p.append(float("inf"))
            n_edges.append(G.number_of_edges())
            continue

        metrics = compute_geometric_metrics(G, curvature_computer=orc)
        _, kp = detect_pinch_points(G, metrics["full_curvatures"], pinch_cfg)

        snap_times.append(t)
        kappa_bar.append(float(metrics["kappa_mean"]))
        kappa_var.append(float(metrics["kappa_var"]))
        kappa_p.append(float(kp))
        n_edges.append(int(metrics["n_edges"]))

    return {
        "snap_times": np.asarray(snap_times),
        "kappa_bar": np.asarray(kappa_bar),
        "kappa_var": np.asarray(kappa_var),
        "kappa_p": np.asarray(kappa_p),
        "n_edges": np.asarray(n_edges),
    }


def tau_sing_correlation_graph(
    prices: np.ndarray,
    baseline_T: int,
    snap_every: int = 10,
    cfg: Optional[CorrelationGraphConfig] = None,
    pinch_cfg: Optional[PinchConfig] = None,
) -> Dict:
    """Run TauSingDetector on a correlation-graph trajectory.

    This is the apples-to-apples analogue of the τ_sing computation on the
    agent graph in archive/experiments_legacy/D5_tausign_ews.py — same detector,
    same baseline-calibrate-then-detect protocol, but the κ_p input comes
    from G^corr instead of G^agent. Used directly by
    common.baselines.srinivasan2026.

    Parameters
    ----------
    prices : np.ndarray, shape (T, n_assets)
    baseline_T : int
        Pre-stress window in simulator steps. The detector calibrates
        κ* on snapshots taken before this time.
    snap_every : int
    cfg : CorrelationGraphConfig
    pinch_cfg : PinchConfig

    Returns
    -------
    dict:
        traj         : the correlation_graph_trajectory output
        alarm_t      : int alarm time in simulator steps, or -1 if no alarm
        alarm_idx    : int snapshot index of alarm, or -1
        kappa_star   : float calibrated threshold
        baseline_snaps : int number of snapshots used for baseline
    """
    pinch_cfg = pinch_cfg or PinchConfig()

    traj = correlation_graph_trajectory(
        prices, snap_every=snap_every, cfg=cfg, pinch_cfg=pinch_cfg,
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


def _self_test() -> None:
    """Smoke test with synthetic data."""
    print("[correlation_graph] self-test")
    np.random.seed(0)
    T, n = 500, 8
    half = T // 2
    base = np.random.randn(T, n) * 0.01
    factor = np.random.randn(T, 1) * 0.02
    prices = np.cumprod(1.0 + base, axis=0) * 100.0
    prices[half:] = np.cumprod(1.0 + base[half:] + factor[half:], axis=0) * prices[half - 1]

    G_sub = build_correlation_graph(prices, t=half - 1)
    G_sup = build_correlation_graph(prices, t=T - 1)
    print(f"   subcritical (t={half-1}):   |E|={G_sub.number_of_edges()}")
    print(f"   supercritical (t={T-1}): |E|={G_sup.number_of_edges()}")
    assert G_sup.number_of_edges() >= G_sub.number_of_edges(), \
        "Expected supercritical correlation graph to be denser than subcritical"

    res = tau_sing_correlation_graph(prices, baseline_T=half, snap_every=20)
    print(f"   trajectory snapshots: {len(res['traj']['snap_times'])}")
    print(f"   kappa_star = {res['kappa_star']:.4f}")
    print(f"   alarm_t    = {res['alarm_t']}")
    print(f"   baseline_snaps = {res['baseline_snaps']}")
    print("[correlation_graph] self-test OK")


if __name__ == "__main__":
    _self_test()
