"""
Pinch-point detection and τ_sing first-passage early-warning detector.

Paper 1 §5 (Diagnostic B).

A pinch point at time t is an edge (u, v) satisfying:
  (i)  κ_OR(u, v; t) ≤ κ⁻         (lower-tercile threshold)
  (ii) u and v lie in distinct positive-curvature components
       of size ≥ η · |V|.

τ_sing = min{ t ≥ t_0 : κ_p(t) ≤ -κ* }
where κ_p(t) = min_{e ∈ P_t} κ_OR(e; t)
and   κ* = percentile(|κ_p|, baseline_pct) on a pre-stress baseline.

This module replaces the simpler `RicciFlow.tau_sing` definition in
`ollivier_ricci.py`, which was tied to flow-iteration steps. The Paper 1
version operates on the simulator-time interaction-graph trajectory and
calibrates its threshold from a pre-stress window — necessary to make the
detector ramp-rate-agnostic and ROC-evaluable against IAAFT surrogates.

References
----------
Scheffer et al. (Nature 2009) — EWS / critical slowing down
Boettiger & Hastings (J. R. Soc. Interface 2012) — ROC for EWS
Page (1954); Lorden (1971); Lucas & Saccucci (1990) — control-chart EWMA
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


@dataclass
class PinchConfig:
    """Configuration for pinch-point detection.

    Attributes
    ----------
    eta : float
        Min component size as fraction of |V| for the pinch endpoints.
    kappa_plus_quantile, kappa_minus_quantile : float
        Quantiles defining κ⁺ (positive-curvature subgraph cutoff) and κ⁻
        (pinch-edge candidate cutoff). Computed PER snapshot to be drift-free.
    baseline_pct : float
        Percentile of |κ_p| in the pre-stress window used to set κ*.
    baseline_window : int
        Number of timesteps to use as the pre-stress baseline.
    ewma_lambda : float
        EWMA smoothing weight for control-chart equivalent.
    ewma_k_sigma : float
        Number of σ for EWMA control limit.
    """
    eta: float = 0.05
    kappa_plus_quantile: float = 0.67
    kappa_minus_quantile: float = 0.33
    baseline_pct: float = 99.0
    baseline_window: int = 50
    ewma_lambda: float = 0.10
    ewma_k_sigma: float = 3.0


def detect_pinch_points(
    G: nx.Graph,
    kappa: Dict[Tuple, float],
    cfg: PinchConfig = PinchConfig(),
) -> Tuple[List[Tuple], float]:
    """Return pinch edges and snapshot κ_p.

    Parameters
    ----------
    G : nx.Graph
    kappa : dict (u, v) → κ_OR  (existing layout uses both (u,v) and (v,u);
                                  we deduplicate to canonical (min, max))
    cfg : PinchConfig

    Returns
    -------
    pinch_edges : list of (u, v) tuples
    kappa_p     : float — min curvature across pinch edges (np.inf if none)
    """
    if not kappa:
        return [], float("inf")

    # canonicalise (handle the (u,v)+(v,u) double-keying convention used by
    # OllivierRicciCurvature)
    canon = {(min(u, v), max(u, v)): k for (u, v), k in kappa.items()}
    vals = np.fromiter(canon.values(), dtype=float)
    if len(vals) < 2:
        return [], float("inf")

    kappa_minus = float(np.quantile(vals, cfg.kappa_minus_quantile))
    kappa_plus = float(np.quantile(vals, cfg.kappa_plus_quantile))

    # Build positive-curvature subgraph
    pos_edges = [e for e, k in canon.items() if k >= kappa_plus]
    if pos_edges:
        pos_subgraph = G.edge_subgraph(pos_edges).copy()
    else:
        pos_subgraph = nx.Graph()
        pos_subgraph.add_nodes_from(G.nodes())

    # Map node → containing positive-curvature component size.
    # Nodes outside the positive subgraph are treated as singleton clusters,
    # using their G-degree as a size proxy (so a high-degree node bridging
    # two cliques counts as a cluster of its own).
    comp_sizes: Dict = {}
    for comp in nx.connected_components(pos_subgraph):
        sz = len(comp)
        for v in comp:
            comp_sizes[v] = sz
    for v in G.nodes():
        if v not in comp_sizes:
            comp_sizes[v] = max(1, G.degree(v))

    N = G.number_of_nodes()
    min_comp_size = max(2, int(cfg.eta * N))

    pinch_edges: List[Tuple] = []
    for (u, v), k in canon.items():
        if k > kappa_minus:
            continue
        sz_u = comp_sizes.get(u, 0)
        sz_v = comp_sizes.get(v, 0)
        if sz_u < min_comp_size or sz_v < min_comp_size:
            continue
        # endpoints must be in distinct positive components.
        # If either is outside pos_subgraph, that's automatically "different".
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
    """Stateful detector for τ_sing across a simulation trajectory.

    Two-stage protocol:
      * BASELINE phase — feed κ_p values, then call `calibrate()` to set κ*.
      * DETECT phase — feed subsequent κ_p values; first crossing of the
        threshold (direct OR EWMA control chart) sets τ_sing and is returned
        on that step.

    Usage
    -----
        det = TauSingDetector()
        for kp in kappa_p_baseline:
            det.update_baseline(kp)
        det.calibrate()
        for t, kp in enumerate(kappa_p_post, start=baseline_window):
            alarm = det.step(kp, t)
            if alarm is not None:
                break
    """

    def __init__(self, cfg: PinchConfig = PinchConfig()):
        self.cfg = cfg
        self._baseline_kp: List[float] = []
        self._kappa_star: Optional[float] = None
        self._ewma_mean: Optional[float] = None
        self._ewma_std: Optional[float] = None
        self._ewma: Optional[float] = None
        self._calibrated = False
        self.tau_sing: Optional[int] = None

    def update_baseline(self, kappa_p: float) -> None:
        if np.isfinite(kappa_p):
            self._baseline_kp.append(float(kappa_p))

    def calibrate(self) -> float:
        if not self._baseline_kp:
            raise RuntimeError("No baseline data; call update_baseline() first.")
        arr = np.asarray(self._baseline_kp, dtype=float)
        # Threshold based on the *magnitude* of κ_p in the baseline.
        self._kappa_star = float(np.percentile(np.abs(arr), self.cfg.baseline_pct))
        self._ewma_mean = float(arr.mean())
        # Sample std with ddof=1 needs n>=2; with a single baseline snap use a
        # small floor to avoid numpy "degrees of freedom <= 0" warnings.
        if len(arr) >= 2:
            self._ewma_std = float(arr.std(ddof=1) + 1e-12)
        else:
            self._ewma_std = 1e-12
        self._ewma = self._ewma_mean
        self._calibrated = True
        return self._kappa_star

    def step(self, kappa_p: float, t: int) -> Optional[int]:
        if not self._calibrated:
            raise RuntimeError("Call calibrate() before step().")
        if self.tau_sing is not None:
            return self.tau_sing

        if not np.isfinite(kappa_p):
            return None

        # Test 1: direct threshold on κ_p
        direct_alarm = (kappa_p <= -self._kappa_star)

        # Test 2: EWMA control chart with finite-sample correction.
        lam = self.cfg.ewma_lambda
        self._ewma = lam * kappa_p + (1 - lam) * self._ewma
        # variance of EWMA at step t (finite-sample form)
        n_eff = max(1, t + 1)
        var_factor = lam / (2 - lam) * (1.0 - (1.0 - lam) ** (2 * n_eff))
        lower = self._ewma_mean - self.cfg.ewma_k_sigma * self._ewma_std * np.sqrt(var_factor)
        ewma_alarm = (self._ewma <= lower)

        if direct_alarm or ewma_alarm:
            self.tau_sing = int(t)
            return int(t)
        return None

    @property
    def kappa_star(self) -> Optional[float]:
        return self._kappa_star


# =============================================================================
# Multi-seed lead-time analysis (D5 main result)
# =============================================================================

def multi_seed_lead_times(
    kappa_p_trajectories: np.ndarray,
    event_onset_times: np.ndarray,
    baseline_window: int = 50,
    cfg: Optional[PinchConfig] = None,
) -> dict:
    """Run TauSingDetector across multiple seeds and report lead-time
    distribution.

    Parameters
    ----------
    kappa_p_trajectories : np.ndarray, shape (S, T)
    event_onset_times    : np.ndarray, shape (S,) — NaN if no event in seed
    baseline_window      : int (default 50)
    cfg                  : PinchConfig

    Returns
    -------
    dict (also see common.utils.statistics.cluster_bootstrap_lead):
        lead_times : np.ndarray (S,) — NaN if no detection
        alarm_times : np.ndarray (S,)
        kappa_stars : np.ndarray (S,) — calibrated κ* per seed
        detection_rate : float
    """
    cfg = cfg or PinchConfig(baseline_window=baseline_window)
    S, T = kappa_p_trajectories.shape

    lead_times = np.full(S, np.nan)
    alarm_times = np.full(S, np.nan)
    kappa_stars = np.full(S, np.nan)

    for s in range(S):
        traj = kappa_p_trajectories[s]
        det = TauSingDetector(cfg)
        for t in range(min(cfg.baseline_window, T)):
            det.update_baseline(traj[t])
        try:
            kappa_stars[s] = det.calibrate()
        except RuntimeError:
            continue
        for t in range(cfg.baseline_window, T):
            alarm = det.step(traj[t], t)
            if alarm is not None:
                alarm_times[s] = float(alarm)
                t_event = float(event_onset_times[s])
                if np.isfinite(t_event):
                    lead_times[s] = t_event - float(alarm)
                break

    n_det = int(np.sum(np.isfinite(alarm_times)))
    return {
        "lead_times": lead_times,
        "alarm_times": alarm_times,
        "kappa_stars": kappa_stars,
        "detection_rate": n_det / S if S > 0 else float("nan"),
        "n_seeds": S,
        "n_detected": n_det,
    }
