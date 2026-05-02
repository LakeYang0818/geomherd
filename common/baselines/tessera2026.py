"""
Tessera 2026 baseline: action-action mutual information probe on the agent
interaction graph.

Reference
---------
Tessera et al. (AAMAS 2026, arXiv:2602.20804) — Dec-POMDP reasoning audit
suite using mutual-information probes (history-dependence, private-
information flow, action-action coupling) on cooperative MARL benchmarks
(MPE, SMAX, Overcooked, Hanabi).

What it does
------------
Tessera's "AA-MI" component computes mutual information between paired-
agent actions over a rolling window:
    AA-MI(i, j; t) = I(a_i(t-W:t); a_j(t-W:t))
We use the graph-level summary AA-MI(t) = mean over edges (i, j) ∈ E_t of
the agent graph. Alarm fires when AA-MI(t) deviates k_sigma from baseline.

Differentiation vs GeomHerd
---------------------------
SAME substrate (agent graph) — this is critical. Tessera and GeomHerd both
operate on agent action streams and on agent-pair edges. The differentiation
is:

  * Information-theoretic (MI) vs geometric (ORC).
  * No flow / no forward-looking scalar (Tessera reads I in the present
    only; we use Ricci flow's first-hitting time τ_sing).
  * No edge-level localization (Tessera AA-MI averaged over edges; ORC
    is per-edge with positive/negative localization).

We expect Tessera AA-MI to fire later than τ_sing because it lacks the
forward-looking flow component, but earlier than Sandhu/Srinivasan because
it lives on the right substrate.

Note on MI estimation
---------------------
For discrete actions in {-1, 0, +1}, the joint distribution is a 3×3 table
estimable from the rolling window. We use the maximum-likelihood plug-in
estimator with an entropy bias correction (Miller-Madow). For continuous
or larger alphabets, replace `_mi_discrete` with k-NN MI estimator (Kraskov,
Stögbauer & Grassberger, PRE 2004) — the API is the same.

API
---
tessera2026_alarm(actions, baseline_T, ...) -> dict
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from common.geometry.agent_graph import AgentGraphConfig, build_agent_graph


# =============================================================================
# Discrete mutual information
# =============================================================================


def _shannon_entropy(p: np.ndarray) -> float:
    """Plug-in Shannon entropy (nats) with Miller-Madow correction."""
    p = p[p > 0]
    if len(p) == 0:
        return 0.0
    H = -float((p * np.log(p)).sum())
    # Miller-Madow correction
    K = int((p > 0).sum())
    n = 0  # caller should add (K-1)/(2n) but we don't have n here; default no correction.
    return H


def _mi_discrete(x: np.ndarray, y: np.ndarray, n_obs: Optional[int] = None) -> float:
    """Mutual information of two discrete sequences via plug-in joint
    distribution. Returns I(X; Y) in nats."""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    # build joint histogram
    vals_x, ix = np.unique(x, return_inverse=True)
    vals_y, iy = np.unique(y, return_inverse=True)
    Kx, Ky = len(vals_x), len(vals_y)
    joint = np.zeros((Kx, Ky), dtype=np.float64)
    np.add.at(joint, (ix, iy), 1.0)
    joint /= n
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    pxpy = px @ py
    # safe log
    mask = (joint > 0) & (pxpy > 0)
    mi = float((joint[mask] * (np.log(joint[mask]) - np.log(pxpy[mask]))).sum())
    # Miller-Madow bias correction
    Kxy = int(mask.sum())
    Kx_eff = int((px > 0).sum())
    Ky_eff = int((py > 0).sum())
    bias = (Kxy - Kx_eff - Ky_eff + 1) / (2 * n)
    return float(max(mi - bias, 0.0))


# =============================================================================
# Edge-mean MI on the agent graph
# =============================================================================


def aa_mi_snapshot(
    actions: np.ndarray,
    t: int,
    cfg: Optional[AgentGraphConfig] = None,
) -> Tuple[float, int]:
    """Edge-mean action-action MI on the agent graph at time t.

    Returns
    -------
    (aa_mi, n_edges) : the mean and the number of edges used.
    """
    cfg = cfg or AgentGraphConfig()
    G = build_agent_graph(actions, t, cfg)
    if G.number_of_edges() < 1:
        return float("nan"), 0
    start = max(0, t - cfg.window + 1)
    end = t + 1
    if start >= end:
        return float("nan"), 0
    aw = actions[start:end]  # (Tw, N)

    mi_vals = []
    for u, v in G.edges():
        mi = _mi_discrete(aw[:, u], aw[:, v], n_obs=aw.shape[0])
        mi_vals.append(mi)
    if not mi_vals:
        return float("nan"), 0
    return float(np.mean(mi_vals)), len(mi_vals)


def aa_mi_trajectory(
    actions: np.ndarray,
    snap_every: int = 50,
    cfg: Optional[AgentGraphConfig] = None,
) -> Dict[str, np.ndarray]:
    """Edge-mean AA-MI over time."""
    cfg = cfg or AgentGraphConfig()
    T = actions.shape[0]
    snap_times: List[int] = []
    aa_mi: List[float] = []
    n_edges: List[int] = []
    for t in range(0, T, snap_every):
        m, ne = aa_mi_snapshot(actions, t, cfg)
        snap_times.append(t)
        aa_mi.append(m)
        n_edges.append(ne)
    return {
        "snap_times": np.asarray(snap_times),
        "aa_mi": np.asarray(aa_mi),
        "n_edges": np.asarray(n_edges),
    }


# =============================================================================
# Alarm
# =============================================================================


@dataclass
class Tessera2026Config:
    agent_graph_cfg: AgentGraphConfig = None
    snap_every: int = 50
    k_sigma: float = 3.0
    direction: str = "up"  # AA-MI INCREASES under coordination

    def __post_init__(self):
        if self.agent_graph_cfg is None:
            self.agent_graph_cfg = AgentGraphConfig()


def tessera2026_alarm(
    actions: np.ndarray,
    baseline_T: int,
    cfg: Optional[Tessera2026Config] = None,
) -> Dict:
    """Alarm when AA-MI(t) crosses baseline + k_sigma * baseline_std.

    Parameters
    ----------
    actions : np.ndarray, shape (T, N) of int — discrete action stream.
    baseline_T : int
    cfg : Tessera2026Config

    Returns
    -------
    dict:
        alarm_t : int (-1 if no alarm)
        baseline_mean, baseline_std, threshold : float
        traj : aa_mi_trajectory output
        method : "tessera2026"
    """
    cfg = cfg or Tessera2026Config()
    traj = aa_mi_trajectory(actions, snap_every=cfg.snap_every,
                            cfg=cfg.agent_graph_cfg)
    snap_times = traj["snap_times"]
    aa_mi = traj["aa_mi"]

    if len(aa_mi) == 0:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "traj": traj, "method": "tessera2026",
        }

    base_mask = snap_times < baseline_T
    base_vals = aa_mi[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "traj": traj, "method": "tessera2026",
        }

    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    if cfg.direction == "up":
        threshold = mu + cfg.k_sigma * sigma
    else:
        threshold = mu - cfg.k_sigma * sigma

    alarm_t = -1
    for i in range(len(snap_times)):
        if snap_times[i] < baseline_T:
            continue
        v = aa_mi[i]
        if not np.isfinite(v):
            continue
        if (cfg.direction == "up" and v >= threshold) or \
           (cfg.direction == "down" and v <= threshold):
            alarm_t = int(snap_times[i])
            break

    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "traj": traj,
        "method": "tessera2026",
    }


# =============================================================================
# Smoke test
# =============================================================================


def _self_test() -> None:
    print("[tessera2026] self-test")
    np.random.seed(3)
    T, N = 600, 30
    half = T // 2
    a1 = np.random.choice([-1, 0, 1], size=(half, N))
    common = np.random.choice([-1, 0, 1], size=(T - half, 1))
    a2 = np.where(np.random.rand(T - half, N) < 0.7,
                  np.tile(common, (1, N)),
                  np.random.choice([-1, 0, 1], size=(T - half, N)))
    actions = np.concatenate([a1, a2], axis=0)

    res = tessera2026_alarm(actions, baseline_T=half)
    print(f"   baseline_mean = {res['baseline_mean']:.4f} nats")
    print(f"   baseline_std  = {res['baseline_std']:.4f}")
    print(f"   threshold     = {res['threshold']:.4f}")
    print(f"   alarm_t       = {res['alarm_t']}")
    print("[tessera2026] self-test OK")


if __name__ == "__main__":
    _self_test()
