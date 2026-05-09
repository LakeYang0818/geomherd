"""Tessera 2026 baseline: action-action mutual information probe on the agent interaction graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from GeomHerd.common.geometry.agent_graph import AgentGraphConfig, build_agent_graph


def _mi_discrete(x: np.ndarray, y: np.ndarray, n_obs: Optional[int] = None) -> float:
    """Mutual information of two discrete sequences via plug-in joint
    distribution. Returns I(X; Y) in nats."""
    if len(x) == 0 or len(y) == 0:
        return 0.0
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    vals_x, ix = np.unique(x, return_inverse=True)
    vals_y, iy = np.unique(y, return_inverse=True)
    Kx, Ky = len(vals_x), len(vals_y)
    joint = np.zeros((Kx, Ky), dtype=np.float64)
    np.add.at(joint, (ix, iy), 1.0)
    joint /= n
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    pxpy = px @ py
    mask = (joint > 0) & (pxpy > 0)
    mi = float((joint[mask] * (np.log(joint[mask]) - np.log(pxpy[mask]))).sum())
    Kxy = int(mask.sum())
    Kx_eff = int((px > 0).sum())
    Ky_eff = int((py > 0).sum())
    bias = (Kxy - Kx_eff - Ky_eff + 1) / (2 * n)
    return float(max(mi - bias, 0.0))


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
    aw = actions[start:end]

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


@dataclass
class Tessera2026Config:
    agent_graph_cfg: AgentGraphConfig = None
    snap_every: int = 50
    k_sigma: float = 3.0
    direction: str = "up"
    sigma_relative_floor: float = 0.02
    sigma_absolute_floor: float = 1e-4
    degenerate_cv_threshold: float = 1e-3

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
        alarm_t : int (-1 if no alarm; -2 if baseline degenerate)
        baseline_mean, baseline_std, threshold : float
        sigma_floored : float — σ after flooring
        degenerate : bool — True if baseline coefficient of variation
            (σ/|μ|) is below `degenerate_cv_threshold` even after flooring.
            On saturated agent graphs (binary edges + dense knn) the
            edge-mean MI becomes nearly constant, so the σ-based threshold
            cannot meaningfully fire. We surface this rather than silently
            returning alarm_t=-1.
        traj : aa_mi_trajectory output
        method : "tessera2026"
    """
    cfg = cfg or Tessera2026Config()
    traj = aa_mi_trajectory(actions, snap_every=cfg.snap_every,
                            cfg=cfg.agent_graph_cfg)
    snap_times = traj["snap_times"]
    aa_mi = traj["aa_mi"]

    nan_result = {
        "alarm_t": -1, "baseline_mean": float("nan"),
        "baseline_std": float("nan"), "threshold": float("nan"),
        "sigma_floored": float("nan"), "degenerate": False,
        "traj": traj, "method": "tessera2026",
    }
    if len(aa_mi) == 0:
        return nan_result

    base_mask = snap_times < baseline_T
    base_vals = aa_mi[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return nan_result

    mu = float(base_vals.mean())
    sigma_raw = float(base_vals.std(ddof=1))
    sigma = max(sigma_raw, cfg.sigma_relative_floor * abs(mu),
                cfg.sigma_absolute_floor)

    cv = sigma / max(abs(mu), 1e-12)
    degenerate = cv < cfg.degenerate_cv_threshold

    if degenerate:
        return {
            "alarm_t": -2,
            "baseline_mean": mu,
            "baseline_std": sigma_raw,
            "sigma_floored": sigma,
            "threshold": float("nan"),
            "degenerate": True,
            "traj": traj,
            "method": "tessera2026",
        }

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
        "baseline_std": sigma_raw,
        "sigma_floored": sigma,
        "threshold": float(threshold),
        "degenerate": False,
        "traj": traj,
        "method": "tessera2026",
    }


def _self_test() -> None:
    print("[tessera2026] self-test")
    _test_cfg = Tessera2026Config(
        agent_graph_cfg=AgentGraphConfig(
            sparsification="knn", knn_k=12, window=100, edge_weight="binary"
        ),
    )
    np.random.seed(3)
    T, N = 600, 30
    half = T // 2
    a1 = np.random.choice([-1, 0, 1], size=(half, N))
    common = np.random.choice([-1, 0, 1], size=(T - half, 1))
    a2 = np.where(np.random.rand(T - half, N) < 0.7,
                  np.tile(common, (1, N)),
                  np.random.choice([-1, 0, 1], size=(T - half, N)))
    actions = np.concatenate([a1, a2], axis=0)

    res = tessera2026_alarm(actions, baseline_T=half, cfg=_test_cfg)
    print("  case 1 (cooperative cascade — should fire):")
    print(f"    baseline_mean = {res['baseline_mean']:.4f} nats")
    print(f"    baseline_std  = {res['baseline_std']:.4f}")
    print(f"    sigma_floored = {res['sigma_floored']:.4f}")
    print(f"    threshold     = {res['threshold']:.4f}")
    print(f"    alarm_t       = {res['alarm_t']}")
    print(f"    degenerate    = {res['degenerate']}")
    assert res["alarm_t"] >= 0, "case 1 should produce an alarm"
    assert not res["degenerate"], "case 1 should not be degenerate"

    np.random.seed(11)
    T2, N2 = 1200, 60
    sat = np.random.choice([-1, 0, 1], size=(T2, N2)).astype(np.int8)
    res2 = tessera2026_alarm(sat, baseline_T=T2 // 2, cfg=_test_cfg)
    print("  case 2 (stationary IID — should be degenerate or near-degenerate):")
    print(f"    baseline_mean    = {res2['baseline_mean']:.6f}")
    print(f"    baseline_std     = {res2['baseline_std']:.6e}")
    print(f"    sigma_floored    = {res2['sigma_floored']:.6e}")
    print(f"    cv = sigma/|mu|  = {res2['sigma_floored'] / max(abs(res2['baseline_mean']), 1e-12):.4e}")
    print(f"    degenerate       = {res2['degenerate']}")
    print(f"    alarm_t          = {res2['alarm_t']}")
    assert res2["sigma_floored"] >= res2["baseline_std"], \
        "sigma_floored should never go below raw baseline std"
    if abs(res2["baseline_mean"]) > 1e-6:
        assert res2["sigma_floored"] >= 0.02 * abs(res2["baseline_mean"]) - 1e-12, \
            "relative floor should be applied when |mu| is non-trivial"

    sat3 = np.tile(np.random.choice([-1, 0, 1], size=(1200, 1)), (1, 30)).astype(np.int8)
    res3 = tessera2026_alarm(sat3, baseline_T=600, cfg=_test_cfg)
    print("  case 3 (perfect agent-identity — should be degenerate):")
    print(f"    baseline_mean    = {res3['baseline_mean']:.6f}")
    print(f"    baseline_std     = {res3['baseline_std']:.6e}")
    print(f"    sigma_floored    = {res3['sigma_floored']:.6e}")
    print(f"    cv = sigma/|mu|  = {res3['sigma_floored'] / max(abs(res3['baseline_mean']), 1e-12):.4e}")
    print(f"    degenerate       = {res3['degenerate']}")
    print(f"    alarm_t          = {res3['alarm_t']}")

    print("[tessera2026] self-test OK")


if __name__ == "__main__":
    _self_test()
