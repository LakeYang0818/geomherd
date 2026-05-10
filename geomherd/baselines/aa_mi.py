"""Tessera (2026) action-action mutual information probe."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph


def _mi_discrete(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return 0.0
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    _, ix = np.unique(x, return_inverse=True)
    _, iy = np.unique(y, return_inverse=True)
    Kx, Ky = ix.max() + 1, iy.max() + 1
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
    cfg: AgentGraphConfig | None = None,
) -> tuple[float, int]:
    cfg = cfg or AgentGraphConfig()
    G = build_agent_graph(actions, t, cfg)
    if G.number_of_edges() < 1:
        return float("nan"), 0
    start = max(0, t - cfg.window + 1)
    end = t + 1
    if start >= end:
        return float("nan"), 0
    aw = actions[start:end]
    mi_vals: list[float] = []
    for u, v in G.edges():
        mi_vals.append(_mi_discrete(aw[:, u], aw[:, v]))
    if not mi_vals:
        return float("nan"), 0
    return float(np.mean(mi_vals)), len(mi_vals)


def aa_mi_trajectory(
    actions: np.ndarray,
    snap_every: int = 50,
    cfg: AgentGraphConfig | None = None,
) -> dict[str, np.ndarray]:
    cfg = cfg or AgentGraphConfig()
    T = actions.shape[0]
    snap_times: list[int] = []
    aa_mi: list[float] = []
    n_edges: list[int] = []
    for t in range(0, T, snap_every):
        m, ne = aa_mi_snapshot(actions, t, cfg)
        snap_times.append(t)
        aa_mi.append(m)
        n_edges.append(ne)
    return {
        "snap_times": np.asarray(snap_times, dtype=np.int64),
        "aa_mi": np.asarray(aa_mi, dtype=np.float64),
        "n_edges": np.asarray(n_edges, dtype=np.int64),
    }


@dataclass
class AaMiConfig:
    agent_cfg: AgentGraphConfig = field(default_factory=AgentGraphConfig)
    snap_every: int = 50
    k_sigma: float = 2.0
    direction: str = "up"


def aa_mi_alarm(
    actions: np.ndarray,
    baseline_T: int,
    cfg: AaMiConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or AaMiConfig()
    traj = aa_mi_trajectory(actions, snap_every=cfg.snap_every, cfg=cfg.agent_cfg)
    snap_times = traj["snap_times"]
    aa_mi = traj["aa_mi"]
    base_mask = snap_times < baseline_T
    base_vals = aa_mi[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "traj": traj, "method": "aa_mi",
        }

    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    threshold = mu + cfg.k_sigma * sigma if cfg.direction == "up" else mu - cfg.k_sigma * sigma
    alarm_t = -1
    for i, t in enumerate(snap_times):
        if t < baseline_T or not np.isfinite(aa_mi[i]):
            continue
        crossed = (cfg.direction == "up" and aa_mi[i] >= threshold) or \
                  (cfg.direction == "down" and aa_mi[i] <= threshold)
        if crossed:
            alarm_t = int(t); break
    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "traj": traj,
        "method": "aa_mi",
    }
