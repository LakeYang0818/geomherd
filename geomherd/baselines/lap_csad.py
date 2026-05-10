"""Laplacian-CSAD baseline (Huang/Gong 2023): Laplacian energy + augmented CSAD."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from geomherd.geometry.correlation_graph import (
    CorrelationGraphConfig,
    build_correlation_graph,
)


def laplacian_energy(G: nx.Graph) -> float:
    n = G.number_of_nodes()
    if n == 0 or G.number_of_edges() == 0:
        return 0.0
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    W = np.zeros((n, n))
    for u, v, data in G.edges(data=True):
        w = float(data.get("weight", 1.0))
        i, j = idx[u], idx[v]
        W[i, j] = w
        W[j, i] = w
    D = np.diag(W.sum(axis=1))
    L = D - W
    return float((L * L).sum())


def csad_series(returns: np.ndarray) -> np.ndarray:
    R = np.asarray(returns)
    if R.ndim == 1:
        R = R[:, None]
    R_mean = R.mean(axis=1, keepdims=True)
    return np.abs(R - R_mean).mean(axis=1)


def market_returns(returns: np.ndarray) -> np.ndarray:
    if returns.ndim == 1:
        return returns
    return returns.mean(axis=1)


def augmented_csad_regression(
    csad_t: np.ndarray, rm_t: np.ndarray, L_energy_t: np.ndarray,
) -> dict[str, float | int]:
    csad = np.asarray(csad_t).ravel()
    rm = np.asarray(rm_t).ravel()
    Le = np.asarray(L_energy_t).ravel()
    n = min(len(csad), len(rm), len(Le))
    csad, rm, Le = csad[:n], rm[:n], Le[:n]
    mask = np.isfinite(csad) & np.isfinite(rm) & np.isfinite(Le)
    if mask.sum() < 5:
        return {"alpha": float("nan"), "gamma1": float("nan"),
                "gamma2": float("nan"), "gamma3": float("nan"),
                "R2": float("nan"), "n_obs": int(mask.sum())}
    csad, rm, Le = csad[mask], rm[mask], Le[mask]
    X = np.column_stack([np.ones_like(csad), np.abs(rm), rm ** 2, Le])
    beta, *_ = np.linalg.lstsq(X, csad, rcond=None)
    alpha, g1, g2, g3 = beta
    pred = X @ beta
    ss_res = float(((csad - pred) ** 2).sum())
    ss_tot = float(((csad - csad.mean()) ** 2).sum() + 1e-18)
    R2 = 1.0 - ss_res / ss_tot
    return {
        "alpha": float(alpha), "gamma1": float(g1), "gamma2": float(g2),
        "gamma3": float(g3), "R2": float(R2), "n_obs": int(len(csad)),
    }


def laplacian_energy_trajectory(
    prices: np.ndarray,
    snap_every: int = 50,
    cfg: CorrelationGraphConfig | None = None,
) -> dict[str, np.ndarray]:
    cfg = cfg or CorrelationGraphConfig()
    T = prices.shape[0]
    snap_times: list[int] = []
    L_eng: list[float] = []
    for t in range(0, T, snap_every):
        G = build_correlation_graph(prices, t, cfg)
        snap_times.append(t)
        L_eng.append(laplacian_energy(G))
    return {
        "snap_times": np.asarray(snap_times, dtype=np.int64),
        "L_energy": np.asarray(L_eng, dtype=np.float64),
    }


@dataclass
class LapCsadConfig:
    corr_cfg: CorrelationGraphConfig = field(default_factory=CorrelationGraphConfig)
    snap_every: int = 50
    k_sigma: float = 3.0


def lap_csad_alarm(
    prices: np.ndarray,
    baseline_T: int,
    cfg: LapCsadConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or LapCsadConfig()

    traj = laplacian_energy_trajectory(prices, snap_every=cfg.snap_every, cfg=cfg.corr_cfg)
    snap_times = traj["snap_times"]
    L_eng = traj["L_energy"]

    if len(L_eng) == 0:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "regression": None, "traj": traj, "method": "lap_csad",
        }

    base_mask = snap_times < baseline_T
    base_vals = L_eng[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "regression": None, "traj": traj, "method": "lap_csad",
        }

    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    threshold = mu + cfg.k_sigma * sigma
    alarm_t = -1
    for i in range(len(snap_times)):
        if snap_times[i] < baseline_T:
            continue
        v = L_eng[i]
        if not np.isfinite(v):
            continue
        if v >= threshold:
            alarm_t = int(snap_times[i])
            break

    rets = np.diff(np.log(np.maximum(prices, 1e-12)), axis=0)
    csad_t = csad_series(rets)
    rm_t = market_returns(rets)
    snap_idx = np.clip(snap_times.copy() - 1, 0, len(csad_t) - 1)
    valid = snap_idx >= 0
    reg = augmented_csad_regression(
        csad_t[snap_idx[valid]], rm_t[snap_idx[valid]], L_eng[valid],
    )

    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "regression": reg,
        "traj": traj,
        "method": "lap_csad",
    }
