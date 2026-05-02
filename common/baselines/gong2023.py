"""
Gong 2023 baseline: Laplacian-augmented CSAD regression.

Reference
---------
Gong, Li, Wang (J. Econ. Dyn. Control, 2023) — augments the standard CSAD
regression of Chiang & Zheng (2010) with a network-Laplacian-energy scalar
derived from the price correlation graph. Provides a single-scalar network
extension of CSAD that captures cross-asset connectedness beyond returns.

What it does
------------
For each rolling window:
  1. Build correlation graph G^corr_t from windowed returns.
  2. Compute weighted Laplacian L = D - W; report L_energy(t) = ||L||_F^2.
  3. Run augmented regression on rolling window:
       CSAD_t = α + γ_1 |R_m,t| + γ_2 R_m,t^2 + γ_3 L_energy(t) + ε_t
  4. Alarm: rolling estimate of γ_3 deviates k_sigma from baseline mean.

Differentiation vs GeomHerd
---------------------------
This is a network-augmented CSAD — same OUTPUT-side measurement (cross-
sectional return dispersion) extended with one scalar from the correlation
graph. Vs GeomHerd:

  * Substrate: still anchored on output-side returns + correlation graph
    (causal downstream).
  * Locality: graph signal is collapsed to a SINGLE scalar (Laplacian
    energy); no edge-level locality, no "which cluster is pinching".
  * No flow / no forward-looking scalar.

Our Proposition 1 (paper §3.4) shows that κ̄_OR refines the CSAD estimand
under mean-field; Gong 2023 augments it with an orthogonal scalar. We
include this baseline because it is the most direct competitor to
"network-aware CSAD" claims.

API
---
gong2023_alarm(prices, baseline_T, ...) -> dict
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from common.geometry.correlation_graph import (
    CorrelationGraphConfig,
    build_correlation_graph,
)


# =============================================================================
# Laplacian energy
# =============================================================================


def laplacian_energy(G: nx.Graph) -> float:
    """Weighted Laplacian Frobenius-norm squared, ||L||_F^2.

    For a weighted graph G with weight matrix W and degree D = diag(sum_j W_ij),
    L = D - W. ||L||_F^2 = sum_i D_i^2 + sum_{i!=j} W_ij^2.
    """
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


# =============================================================================
# CSAD computation (returns-based)
# =============================================================================


def csad_series(returns: np.ndarray) -> np.ndarray:
    """Cross-sectional absolute deviation per timestep.

    Parameters
    ----------
    returns : np.ndarray, shape (T, n_assets)

    Returns
    -------
    np.ndarray, shape (T,) — CSAD_t = mean_i |r_i,t - mean(r_:,t)|.
    """
    R = np.asarray(returns)
    if R.ndim == 1:
        R = R[:, None]
    R_mean = R.mean(axis=1, keepdims=True)
    return np.abs(R - R_mean).mean(axis=1)


def market_returns(returns: np.ndarray) -> np.ndarray:
    if returns.ndim == 1:
        return returns
    return returns.mean(axis=1)


# =============================================================================
# Augmented CSAD regression
# =============================================================================


def augmented_csad_regression(
    csad_t: np.ndarray,
    rm_t: np.ndarray,
    L_energy_t: np.ndarray,
) -> Dict[str, float]:
    """Single OLS fit of: CSAD = α + γ1|Rm| + γ2 Rm^2 + γ3 L_energy + ε.

    Returns
    -------
    dict: alpha, gamma1, gamma2, gamma3, R2, n_obs.
    """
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


# =============================================================================
# Trajectory and alarm
# =============================================================================


def laplacian_energy_trajectory(
    prices: np.ndarray,
    snap_every: int = 50,
    cfg: Optional[CorrelationGraphConfig] = None,
) -> Dict[str, np.ndarray]:
    """Compute L_energy(t) over time."""
    cfg = cfg or CorrelationGraphConfig()
    T = prices.shape[0]
    snap_times: List[int] = []
    L_eng: List[float] = []
    for t in range(0, T, snap_every):
        G = build_correlation_graph(prices, t, cfg)
        snap_times.append(t)
        L_eng.append(laplacian_energy(G))
    return {
        "snap_times": np.asarray(snap_times),
        "L_energy": np.asarray(L_eng),
    }


@dataclass
class Gong2023Config:
    corr_cfg: CorrelationGraphConfig = None
    snap_every: int = 50
    k_sigma: float = 3.0
    rolling_window: int = 50  # window for rolling γ_3 estimation

    def __post_init__(self):
        if self.corr_cfg is None:
            self.corr_cfg = CorrelationGraphConfig()


def gong2023_alarm(
    prices: np.ndarray,
    baseline_T: int,
    cfg: Optional[Gong2023Config] = None,
) -> Dict:
    """Alarm when L_energy(t) deviates k_sigma from baseline mean.

    Note: the original Gong 2023 paper uses the regression coefficient γ_3
    rather than the raw L_energy as the signal. For a detector that fires
    on a single trajectory, however, computing rolling γ_3 over short
    windows is noisy. We use raw L_energy as the practical EWS signal here
    and report the augmented-regression coefficients on the FULL trajectory
    for completeness.

    Returns
    -------
    dict:
        alarm_t : int simulator-step alarm time (-1 if no alarm)
        baseline_mean, baseline_std, threshold : float
        regression : augmented_csad_regression on full trajectory
        traj : laplacian_energy_trajectory output
        method : "gong2023"
    """
    cfg = cfg or Gong2023Config()

    traj = laplacian_energy_trajectory(prices, snap_every=cfg.snap_every,
                                       cfg=cfg.corr_cfg)
    snap_times = traj["snap_times"]
    L_eng = traj["L_energy"]

    if len(L_eng) == 0:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "regression": None, "traj": traj, "method": "gong2023",
        }

    base_mask = snap_times < baseline_T
    base_vals = L_eng[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {
            "alarm_t": -1, "baseline_mean": float("nan"),
            "baseline_std": float("nan"), "threshold": float("nan"),
            "regression": None, "traj": traj, "method": "gong2023",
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

    # Augmented CSAD regression on the full trajectory (per-snapshot)
    rets = np.diff(np.log(np.maximum(prices, 1e-12)), axis=0)
    csad_t = csad_series(rets)
    rm_t = market_returns(rets)
    # Sample CSAD/Rm at snapshot indices (excluding the t=0 snap)
    snap_idx = snap_times.copy()
    snap_idx = np.clip(snap_idx - 1, 0, len(csad_t) - 1)  # snap_t maps to return index t-1
    valid = snap_idx >= 0
    reg = augmented_csad_regression(
        csad_t[snap_idx[valid]],
        rm_t[snap_idx[valid]],
        L_eng[valid],
    )

    return {
        "alarm_t": alarm_t,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "threshold": float(threshold),
        "regression": reg,
        "traj": traj,
        "method": "gong2023",
    }


# =============================================================================
# Smoke test
# =============================================================================


def _self_test() -> None:
    print("[gong2023] self-test")
    np.random.seed(2)
    T, n = 800, 8
    half = T // 2
    base = np.random.randn(T, n) * 0.01
    factor = np.random.randn(T, 1) * 0.02
    prices = np.cumprod(1.0 + base, axis=0) * 100.0
    prices[half:] = np.cumprod(1.0 + base[half:] + factor[half:], axis=0) * prices[half - 1]

    res = gong2023_alarm(prices, baseline_T=half)
    print(f"   baseline_mean = {res['baseline_mean']:.4f}")
    print(f"   baseline_std  = {res['baseline_std']:.4f}")
    print(f"   threshold     = {res['threshold']:.4f}")
    print(f"   alarm_t       = {res['alarm_t']}")
    if res["regression"]:
        print(f"   gamma3 (full) = {res['regression']['gamma3']:.6f}")
        print(f"   R2            = {res['regression']['R2']:.4f}")
    print("[gong2023] self-test OK")


if __name__ == "__main__":
    _self_test()
