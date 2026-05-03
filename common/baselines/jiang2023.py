"""
common/baselines/jiang2023.py — Jiang-Zhao-Zhang-Luo (2023) baseline.

Reference
----------
Jiang, H., Zhao, M., Zhang, Z., & Luo, T. (2023).
"Evaluating financial contagion through Ricci curvature on multivariate
 reactive point processes." Finance Research Letters, 58 (Part A), 104248.
DOI: 10.1016/j.frl.2023.104248.

This is the closest published competitor for GeomHerd's contagion-direction
claim. Jiang et al. construct a dynamic network from a multivariate
reactive (Hawkes-type) point process; treat the resulting graph's
overall Ricci curvature as the systemic-risk indicator; and demonstrate
that more negative aggregate Ricci curvature corresponds to higher risk
connectivity. They show the indicator outperforms CATFIN and the
absorption ratio on lead time and stability.

Adapted to our agent simulator
-------------------------------
For each simulator step, we model agent action arrivals as a multivariate
counting process, with self-excitation and cross-excitation kernels
estimated on a sliding window:

    λ_i(t) = μ_i + Σ_j α_ij Σ_{t_k < t} exp(-β (t - t_k))

The estimated branching matrix α (i, j) is then used as edge weights for
a dynamic graph G_t from which we compute mean Ollivier-Ricci curvature
(in the Jiang-2023 convention, this is the mean over ALL edges, NOT
sign-decomposed). The detector fires when this mean curvature crosses a
calibrated negative threshold.

Detector interface
-------------------
Conforms to the same lightweight interface used by other baselines.
Exposes `compute_alarm_t(actions, prices=None)` returning the first
simulator step at which the Jiang-2023 indicator crosses the calibrated
threshold, or None.

Implementation note
--------------------
We use a windowed empirical-correlation matrix as a tractable proxy for
the full Hawkes branching matrix. The Hawkes-fit version is more accurate
but expensive (per-window MLE on a multivariate process); the empirical
proxy preserves the structural insight (more cross-excitation among
co-trading agents → smaller curvature) at a fraction of the compute.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# Cross-excitation proxy: windowed correlation of action time series
# ----------------------------------------------------------------------------

def _cross_excitation_matrix(
    actions_window: np.ndarray,
) -> np.ndarray:
    """
    Empirical proxy for the Hawkes cross-excitation matrix:
    pearson correlation between the action streams of every agent pair.

    Args:
      actions_window: (T_w, N) signed action stream (e.g. {-1, 0, +1})

    Returns:
      (N, N) correlation matrix, diagonal zeroed.
    """
    if actions_window.ndim == 3:
        # If actions are (T_w, N, n_a) take the sum over assets
        actions_window = actions_window.sum(axis=2)
    if actions_window.ndim != 2:
        raise ValueError(f"expected (T_w, N), got shape {actions_window.shape}")

    # Standardize per-agent
    mu = actions_window.mean(axis=0, keepdims=True)
    sd = actions_window.std(axis=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    z = (actions_window - mu) / sd

    # Correlation matrix
    n = z.shape[0]
    C = (z.T @ z) / n
    np.fill_diagonal(C, 0.0)
    return C


# ----------------------------------------------------------------------------
# Approximate Ollivier-Ricci on a small dense correlation graph
# ----------------------------------------------------------------------------

def _orc_mean_dense(
    W: np.ndarray, threshold: float = 0.3, alpha: float = 0.5,
) -> float:
    """
    Mean Ollivier-Ricci curvature over edges of a dense weight matrix W.

    Sparsifies by retaining edges with |W[i,j]| > threshold, treats
    edge weight as similarity (high similarity = short distance), and
    computes a closed-form approximation of κ_OR via the lazy-walk kernel.

    For computational economy we use a degree-1 approximation:
        κ(i, j) ≈ 1 - (1 - α)² · ||μ_i - μ_j||_1
    where μ_i is the lazy-walk distribution from i. This is exact for
    bipartite-tree-like neighborhoods and an order-of-magnitude faster
    than full LP-based W_1.

    Returns NaN if no edges survive sparsification.
    """
    A = np.where(np.abs(W) > threshold, np.abs(W), 0.0)
    deg = A.sum(axis=1, keepdims=True)
    deg[deg < 1e-12] = 1.0
    P = A / deg

    n = A.shape[0]
    edges = np.argwhere(np.triu(A > 0, k=1))
    if edges.size == 0:
        return float("nan")

    mu = (1 - alpha) * P + alpha * np.eye(n)
    curvatures = np.empty(edges.shape[0], dtype=np.float64)
    for k, (i, j) in enumerate(edges):
        # L1 distance between lazy-walk distributions, normalized by |W|=1
        l1 = float(np.sum(np.abs(mu[i] - mu[j])))
        curvatures[k] = 1.0 - 0.5 * l1
    return float(np.mean(curvatures))


# ----------------------------------------------------------------------------
# Jiang-2023 trace
# ----------------------------------------------------------------------------

def jiang2023_trace(
    actions: np.ndarray,
    window: int = 100,
    stride: int = 5,
    threshold: float = 0.3,
    alpha_lazy: float = 0.5,
) -> np.ndarray:
    """
    Compute the Jiang-2023 mean-curvature trace over a simulator trajectory.

    Args:
      actions: (T, N) signed action stream OR (T, N, n_a) raw stream
      window: T_w window length
      stride: step between successive snapshots (5 = compute every 5 steps)
      threshold: edge sparsification threshold
      alpha_lazy: laziness in the lazy walk

    Returns:
      jiang_trace: (T,) trace; entries before t=window are NaN.
    """
    T = actions.shape[0]
    out = np.full(T, np.nan, dtype=np.float64)
    if T < window:
        return out

    last = float("nan")
    for t in range(window, T + 1, stride):
        win = actions[t - window:t]
        W = _cross_excitation_matrix(win)
        kappa_mean = _orc_mean_dense(W, threshold=threshold, alpha=alpha_lazy)
        last = kappa_mean
        # Forward fill from this snapshot for `stride` steps
        end = min(T, t + stride)
        out[t - 1:end] = last

    return out


# ----------------------------------------------------------------------------
# Detector class
# ----------------------------------------------------------------------------

@dataclass
class Jiang2023Detector:
    """
    Jiang et al. (2023) systemic-risk detector adapted to our simulator.

    Fires when the mean Ollivier-Ricci curvature on the empirical
    cross-excitation graph crosses below a calibrated threshold (the
    "low aggregate curvature → high contagion risk" regime documented
    by Jiang 2023).
    """
    window: int = 100
    stride: int = 5
    threshold: float = 0.3
    alpha_lazy: float = 0.5
    baseline_window: int = 200
    k_sigma: float = 2.0
    direction: str = "down"   # contagion direction by default

    def compute_trace(self, actions: np.ndarray) -> np.ndarray:
        return jiang2023_trace(
            actions,
            window=self.window,
            stride=self.stride,
            threshold=self.threshold,
            alpha_lazy=self.alpha_lazy,
        )

    def compute_alarm_t(self, actions: np.ndarray) -> Optional[int]:
        trace = self.compute_trace(actions)
        T = trace.size
        if T <= self.window + self.baseline_window:
            return None

        for t in range(self.window + self.baseline_window, T):
            base_lo = max(self.window, t - self.baseline_window)
            base = trace[base_lo:t]
            base = base[np.isfinite(base)]
            if base.size < self.baseline_window // 2:
                continue
            mu = float(np.mean(base))
            sd = float(np.std(base))
            if sd < 1e-12 or not np.isfinite(trace[t]):
                continue
            z = (trace[t] - mu) / sd
            crossed = (
                (self.direction == "down" and z <= -self.k_sigma)
                or (self.direction == "up" and z >= self.k_sigma)
            )
            if crossed:
                return int(t)
        return None


# ----------------------------------------------------------------------------
# Smoke test
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    T, N = 1000, 30

    # Subcritical: independent Bernoulli ±1 actions
    a_sub = np.where(rng.random((T, N)) < 0.5, -1, 1).astype(np.float64)

    # Supercritical: independent until t=600, then 80% buy
    a_super = np.where(rng.random((T, N)) < 0.5, -1, 1).astype(np.float64)
    herd_mask = rng.random((T - 600, N)) < 0.8
    a_super[600:] = np.where(herd_mask, 1.0, a_super[600:])

    det = Jiang2023Detector(window=100, stride=10, threshold=0.3,
                             baseline_window=150, k_sigma=2.0, direction="down")

    a_sub_alarm = det.compute_alarm_t(a_sub)
    a_super_alarm = det.compute_alarm_t(a_super)

    print(f"subcritical Jiang2023 alarm:   {a_sub_alarm}")
    print(f"supercritical Jiang2023 alarm: {a_super_alarm}  (event at t=600)")
    if a_super_alarm is not None and a_super_alarm < 600:
        print(f"  -> lead time: {600 - a_super_alarm} steps EARLY")
    elif a_super_alarm is not None:
        print(f"  -> alarm fires AFTER event by {a_super_alarm - 600} steps")
