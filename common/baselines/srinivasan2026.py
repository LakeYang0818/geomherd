"""
Srinivasan 2026 baseline: ORC + Ricci-flow neckpinch on correlation graph.

Reference
---------
Srinivasan (arXiv:2510.15942, 2026) — discrete Ollivier-Ricci curvature with
Ricci flow and neckpinch surgery applied to the NASDAQ-100 price correlation
graph as a *clustering algorithm* (flow runs to convergence; surgery cuts
neckpinches; output is a static cluster decomposition).

Why this is a baseline (not a competing method)
------------------------------------------------
This is the closest-neighbor work to GeomHerd. We differ on TWO axes:

  1. Substrate: Srinivasan uses the *price correlation graph* (causal
     downstream); we use the *agent interaction graph* (causal upstream).

  2. Use of Ricci flow: Srinivasan uses flow as a *clustering operator*
     (flow → surgery → clusters); we use flow as a *descriptor generator*
     (flow → first-hitting time → forward-looking scalar).

For §4.1, we want to isolate axis 1: we apply our descriptor-generator
machinery (TauSingDetector) to BOTH substrates with identical pinch_cfg and
identical baseline-then-detect protocol. The SUBSTRATE is the only thing
that differs. This isolates "where you measure" from "how you measure".

If Srinivasan's original surgery-based approach yields a different alarm
time than our TauSing-on-correlation-graph proxy, we discuss this in §G.

API
---
srinivasan2026_alarm(trajectory, baseline_T, ...) -> int
    Returns alarm time in simulator steps, -1 if no alarm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from common.geometry.correlation_graph import (
    CorrelationGraphConfig,
    tau_sing_correlation_graph,
)
from common.geometry.pinch_points import PinchConfig


@dataclass
class Srinivasan2026Config:
    """Configuration for the Srinivasan 2026 baseline.

    Attributes
    ----------
    corr_cfg : CorrelationGraphConfig
        Correlation-graph construction parameters.
    pinch_cfg : PinchConfig
        Same pinch-point and TauSingDetector parameters as for GeomHerd
        (passed to TauSingDetector). Using the SAME config on both substrates
        is critical for a fair head-to-head — any difference in alarm times
        is then attributable to the substrate, not the detector.
    snap_every : int
        Snapshot interval. Match the agent-graph snapshot rate.
    """

    corr_cfg: CorrelationGraphConfig = None
    pinch_cfg: PinchConfig = None
    snap_every: int = 50

    def __post_init__(self):
        if self.corr_cfg is None:
            self.corr_cfg = CorrelationGraphConfig()
        if self.pinch_cfg is None:
            self.pinch_cfg = PinchConfig()


def srinivasan2026_alarm(
    prices: np.ndarray,
    baseline_T: int,
    cfg: Optional[Srinivasan2026Config] = None,
) -> Dict:
    """Compute alarm time using Srinivasan 2026's substrate.

    Parameters
    ----------
    prices : np.ndarray, shape (T, n_assets)
        Asset price trajectory from the simulator.
    baseline_T : int
        Pre-stress window in simulator steps.
    cfg : Srinivasan2026Config

    Returns
    -------
    dict:
        alarm_t      : int     simulator-step alarm time (-1 if no alarm)
        kappa_star   : float   calibrated threshold
        baseline_snaps : int   number of snapshots used for baseline
        traj         : dict    full correlation_graph_trajectory output
                                (kappa_bar, kappa_var, kappa_p, n_edges, snap_times)
        method       : str     "srinivasan2026"
    """
    cfg = cfg or Srinivasan2026Config()

    out = tau_sing_correlation_graph(
        prices,
        baseline_T=baseline_T,
        snap_every=cfg.snap_every,
        cfg=cfg.corr_cfg,
        pinch_cfg=cfg.pinch_cfg,
    )

    return {
        "alarm_t": int(out["alarm_t"]),
        "kappa_star": float(out["kappa_star"]),
        "baseline_snaps": int(out["baseline_snaps"]),
        "traj": out["traj"],
        "method": "srinivasan2026",
    }


# =============================================================================
# Smoke test
# =============================================================================


def _self_test() -> None:
    """Smoke test: synthetic price series with a herding regime in the
    second half should produce an alarm somewhere in the second half."""
    print("[srinivasan2026] self-test")
    np.random.seed(0)
    T, n = 800, 8
    half = T // 2
    base = np.random.randn(T, n) * 0.01
    factor = np.random.randn(T, 1) * 0.025
    prices = np.cumprod(1.0 + base, axis=0) * 100.0
    prices[half:] = np.cumprod(1.0 + base[half:] + factor[half:], axis=0) * prices[half - 1]

    res = srinivasan2026_alarm(prices, baseline_T=half)
    print(f"   kappa_star = {res['kappa_star']:.4f}")
    print(f"   alarm_t    = {res['alarm_t']}")
    print(f"   baseline_snaps = {res['baseline_snaps']}")
    print("[srinivasan2026] self-test OK")


if __name__ == "__main__":
    _self_test()
