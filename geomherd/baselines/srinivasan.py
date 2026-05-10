"""Srinivasan (2026) baseline: Ollivier-Ricci tau_sing on the correlation graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from geomherd.geometry.correlation_graph import CorrelationGraphConfig
from geomherd.geometry.ricci_flow import PinchConfig, tau_sing_correlation_graph


@dataclass
class SrinivasanConfig:
    corr_cfg: CorrelationGraphConfig = field(default_factory=CorrelationGraphConfig)
    pinch_cfg: PinchConfig = field(default_factory=PinchConfig)
    snap_every: int = 50


def srinivasan_alarm(
    prices: np.ndarray,
    baseline_T: int,
    cfg: SrinivasanConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or SrinivasanConfig()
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
        "method": "srinivasan",
    }
