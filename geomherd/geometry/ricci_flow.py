"""Discrete Ricci flow used as a forecast operator.

w <- w (1 - eps * kappa): positively curved (intra-clique) edges contract,
negatively curved (bridge) edges stretch. tau_sing is the first iteration at
which a neckpinch appears when the flow is run forward from the *current*
graph -- a time-to-collapse estimate, not a segmentation of history.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature


@dataclass
class RicciFlowConfig:
    eps: float = 0.1
    max_iter: int = 30
    neck_kappa: float = 0.05
    weight_sigma: float = 2.0


def ricci_flow_step(W: np.ndarray, K: np.ndarray, eps: float) -> np.ndarray:
    Wn = W * (1.0 - eps * np.nan_to_num(K, nan=0.0))
    Wn = np.clip(Wn, 0.0, None)
    np.fill_diagonal(Wn, 0.0)
    return Wn


def tau_sing(W: np.ndarray, cfg: RicciFlowConfig | None = None,
             orc: OllivierRicciCurvature | None = None) -> float:
    """Iterations until the first neckpinch; max_iter when none forms."""
    cfg = cfg or RicciFlowConfig()
    orc = orc or OllivierRicciCurvature()
    Wc = np.asarray(W, dtype=float).copy()
    for s in range(1, cfg.max_iter + 1):
        if not np.any(Wc > 0):
            return float(s)
        K = orc.compute(Wc)
        iu = np.triu_indices(Wc.shape[0], 1)
        w = Wc[iu]
        k = K[iu]
        m = np.isfinite(k) & (w > 0)
        if not np.any(m):
            return float(s)
        heavy = w[m] > (w[m].mean() + cfg.weight_sigma * w[m].std())
        pinch = (np.abs(k[m]) < cfg.neck_kappa) & heavy
        if np.any(pinch):
            return float(s)
        Wc = ricci_flow_step(Wc, K, cfg.eps)
    return float(cfg.max_iter)


def tau_sing_trace(graphs, cfg=None, orc=None) -> np.ndarray:
    return np.asarray([tau_sing(W, cfg, orc) for W in graphs], dtype=float)

