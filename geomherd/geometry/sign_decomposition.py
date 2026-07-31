"""Sign decomposition of the curvature spectrum into two operational scalars.

A single global mean curvature cancels the two phenomena against each other: a
tightening herd (positive) and thickening bridge structure (negative) partially
annihilate in the mean. Splitting the spectrum gives two detectors with
different precision/recall behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SignDecompositionConfig:
    kappa_plus: float = 0.1
    kappa_minus: float = -0.1


def kappa_pos_mean(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    pos = v[v > cfg.kappa_plus]
    return float(pos.mean()) if pos.size else 0.0


def beta_minus(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    return float((v < cfg.kappa_minus).mean())


def kappa_bar(vals: np.ndarray) -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else 0.0


def kappa_pos_mean_trace(curvatures, cfg=None) -> np.ndarray:
    cfg = cfg or SignDecompositionConfig()
    return np.asarray([kappa_pos_mean(v, cfg) for v in curvatures], dtype=float)


def beta_minus_trace(curvatures, cfg=None) -> np.ndarray:
    cfg = cfg or SignDecompositionConfig()
    return np.asarray([beta_minus(v, cfg) for v in curvatures], dtype=float)


def kappa_bar_trace(curvatures) -> np.ndarray:
    return np.asarray([kappa_bar(v) for v in curvatures], dtype=float)

