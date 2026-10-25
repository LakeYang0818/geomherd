
"""Sign decomposition of the curvature spectrum into operational scalars.

A single global mean curvature cancels the two phenomena against each other: a
tightening herd (positive) and thickening bridge structure (negative) partially
annihilate in the mean. Splitting the spectrum gives detectors with different
precision/recall behaviour.

**The depth, not the fraction.** `beta_minus` is the *share* of edges below
kappa_minus; the statistic the contagion claim is actually scored on is the
*depth* of those edges, `kappa_neg_mean`. The two are not interchangeable -- the
share and the depth can move in opposite directions when a few bridges deepen
while the rest fill in -- and the depth was computed nowhere, so the contagion
number could not be reproduced from any cache.

[INVARIANT] `kappa_neg_mean` is negative and is **never** given an absolute
value. Taking |kappa| here silently reverses the channel's orientation, which
then reads as a weak detector rather than an inverted one -- the single hardest
class of bug to see in an AUROC table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SignDecompositionConfig:
    kappa_plus: float = 0.1
    kappa_minus: float = -0.1


def _clean(vals: np.ndarray) -> np.ndarray:
    v = np.asarray(vals, dtype=float)
    return v[np.isfinite(v)]


def kappa_pos_mean(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    v = _clean(vals)
    pos = v[v > cfg.kappa_plus]
    return float(pos.mean()) if pos.size else 0.0


def kappa_pos_mass(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    """Summed positive curvature per edge.

    A clique's MEAN curvature saturates with size, so the mean alone cannot see
    a herd that is growing rather than tightening. The mass can.
    """
    v = _clean(vals)
    if v.size == 0:
        return 0.0
    pos = v[v > cfg.kappa_plus]
    return float(pos.sum() / v.size)


def kappa_pos_frac(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    v = _clean(vals)
    return float((v > cfg.kappa_plus).mean()) if v.size else 0.0


def kappa_neg_mean(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    """Mean curvature of the bridge edges -- the DEPTH. Negative. Never abs().

    Returns 0.0 when no edge is below kappa_minus, which is the semantically
    right sentinel: no bridges is the calm state, and 0.0 is the least alarming
    value on a channel where lower means worse.
    """
    v = _clean(vals)
    neg = v[v < cfg.kappa_minus]
    return float(neg.mean()) if neg.size else 0.0


def kappa_neg_mass(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    """Summed negative curvature per edge: depth and count in one scalar.

    Preferred over the mean when bridges are rare, because the mean of a
    two-element set is as loud as the mean of a fifty-element one.
    """
    v = _clean(vals)
    if v.size == 0:
        return 0.0
    neg = v[v < cfg.kappa_minus]
    return float(neg.sum() / v.size)


def beta_minus(vals: np.ndarray, cfg: SignDecompositionConfig) -> float:
    v = _clean(vals)
    if v.size == 0:
        return 0.0
    return float((v < cfg.kappa_minus).mean())


def kappa_bar(vals: np.ndarray) -> float:
    v = _clean(vals)
    return float(v.mean()) if v.size else 0.0


def spectrum_scalars(vals: np.ndarray, cfg: SignDecompositionConfig | None = None,
                     suffix: str = "") -> dict:
    """Every sign-decomposition scalar from one pass over one edge set.

    Used twice per snapshot -- once over all edges and once with isolated dyads
    masked -- from the SAME curvature matrix, so the dyad guard costs nothing
    and its effect can be measured without a second geometry pass.
    """
    cfg = cfg or SignDecompositionConfig()
    v = _clean(vals)
    return {
        f"kappa_pos_mean{suffix}": kappa_pos_mean(v, cfg),
        f"kappa_pos_mass{suffix}": kappa_pos_mass(v, cfg),
        f"kappa_pos_frac{suffix}": kappa_pos_frac(v, cfg),
        f"kappa_neg_mean{suffix}": kappa_neg_mean(v, cfg),
        f"kappa_neg_mass{suffix}": kappa_neg_mass(v, cfg),
        f"beta_minus{suffix}": beta_minus(v, cfg),
        f"kappa_bar{suffix}": kappa_bar(v),
    }


def kappa_pos_mean_trace(curvatures, cfg=None) -> np.ndarray:
    cfg = cfg or SignDecompositionConfig()
    return np.asarray([kappa_pos_mean(v, cfg) for v in curvatures], dtype=float)


def beta_minus_trace(curvatures, cfg=None) -> np.ndarray:
    cfg = cfg or SignDecompositionConfig()
    return np.asarray([beta_minus(v, cfg) for v in curvatures], dtype=float)


def kappa_neg_mean_trace(curvatures, cfg=None) -> np.ndarray:
    cfg = cfg or SignDecompositionConfig()
    return np.asarray([kappa_neg_mean(v, cfg) for v in curvatures], dtype=float)


def kappa_bar_trace(curvatures) -> np.ndarray:
    return np.asarray([kappa_bar(v) for v in curvatures], dtype=float)


