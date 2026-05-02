"""
curvature_features.py
=====================

Re-engineered Ollivier-Ricci feature set.

Fixes the geo-dim 1 collapse observed in the v4 + real-ORC run:

    proxy ORC:  std(kappa) between/within ratio = 1.341   (strong signal)
    real  ORC:  std(kappa) between/within ratio = 0.016   (collapsed)

Root cause: Sinkhorn-regularized optimal transport smooths the
distribution of edge curvatures, which crushes its second moment. The
first moment (mean) survives; the *shape* of the distribution is what
carries the regime signal, and second-moment features are the wrong way
to read shape when the distribution has been regularized.

The Ricci-flow literature (Sandhu-Georgiou-Tannenbaum 2016;
Masum et al. 2026) suggests that neckpinch-related features survive
regularization because they depend on the *tail* of the curvature
distribution, not its center. This module emits five features designed
for that:

    geo[0]  mean_kappa            —   same as before (first moment)
    geo[1]  q10_kappa             —   10th percentile  (replaces std_kappa)
    geo[2]  neg_edge_fraction     —   |{e : kappa(e) < 0}| / |E|
    geo[3]  neckpinch_indicator   —   continuous version of eq. (7):
                                      max over edges of w(e) * max(0, -kappa(e))
    geo[4]  v_eff                 —   effective vocabulary exp(H(p_action))

All five are robust to Sinkhorn regularization. (2)-(4) also stratify
regimes monotonically in kappa/kappa_c, which (std_kappa) does not once
OT is regularized.

The public API is ``compute_geo_features(...)``; can be composed with
rolling correlation graphs from :mod:`geom_herd.geometry.cross_token_orc`.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

GEO_DIM = 5

GEO_NAMES = (
    "mean_kappa",
    "q10_kappa",
    "neg_edge_fraction",
    "neckpinch_indicator",
    "v_eff",
)


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)))


def v_effective(action_counts: np.ndarray) -> float:
    """V_eff = exp(H(p_action)) in nats."""
    c = np.asarray(action_counts, dtype=np.float64)
    s = float(c.sum())
    if s <= 0.0:
        return 1.0
    return float(np.exp(_entropy(c / s)))


def neckpinch_indicator(edge_curvature: np.ndarray, edge_weight: np.ndarray) -> float:
    k = np.asarray(edge_curvature, dtype=np.float64)
    w = np.asarray(edge_weight, dtype=np.float64)
    if k.size == 0:
        return 0.0
    return float(np.max(np.maximum(0.0, -k) * w))


def kappa_distribution_features(edge_curvature: np.ndarray) -> Dict[str, float]:
    k = np.asarray(edge_curvature, dtype=np.float64)
    if k.size == 0:
        return {"mean": 0.0, "q10": 0.0, "neg_frac": 0.0}
    return {
        "mean": float(np.mean(k)),
        "q10": float(np.quantile(k, 0.10)),
        "neg_frac": float(np.mean(k < 0.0)),
    }


def compute_geo_features(
    edge_curvature: np.ndarray,
    edge_weight: np.ndarray,
    action_counts: np.ndarray,
) -> np.ndarray:
    """5-dim geometric feature vector for one time step (order = ``GEO_NAMES``)."""
    dist = kappa_distribution_features(edge_curvature)
    neck = neckpinch_indicator(edge_curvature, edge_weight)
    v_eff = v_effective(action_counts)
    return np.array(
        [
            dist["mean"],
            dist["q10"],
            dist["neg_frac"],
            neck,
            v_eff,
        ],
        dtype=np.float32,
    )


def between_within_ratio(geo_by_regime: Dict[int, np.ndarray]) -> Dict[str, float]:
    """Between / within dispersion ratio per geo channel (regime id -> (T, 5))."""
    out: Dict[str, float] = {}
    means = {r: g.mean(axis=0) for r, g in geo_by_regime.items()}
    overall = np.stack(list(means.values()), axis=0).mean(axis=0)

    for j, name in enumerate(GEO_NAMES):
        between = float(np.mean([(means[r][j] - overall[j]) ** 2 for r in means]))
        within = float(
            np.mean([np.var(g[:, j]) for g in geo_by_regime.values() if g.shape[0] > 1])
            + 1e-12
        )
        out[name] = between / within
    return out


def _self_test() -> None:
    rng = np.random.default_rng(0)
    k_sub = rng.normal(0.25, 0.15, size=40)
    w_sub = rng.uniform(0.5, 1.0, size=40)
    act_sub = rng.multinomial(1000, [1 / 16] * 16)

    k_sup = rng.normal(-0.10, 0.05, size=40)
    w_sup = rng.uniform(0.8, 1.5, size=40)
    act_sup = rng.multinomial(1000, [0.7] + [0.3 / 15] * 15)

    g_sub = compute_geo_features(k_sub, w_sub, act_sub)
    g_sup = compute_geo_features(k_sup, w_sup, act_sup)
    assert g_sup[0] < g_sub[0], "mean_kappa must decrease under saturation"
    assert g_sup[2] > g_sub[2], "neg_edge_fraction must increase under saturation"
    assert g_sup[4] < g_sub[4], "V_eff must decrease under saturation"


if __name__ == "__main__":
    _self_test()
    print("[OK] curvature_features self-test passed")


