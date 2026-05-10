"""curvature_features.py ====================="""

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
