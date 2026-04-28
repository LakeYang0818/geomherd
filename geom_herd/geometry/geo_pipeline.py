"""
geo_pipeline.py
===============

Single coherent path from **rolling return windows** to the five
``curvature_features`` channels (mean κ, q10, negative-edge fraction,
neckpinch proxy, V_eff).

Used by Path A corpus construction, synthetic sweeps, real-data
calibration, and LLM sweeps so ORC/proxy and correlation graphs stay
aligned across experiments.
"""

from __future__ import annotations

import numpy as np

from geom_herd.geometry.cross_token_orc import (
    corr_matrix_from_window,
    compute_orc_for_graph,
    edge_list_from_corr,
)
from geom_herd.geometry.curvature_features import compute_geo_features

# Histogram for V_eff — same binning as ``experiments/04`` / paper outline.
HIST_BIN_EDGES = np.linspace(-0.05, 0.05, 17)


def geo_vector_from_corr(
    c: np.ndarray,
    hist_source: np.ndarray,
    *,
    top_k_per_node: int = 4,
    force_proxy: bool = False,
) -> np.ndarray:
    """One ``(5,)`` vector from a correlation matrix and return window."""
    edges = edge_list_from_corr(c, top_k_per_node=top_k_per_node)
    kappas, weights = compute_orc_for_graph(edges, force_proxy=force_proxy)
    hist, _ = np.histogram(np.asarray(hist_source, dtype=np.float64).ravel(), bins=HIST_BIN_EDGES)
    return compute_geo_features(kappas, weights, hist)


def geo_vector_from_window(
    returns_win: np.ndarray,
    *,
    top_k_per_node: int = 4,
    force_proxy: bool = False,
) -> np.ndarray:
    """Convenience: standardized correlation on ``returns_win`` → ``(5,)`` geo row."""
    c = corr_matrix_from_window(returns_win)
    return geo_vector_from_corr(c, returns_win, top_k_per_node=top_k_per_node, force_proxy=force_proxy)


def extract_geo_features_timeseries(
    returns: np.ndarray,
    window: int,
    *,
    top_k_per_node: int = 4,
    force_proxy: bool = False,
) -> np.ndarray:
    """Per timestep ``t``, geo features from ``returns[t-window+1 : t+1]`` (inclusive).

    Rows ``0 .. window-2`` are zeros (insufficient history). Meaningful rows
    start once the window has at least 5 samples (same guard as legacy corpus).
    """
    t_total, _n = returns.shape
    feats = np.zeros((t_total, 5), dtype=np.float32)
    for t in range(t_total):
        lo = max(0, t - window + 1)
        win = returns[lo : t + 1]
        if win.shape[0] < 5:
            continue
        feats[t] = geo_vector_from_window(
            win,
            top_k_per_node=top_k_per_node,
            force_proxy=force_proxy,
        )
    return feats


def rolling_mean_kappa(
    returns: np.ndarray,
    window: int,
    *,
    top_k_per_node: int = 4,
    force_proxy: bool = False,
) -> np.ndarray:
    """``kappa_bar(t) = geo[:, 0]`` — first channel only, shape ``(T,)``."""
    return extract_geo_features_timeseries(
        returns,
        window,
        top_k_per_node=top_k_per_node,
        force_proxy=force_proxy,
    )[:, 0].astype(np.float64)


__all__ = [
    "HIST_BIN_EDGES",
    "extract_geo_features_timeseries",
    "geo_vector_from_corr",
    "geo_vector_from_window",
    "rolling_mean_kappa",
]


