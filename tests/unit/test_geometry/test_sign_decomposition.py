"""Tests for geomherd.geometry.sign_decomposition."""

from __future__ import annotations

import numpy as np

from geomherd.geometry.sign_decomposition import (
    SignDecompositionConfig,
    beta_minus_trace,
    kappa_pos_mean_trace,
    sign_decompose_edges,
)


class TestSignDecomposeEdges:
    def test_partition_is_disjoint_and_covers(self) -> None:
        edges = {
            (0, 1): 0.3,
            (1, 0): 0.3,
            (1, 2): -0.5,
            (2, 1): -0.5,
            (2, 3): 0.0,
            (3, 2): 0.0,
        }
        cfg = SignDecompositionConfig(kappa_plus=0.1, kappa_minus=-0.1)
        parts = sign_decompose_edges(edges, cfg)
        assert (0, 1) in parts["positive"]
        assert (1, 2) in parts["negative"]
        assert (2, 3) in parts["zero"]
        n_total = len(parts["positive"]) + len(parts["negative"]) + len(parts["zero"])
        assert n_total == 3

    def test_thresholds_at_boundary(self) -> None:
        edges = {(0, 1): 0.1, (1, 2): -0.1}
        cfg = SignDecompositionConfig(kappa_plus=0.1, kappa_minus=-0.1)
        parts = sign_decompose_edges(edges, cfg)
        assert (0, 1) in parts["zero"]
        assert (1, 2) in parts["zero"]


class TestKappaPosMeanTrace:
    def test_trace_returns_nan_for_empty_snapshots(self) -> None:
        full = [{}, {}, {}]
        trace = kappa_pos_mean_trace(full)
        assert trace.shape == (3,)
        assert np.all(np.isnan(trace))

    def test_trace_only_averages_positive_edges_above_threshold(self) -> None:
        full = [
            {(0, 1): 0.5, (1, 0): 0.5, (1, 2): -0.2, (2, 1): -0.2,
             (0, 2): 0.05, (2, 0): 0.05}
        ]
        cfg = SignDecompositionConfig(kappa_plus=0.1, kappa_minus=-0.1)
        trace = kappa_pos_mean_trace(full, cfg)
        assert trace.shape == (1,)
        assert trace[0] == 0.5


class TestBetaMinusTrace:
    def test_trace_returns_nan_for_empty(self) -> None:
        full = [{}, {}]
        trace = beta_minus_trace(full)
        assert trace.shape == (2,)
        assert np.all(np.isnan(trace))

    def test_trace_returns_negative_fraction(self) -> None:
        edges = {(0, 1): 0.3, (1, 0): 0.3,
                 (1, 2): -0.5, (2, 1): -0.5,
                 (2, 3): -0.6, (3, 2): -0.6,
                 (0, 3): 0.05, (3, 0): 0.05}
        cfg = SignDecompositionConfig(kappa_plus=0.1, kappa_minus=-0.1)
        trace = beta_minus_trace([edges], cfg)
        assert trace[0] == 0.5
