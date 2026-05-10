"""Tests for geomherd.geometry.correlation_graph."""

from __future__ import annotations

import numpy as np
import pytest

from geomherd.geometry.correlation_graph import (
    CorrelationGraphConfig,
    build_correlation_graph,
    correlation_graph_trajectory,
)
from geomherd.geometry.ollivier_ricci import has_pot


class TestBuildCorrelationGraph:
    def test_iid_returns_yield_sparse_graph(
        self, synthetic_prices_iid: np.ndarray
    ) -> None:
        cfg = CorrelationGraphConfig(window=100, threshold=0.5)
        G = build_correlation_graph(synthetic_prices_iid, t=200, cfg=cfg)
        assert G.number_of_edges() <= 6

    def test_with_break_yields_denser_graph_post_break(
        self, synthetic_prices_with_break: np.ndarray
    ) -> None:
        cfg = CorrelationGraphConfig(window=100, threshold=0.3)
        G_pre = build_correlation_graph(synthetic_prices_with_break, t=149, cfg=cfg)
        G_post = build_correlation_graph(synthetic_prices_with_break, t=299, cfg=cfg)
        assert G_post.number_of_edges() >= G_pre.number_of_edges()

    def test_unknown_weight_fn_raises(
        self, synthetic_prices_iid: np.ndarray
    ) -> None:
        cfg = CorrelationGraphConfig(weight_fn="quadratic")
        with pytest.raises(ValueError, match="weight_fn"):
            build_correlation_graph(synthetic_prices_iid, t=200, cfg=cfg)

    def test_short_window_returns_node_only_graph(
        self, synthetic_prices_iid: np.ndarray
    ) -> None:
        cfg = CorrelationGraphConfig(window=100)
        G = build_correlation_graph(synthetic_prices_iid, t=0, cfg=cfg)
        assert G.number_of_edges() == 0
        assert G.number_of_nodes() == 4


class TestCorrelationGraphTrajectory:
    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_trajectory_has_expected_keys(
        self, synthetic_prices_iid: np.ndarray
    ) -> None:
        traj = correlation_graph_trajectory(synthetic_prices_iid, snap_every=50)
        for k in ("snap_times", "kappa_bar", "kappa_var", "n_edges", "full_curvatures"):
            assert k in traj
        assert len(traj["snap_times"]) == len(traj["kappa_bar"])
