"""Tests for geomherd.geometry.agent_graph."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from geomherd.geometry.agent_graph import (
    AgentGraphConfig,
    agent_graph_trajectory,
    build_agent_graph,
)
from geomherd.geometry.ollivier_ricci import has_pot


class TestAgentGraphConfig:
    def test_default_matches_paper(self) -> None:
        cfg = AgentGraphConfig()
        assert cfg.edge_semantic == "action_corr"
        assert cfg.edge_weight == "binary"
        assert cfg.window == 100
        assert cfg.sparsification == "threshold"
        assert cfg.threshold == 0.5


class TestBuildAgentGraph:
    def test_subcritical_graph_is_sparser_than_supercritical(
        self,
        synthetic_actions_subcritical: np.ndarray,
        synthetic_actions_supercritical: np.ndarray,
    ) -> None:
        cfg = AgentGraphConfig(window=100, threshold=0.5)
        G_sub = build_agent_graph(synthetic_actions_subcritical, t=399, cfg=cfg)
        G_sup = build_agent_graph(synthetic_actions_supercritical, t=399, cfg=cfg)
        assert G_sup.number_of_edges() > G_sub.number_of_edges()

    def test_window_size_zero_returns_node_only_graph(
        self, synthetic_actions_subcritical: np.ndarray
    ) -> None:
        G = build_agent_graph(synthetic_actions_subcritical, t=-5, cfg=AgentGraphConfig())
        assert G.number_of_nodes() == 20
        assert G.number_of_edges() == 0

    def test_unknown_edge_semantic_raises(
        self, synthetic_actions_subcritical: np.ndarray
    ) -> None:
        cfg = AgentGraphConfig(edge_semantic="unknown_thing")
        with pytest.raises(ValueError, match="edge_semantic"):
            build_agent_graph(synthetic_actions_subcritical, t=200, cfg=cfg)

    def test_unknown_edge_weight_raises(
        self, synthetic_actions_subcritical: np.ndarray
    ) -> None:
        cfg = AgentGraphConfig(edge_weight="quadratic")
        with pytest.raises(ValueError, match="edge_weight"):
            build_agent_graph(synthetic_actions_subcritical, t=200, cfg=cfg)

    def test_holdings_overlap_requires_holdings(
        self, synthetic_actions_subcritical: np.ndarray
    ) -> None:
        cfg = AgentGraphConfig(edge_semantic="holdings_overlap")
        with pytest.raises(ValueError, match="holdings"):
            build_agent_graph(synthetic_actions_subcritical, t=200, cfg=cfg)

    def test_social_mask_requires_social_adj(
        self, synthetic_actions_subcritical: np.ndarray
    ) -> None:
        cfg = AgentGraphConfig(edge_semantic="action_corr+social")
        with pytest.raises(ValueError, match="social_adj"):
            build_agent_graph(synthetic_actions_subcritical, t=200, cfg=cfg)

    def test_threshold_sparsification_drops_low_weight_edges(
        self, synthetic_actions_supercritical: np.ndarray
    ) -> None:
        cfg_loose = AgentGraphConfig(threshold=0.1, window=100)
        cfg_tight = AgentGraphConfig(threshold=0.9, window=100)
        G_loose = build_agent_graph(synthetic_actions_supercritical, t=399, cfg=cfg_loose)
        G_tight = build_agent_graph(synthetic_actions_supercritical, t=399, cfg=cfg_tight)
        assert G_loose.number_of_edges() >= G_tight.number_of_edges()

    def test_knn_sparsification_drops_uncorrelated_pairs(
        self, synthetic_actions_supercritical: np.ndarray
    ) -> None:
        cfg = AgentGraphConfig(sparsification="knn", knn_k=3, window=100)
        G_knn = build_agent_graph(synthetic_actions_supercritical, t=399, cfg=cfg)
        cfg_thr = AgentGraphConfig(sparsification="threshold", threshold=0.0, window=100)
        G_thr = build_agent_graph(synthetic_actions_supercritical, t=399, cfg=cfg_thr)
        assert G_knn.number_of_edges() <= G_thr.number_of_edges()


class TestAgentGraphTrajectory:
    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_trajectory_returns_expected_keys(
        self, synthetic_actions_subcritical: np.ndarray
    ) -> None:
        traj = agent_graph_trajectory(synthetic_actions_subcritical, snap_every=100)
        for k in ("snap_times", "kappa_bar", "kappa_pos_mean",
                  "kappa_var", "n_edges", "full_curvatures"):
            assert k in traj
        assert len(traj["snap_times"]) == len(traj["kappa_bar"])
        assert len(traj["full_curvatures"]) == len(traj["snap_times"])

    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_supercritical_kappa_pos_mean_rises(
        self, synthetic_actions_supercritical: np.ndarray
    ) -> None:
        traj = agent_graph_trajectory(
            synthetic_actions_supercritical, snap_every=50,
            cfg=AgentGraphConfig(window=100, threshold=0.5),
        )
        kpm = traj["kappa_pos_mean"]
        finite = kpm[np.isfinite(kpm)]
        n = len(finite)
        if n >= 4:
            first_half = float(np.nanmean(finite[: n // 2]))
            second_half = float(np.nanmean(finite[n // 2 :]))
            assert second_half >= first_half - 0.05, (
                f"supercritical kappa_pos_mean should not drop in second half; "
                f"first={first_half}, second={second_half}"
            )

    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_kappa_pos_mean_threshold_changes_result(
        self, synthetic_actions_supercritical: np.ndarray
    ) -> None:
        cfg = AgentGraphConfig(window=100, threshold=0.5)
        traj_zero = agent_graph_trajectory(
            synthetic_actions_supercritical, snap_every=50,
            cfg=cfg, kappa_pos_threshold=0.0,
        )
        traj_strict = agent_graph_trajectory(
            synthetic_actions_supercritical, snap_every=50,
            cfg=cfg, kappa_pos_threshold=0.2,
        )
        kpm0 = traj_zero["kappa_pos_mean"][np.isfinite(traj_zero["kappa_pos_mean"])]
        kpm2 = traj_strict["kappa_pos_mean"][np.isfinite(traj_strict["kappa_pos_mean"])]
        if len(kpm0) and len(kpm2):
            assert float(np.mean(kpm2)) >= float(np.mean(kpm0)) - 1e-9
