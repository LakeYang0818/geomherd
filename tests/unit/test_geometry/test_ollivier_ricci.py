"""Tests for geomherd.geometry.ollivier_ricci."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from geomherd.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    compute_geometric_metrics,
    has_pot,
)


class TestOllivierRicciCurvature:
    def test_alpha_must_be_in_unit_open_interval(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            OllivierRicciCurvature(alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            OllivierRicciCurvature(alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            OllivierRicciCurvature(alpha=-0.5)

    def test_method_validation(self) -> None:
        with pytest.raises(ValueError, match="method"):
            OllivierRicciCurvature(method="unknown")

    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_lp_method_smoke(self) -> None:
        G = nx.complete_graph(5)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        orc = OllivierRicciCurvature(method="lp")
        kappa = orc.compute(G)
        assert len(kappa) > 0
        assert all(np.isfinite(v) for v in kappa.values())

    def test_sinkhorn_method_smoke(self) -> None:
        G = nx.complete_graph(5)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        orc = OllivierRicciCurvature(method="sinkhorn", sinkhorn_reg=0.1)
        kappa = orc.compute(G)
        assert len(kappa) > 0

    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_complete_graph_curvature_is_positive(self) -> None:
        """A clique has highly positive ORC: every neighborhood is the same."""
        G = nx.complete_graph(8)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        orc = OllivierRicciCurvature(method="lp")
        kappa = orc.compute(G)
        kappa_vals = list(kappa.values())
        assert np.mean(kappa_vals) > 0.5, (
            f"complete graph should have strongly positive curvature; got {np.mean(kappa_vals)}"
        )

    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_barbell_bridge_edge_has_strong_negative_curvature(self) -> None:
        """The bridge edge of a barbell graph (two K4's joined by an edge)
        is the canonical negative-curvature example. The edge that connects
        the two communities should have substantially negative kappa relative
        to the within-community edges."""
        G = nx.barbell_graph(4, 0)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        orc = OllivierRicciCurvature(method="lp")
        kappa = orc.compute(G)
        bridge = (3, 4)
        intra = [(u, v) for u, v in G.edges() if (u, v) != bridge and (v, u) != bridge]
        bridge_kappa = kappa[bridge]
        intra_mean = float(np.mean([kappa[e] for e in intra]))
        assert bridge_kappa < intra_mean, (
            f"bridge edge ({bridge_kappa}) should be more negative than "
            f"intra-community mean ({intra_mean})"
        )
        assert bridge_kappa < 0.0, (
            f"bridge edge should be negative; got {bridge_kappa}"
        )

    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_curvature_is_symmetric_in_uv(self) -> None:
        G = nx.cycle_graph(6)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        orc = OllivierRicciCurvature(method="lp")
        kappa = orc.compute(G)
        for u, v in G.edges():
            assert kappa[(u, v)] == pytest.approx(kappa[(v, u)])

    def test_empty_graph_returns_empty_dict(self) -> None:
        G = nx.Graph()
        G.add_nodes_from(range(5))
        orc = OllivierRicciCurvature()
        assert orc.compute(G) == {}


class TestComputeGeometricMetrics:
    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_metrics_shape(self) -> None:
        G = nx.complete_graph(6)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        m = compute_geometric_metrics(G)
        assert "kappa_mean" in m
        assert "kappa_var" in m
        assert "kappa_distribution" in m
        assert m["n_edges"] == 15
        assert m["n_nodes"] == 6
        assert len(m["kappa_distribution"]) == 15

    def test_empty_graph_metrics(self) -> None:
        G = nx.Graph()
        G.add_nodes_from(range(3))
        m = compute_geometric_metrics(G)
        assert m["n_edges"] == 0
        assert m["n_nodes"] == 3
        assert len(m["kappa_distribution"]) == 0
        assert np.isnan(m["kappa_mean"])
