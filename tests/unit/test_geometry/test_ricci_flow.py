"""Tests for geomherd.geometry.ricci_flow."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from geomherd.geometry.ollivier_ricci import has_pot
from geomherd.geometry.ricci_flow import (
    PinchConfig,
    RicciFlow,
    RicciFlowConfig,
    TauSingDetector,
    detect_pinch_points,
    tau_sing_agent_graph,
)


@pytest.mark.skipif(not has_pot(), reason="POT not installed")
class TestRicciFlow:
    def test_step_preserves_node_count(self) -> None:
        G = nx.barbell_graph(4, 0)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        flow = RicciFlow(RicciFlowConfig(epsilon=0.1, max_iter=5))
        H = flow.step(G)
        assert H.number_of_nodes() == G.number_of_nodes()

    def test_step_keeps_weights_positive(self) -> None:
        G = nx.complete_graph(5)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        flow = RicciFlow(RicciFlowConfig(epsilon=0.5))
        H = flow.step(G)
        for u, v in H.edges():
            assert H[u][v]["weight"] > 0


class TestDetectPinchPoints:
    def test_empty_curvature_returns_inf(self) -> None:
        G = nx.Graph()
        edges, kp = detect_pinch_points(G, {})
        assert edges == []
        assert kp == float("inf")

    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_barbell_has_pinch_at_bridge(self) -> None:
        from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
        G = nx.barbell_graph(5, 0)
        for u, v in G.edges():
            G[u][v]["weight"] = 1.0
        kappa = OllivierRicciCurvature().compute(G)
        edges, kp = detect_pinch_points(G, kappa, PinchConfig(eta=0.05))
        assert kp < 0.0


class TestTauSingDetector:
    def test_calibrate_requires_baseline(self) -> None:
        det = TauSingDetector()
        with pytest.raises(RuntimeError, match="baseline"):
            det.calibrate()

    def test_step_requires_calibration(self) -> None:
        det = TauSingDetector()
        det.update_baseline(0.5)
        with pytest.raises(RuntimeError, match="calibrate"):
            det.step(0.0, 0)

    def test_alarm_fires_on_negative_excursion(self) -> None:
        det = TauSingDetector(PinchConfig(baseline_pct=99.0, ewma_lambda=0.1))
        for v in [0.5, 0.6, 0.4, 0.55, 0.45, 0.5, 0.6]:
            det.update_baseline(v)
        det.calibrate()
        alarm = None
        for t, v in enumerate([0.5, 0.4, -2.0], start=10):
            alarm = det.step(v, t)
            if alarm is not None:
                break
        assert alarm is not None


@pytest.mark.skipif(not has_pot(), reason="POT not installed")
def test_tau_sing_agent_graph_smoke(
    synthetic_actions_supercritical: np.ndarray,
) -> None:
    out = tau_sing_agent_graph(
        synthetic_actions_supercritical,
        baseline_T=200,
        snap_every=50,
    )
    assert "alarm_t" in out
    assert "kappa_star" in out
    assert "baseline_snaps" in out
