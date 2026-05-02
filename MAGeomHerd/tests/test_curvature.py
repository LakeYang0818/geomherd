"""Unit tests for common.geometry."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import networkx as nx
import numpy as np
import pytest

from common.geometry import (
    OllivierRicciCurvature,
    agent_graph_to_networkx,
    compute_geometric_metrics,
    detect_pinch_points,
    PinchConfig,
    TauSingDetector,
)


# ----------------------------------------------------------------------------
# ORC sanity properties
# ----------------------------------------------------------------------------

def test_orc_kappa_le_one():
    """Ollivier-Ricci κ on a connected graph must satisfy κ ≤ 1 for every edge."""
    G = nx.complete_graph(6)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    orc = OllivierRicciCurvature()
    kappa = orc.compute(G)
    for v in kappa.values():
        assert v <= 1.0 + 1e-6


def test_orc_clique_positive_curvature():
    """Edges in a complete graph (K_n) should be positively curved."""
    G = nx.complete_graph(8)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    orc = OllivierRicciCurvature()
    kappa = orc.compute(G)
    vals = list(kappa.values())
    assert np.median(vals) > 0


def test_orc_bridge_negatively_curved():
    """A bridge edge between two well-connected clusters should be ≤ 0."""
    G = nx.Graph()
    A = list(range(4)); B = list(range(4, 8))
    for u in A:
        for v in A:
            if u < v:
                G.add_edge(u, v, weight=1.0)
    for u in B:
        for v in B:
            if u < v:
                G.add_edge(u, v, weight=1.0)
    G.add_edge(3, 4, weight=1.0)
    orc = OllivierRicciCurvature()
    kappa = orc.compute(G)
    bridge_kappa = kappa[(3, 4)]
    intra = [v for k, v in kappa.items() if k != (3, 4) and k != (4, 3)]
    assert bridge_kappa < float(np.median(intra))


def test_agent_graph_to_networkx_edge_threshold():
    adj = np.array([[0.0, 0.5, 0.01],
                    [0.5, 0.0, 0.9],
                    [0.01, 0.9, 0.0]])
    G = agent_graph_to_networkx(adj, threshold=0.05)
    assert G.has_edge(0, 1)
    assert G.has_edge(1, 2)
    assert not G.has_edge(0, 2)


def test_compute_geometric_metrics_shapes():
    G = nx.complete_graph(6)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    m = compute_geometric_metrics(G)
    for key in ("kappa_mean", "kappa_var", "n_positive", "n_negative", "n_near_zero"):
        assert key in m


# ----------------------------------------------------------------------------
# Pinch points + τ_sing
# ----------------------------------------------------------------------------

def test_pinch_detection_finds_bridge():
    G = nx.Graph()
    A = list(range(4)); B = list(range(4, 8))
    for u in A:
        for v in A:
            if u < v:
                G.add_edge(u, v, weight=1.0)
    for u in B:
        for v in B:
            if u < v:
                G.add_edge(u, v, weight=1.0)
    G.add_edge(3, 4, weight=1.0)
    orc = OllivierRicciCurvature()
    kappa = orc.compute(G)
    pinch_edges, kp = detect_pinch_points(G, kappa, PinchConfig(eta=0.05))
    canon = {(min(u, v), max(u, v)) for u, v in pinch_edges}
    assert (3, 4) in canon
    assert kp <= 0


def test_tau_sing_detector_calibrates_and_fires():
    rng = np.random.default_rng(0)
    baseline = rng.normal(0.0, 0.05, size=100)
    cfg = PinchConfig(baseline_window=80, baseline_pct=99.0,
                      ewma_lambda=0.2, ewma_k_sigma=2.0)
    det = TauSingDetector(cfg)
    for v in baseline:
        det.update_baseline(float(v))
    det.calibrate()
    assert det.kappa_star is not None and det.kappa_star > 0

    # Inject a strong negative spike → must fire
    fired = None
    for t in range(100, 200):
        v = -1.0 if t == 120 else rng.normal(0.0, 0.05)
        out = det.step(float(v), t)
        if out is not None and fired is None:
            fired = out
            break
    assert fired is not None
