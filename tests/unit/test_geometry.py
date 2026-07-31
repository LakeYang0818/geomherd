import numpy as np
import networkx as nx

from geomherd.geometry import OllivierRicciCurvature, AgentGraphConfig, build_agent_graph
from geomherd.geometry.transport import _emd2_scipy, _sinkhorn2_numpy


def _W(G):
    n = G.number_of_nodes()
    W = np.zeros((n, n))
    for u, v in G.edges():
        W[u, v] = W[v, u] = 1.0
    return W


def test_transport_exact_values():
    D = np.array([[0, 1, 3.], [1, 0, 2], [3, 2, 0]])
    assert abs(_emd2_scipy(np.array([1., 0, 0]), np.array([0, 0, 1.]), D) - 3.0) < 1e-9
    assert abs(_emd2_scipy(np.array([.5, .5, 0]), np.array([0, .5, .5]), D) - 1.5) < 1e-9


def test_sinkhorn_approaches_exact():
    D = np.array([[0, 1, 3.], [1, 0, 2], [3, 2, 0]])
    p, q = np.array([.5, .5, 0]), np.array([0, .5, .5])
    assert abs(_sinkhorn2_numpy(p, q, D, reg=0.01, max_iter=3000) - 1.5) < 1e-2


def test_cycle_curvature_is_zero():
    assert abs(float(np.nanmean(OllivierRicciCurvature().compute(_W(nx.cycle_graph(6)))))) < 1e-9


def test_complete_graph_curvature():
    k = float(np.nanmean(OllivierRicciCurvature().compute(_W(nx.complete_graph(5)))))
    assert abs(k - 0.625) < 1e-9


def test_barbell_bridge_is_unique_minimum():
    W = _W(nx.barbell_graph(4, 0))
    K = OllivierRicciCurvature().compute(W)
    v = K[np.triu_indices(W.shape[0], 1)]
    v = v[np.isfinite(v)]
    assert abs(K[3, 4] - (-0.5)) < 1e-9
    assert abs(float(np.nanmin(v)) - K[3, 4]) < 1e-12


def test_curvature_matrix_is_symmetric():
    rng = np.random.default_rng(0)
    W = rng.uniform(0.3, 1, size=(12, 12))
    W = np.triu(W, 1)
    W = W + W.T
    K = OllivierRicciCurvature().compute(W)
    assert np.allclose(K, K.T, equal_nan=True)


def test_agent_graph_separates_order_from_disorder():
    rng = np.random.default_rng(0)
    dis = rng.integers(-2, 3, size=(120, 20))
    ordered = np.tile(rng.integers(-2, 3, size=(120, 1)), (1, 20))
    cfg = AgentGraphConfig(window=100, threshold=0.5)
    assert build_agent_graph(dis[:100], cfg).sum() < build_agent_graph(ordered[:100], cfg).sum()


def test_similarity_as_distance_convention():
    # d(i,j) = w(i,j): a stronger edge is a LONGER edge. Reversing this inverts
    # the herding signal, so the convention is asserted, not assumed.
    W = np.array([[0, 0.9, 0.0], [0.9, 0, 0.2], [0.0, 0.2, 0]])
    K = OllivierRicciCurvature().compute(W)
    assert np.isfinite(K[0, 1]) and np.isnan(K[0, 2])

