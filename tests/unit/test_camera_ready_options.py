"""Camera-ready additions: two metric alternatives and the chance-adjusted kernel."""
import numpy as np

from geomherd.geometry.agent_graph import (AgentGraphConfig, _agreement_binary,
                                           _agreement_chance_adjusted, build_agent_graph)
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature


def _clique_plus_noise(seed=0, T=100, N=12):
    rng = np.random.default_rng(seed)
    A = rng.integers(1, 4, size=(T, N))
    A[:, :6] = rng.integers(1, 4, size=(T, 1))     # six agents act as one
    return A


def test_metric_lengths_are_decreasing_in_agreement():
    W = np.array([[0, .9, .3], [.9, 0, .5], [.3, .5, 0]], dtype=float)
    for m in ("one_minus_w", "neg_log_w"):
        L = OllivierRicciCurvature(metric=m).lengths(W)
        assert L[0, 1] < L[1, 2] < L[0, 2], m          # strong agreement = short edge
        assert np.all(L[W == 0] == 0)


def test_metric_alternatives_run_on_a_graph():
    cfg = AgentGraphConfig(threshold=0.25)
    W = build_agent_graph(_clique_plus_noise(), cfg)
    for m in ("one_minus_w", "neg_log_w"):
        K = OllivierRicciCurvature(method="sinkhorn", metric=m).compute(W)
        assert np.isfinite(K[W > 0]).all(), m


def test_chance_adjusted_removes_marginal_agreement():
    rng = np.random.default_rng(1)
    T, N = 400, 10
    # independent agents that "hold" (action 1) 80% of the time agree often by chance
    A = np.where(rng.random((T, N)) < 0.8, 1, rng.integers(2, 4, size=(T, N)))
    raw = _agreement_binary(A)
    adj = _agreement_chance_adjusted(A)
    iu = np.triu_indices(N, 1)
    assert raw[iu].mean() > 0.6
    assert adj[iu].mean() < 0.05


def test_chance_adjusted_keeps_real_coordination():
    A = _clique_plus_noise()
    adj = _agreement_chance_adjusted(A)
    assert adj[:6, :6][np.triu_indices(6, 1)].min() > 0.9
    assert adj[6:, 6:][np.triu_indices(6, 1)].mean() < 0.1
