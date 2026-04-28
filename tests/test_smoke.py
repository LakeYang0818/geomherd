"""Smoke tests for geom_herd core (no optional ML stack required)."""

from __future__ import annotations

from dataclasses import replace

import networkx as nx
import numpy as np

import geom_herd
from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams
from geom_herd.geometry.curvature import OllivierRicciCurvature, compute_geometric_metrics
from geom_herd.tokenizer.hierarchical_vq import effective_vocabulary


def test_package_version() -> None:
    assert geom_herd.__version__ == "0.1.0"


def test_ollivier_ricci_on_triangle() -> None:
    """Small graph: OR pipeline runs without error."""
    G = nx.Graph()
    G.add_edge(0, 1, weight=1.0)
    G.add_edge(1, 2, weight=1.0)
    G.add_edge(0, 2, weight=1.0)
    orc = OllivierRicciCurvature(alpha=0.5, method="sinkhorn")
    curvs = orc.compute(G)
    assert len(curvs) >= 3
    m = compute_geometric_metrics(G, orc)
    assert "kappa_mean" in m
    assert np.isfinite(m["kappa_mean"])


def test_curvature_features_monotonicity() -> None:
    from geom_herd.geometry.curvature_features import _self_test

    _self_test()


def test_geo_pipeline_timeseries_shape() -> None:
    from geom_herd.geometry.geo_pipeline import extract_geo_features_timeseries

    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, size=(40, 5)).astype(np.float64)
    g = extract_geo_features_timeseries(r, window=12, force_proxy=True)
    assert g.shape == (40, 5)
    assert np.isfinite(g[20:]).all()


def test_on_vector_abm_step() -> None:
    """Incremental ``step()`` matches one row of ``simulate()``."""
    p = OnVectorABMParams(
        N_noise=40,
        N_fund=4,
        n_assets=4,
        T=5,
        kappa=2.0,
        kappa_dynamic=False,
        seed=7,
        n_metropolis_steps=2,
    )
    m1 = OnVectorABM(replace(p))
    m2 = OnVectorABM(replace(p))
    for _ in range(5):
        m1.step()
    out = m2.simulate()
    np.testing.assert_allclose(m1.return_history, out["returns"], rtol=1e-10, atol=1e-10)


def test_effective_vocabulary() -> None:
    tokens = np.array([0, 1, 1, 2, 2, 2])
    v = effective_vocabulary(tokens, n_tokens=8)
    assert v >= 1.0

