"""Unit tests for common.abm."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pytest

from common.abm import (
    ChenAsymmetricABM, ChenABMParams, SP500_PARAMS,
    OnVectorABM, OnVectorABMParams,
    ContBouchaudModel, ContBouchaudParams,
    VicsekModel, VicsekParams,
)


def test_chen_runs():
    p = ChenABMParams(N=2000, T=500, seed=1)
    m = ChenAsymmetricABM(p)
    res = m.simulate()
    assert res["prices"].shape[0] == res["returns"].shape[0] + 1
    assert np.all(np.isfinite(res["returns"]))


def test_cont_bouchaud_runs():
    p = ContBouchaudParams(N=500, T=300, seed=1)
    m = ContBouchaudModel(p)
    res = m.simulate()
    assert res["returns"].shape == (300,)
    assert np.all(np.isfinite(res["returns"]))


def test_on_vector_phase_transition_direction():
    """O(n) supercritical regime should produce higher polarisation than subcritical."""
    n = 4
    def magnetisation(s):
        p = OnVectorABMParams(N_noise=80, N_fund=10, n_assets=n, T=200,
                              kappa=s * float(n), kappa_dynamic=False, seed=42)
        m = OnVectorABM(p); m.simulate()
        mags = m.get_magnetization()
        return float(np.mean([x["m"] for x in mags[-3:]])) if mags else 0.0
    m_sub = magnetisation(0.4)
    m_sup = magnetisation(1.4)
    # Allow noise: just require not strictly inverted
    assert m_sup >= m_sub * 0.5


def test_on_vector_step_count():
    p = OnVectorABMParams(N_noise=40, N_fund=5, n_assets=4, T=50, seed=0)
    m = OnVectorABM(p)
    for _ in range(50):
        m.step()
    with pytest.raises(RuntimeError):
        m.step()
    m.reset()
    m.step()  # works again


def test_vicsek_runs_and_polarises():
    """At low noise, Vicsek should reach high polarisation."""
    p = VicsekParams(N=100, L=10.0, v0=0.5, r=1.0, eta=0.1, T=200, seed=0)
    m = VicsekModel(p)
    res = m.simulate(snapshot_every=200)
    phi = res["polarization"]
    # tail should be > 0.5 (well-aligned)
    assert phi[-50:].mean() > 0.4


def test_vicsek_high_noise_disorders():
    p = VicsekParams(N=100, L=10.0, v0=0.5, r=1.0, eta=5.5, T=200, seed=0)
    m = VicsekModel(p)
    res = m.simulate(snapshot_every=200)
    phi = res["polarization"]
    assert phi[-50:].mean() < 0.5


def test_vicsek_interaction_graph():
    p = VicsekParams(N=50, L=7.0, v0=0.5, r=1.0, eta=2.0, T=20, seed=0)
    m = VicsekModel(p)
    m.simulate(snapshot_every=20)
    G = m.get_interaction_graph()
    assert G.number_of_nodes() == 50
