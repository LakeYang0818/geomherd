"""Tests for geomherd.substrates."""

from __future__ import annotations

import numpy as np

from geomherd.substrates import CwsParams, CwsSimulator, VicsekParams, VicsekSimulator


class TestCws:
    def test_simulate_returns_expected_keys(self) -> None:
        params = CwsParams(N_noise=20, N_fund=2, n_assets=2, T=80, kappa=2.0, seed=0)
        out = CwsSimulator(params).simulate()
        for k in ("actions", "prices", "returns", "kappa_history"):
            assert k in out
        assert out["actions"].shape == (80, 20)
        assert out["prices"].shape == (81, 2)

    def test_supercritical_kappa_polarizes_actions(self) -> None:
        params_lo = CwsParams(N_noise=30, N_fund=3, n_assets=4, T=200,
                              kappa=0.5, kappa_dynamic=False, seed=1)
        params_hi = CwsParams(N_noise=30, N_fund=3, n_assets=4, T=200,
                              kappa=8.0, kappa_dynamic=False, seed=1)
        a_lo = CwsSimulator(params_lo).simulate()["actions"]
        a_hi = CwsSimulator(params_hi).simulate()["actions"]
        align_lo = float(np.mean(np.abs(a_lo[-50:].mean(axis=1))))
        align_hi = float(np.mean(np.abs(a_hi[-50:].mean(axis=1))))
        assert align_hi >= align_lo - 0.05


class TestVicsek:
    def test_simulate_returns_expected_keys(self) -> None:
        params = VicsekParams(N=50, L=8.0, T=40, eta=0.5, seed=0)
        out = VicsekSimulator(params).simulate()
        for k in ("actions", "positions", "polarization", "theta_history"):
            assert k in out
        assert out["actions"].shape == (40, 50)
        assert out["positions"].shape == (41, 50, 2)
        assert out["polarization"].shape == (40,)

    def test_low_noise_polarizes(self) -> None:
        rng_seed = 7
        params_low = VicsekParams(N=80, L=10.0, T=200, eta=0.2, seed=rng_seed)
        params_high = VicsekParams(N=80, L=10.0, T=200, eta=4.0, seed=rng_seed)
        phi_low = VicsekSimulator(params_low).simulate()["polarization"][-50:].mean()
        phi_high = VicsekSimulator(params_high).simulate()["polarization"][-50:].mean()
        assert phi_low > phi_high - 0.05

    def test_actions_in_expected_range(self) -> None:
        params = VicsekParams(N=30, L=6.0, T=20, n_action_bins=8, seed=2)
        actions = VicsekSimulator(params).simulate()["actions"]
        assert int(actions.min()) >= -4
        assert int(actions.max()) <= 4
