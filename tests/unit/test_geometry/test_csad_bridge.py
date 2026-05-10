"""Tests for geomherd.geometry.csad_bridge."""

from __future__ import annotations

import numpy as np
import pytest

from geomherd.geometry.csad_bridge import csad_kappa_consistency, csad_measure


class TestCsadMeasure:
    def test_returns_expected_keys(self) -> None:
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0, 0.01, size=(100, 5))
        out = csad_measure(returns)
        assert "csad" in out
        assert "market_return" in out
        assert out["csad"].shape == (100,)
        assert out["market_return"].shape == (100,)

    def test_zero_dispersion_when_all_returns_equal(self) -> None:
        returns = np.ones((50, 6)) * 0.01
        out = csad_measure(returns)
        assert np.allclose(out["csad"], 0.0)

    def test_one_d_input_raises(self) -> None:
        with pytest.raises(ValueError, match="2D"):
            csad_measure(np.zeros(10))


class TestCsadKappaConsistency:
    def test_kappa_one_gives_zero_csad(self) -> None:
        kappa_bar = np.array([1.0, 1.0, 1.0])
        pred = csad_kappa_consistency(kappa_bar, sigma_xi=1.0)
        assert np.allclose(pred, 0.0)

    def test_kappa_zero_gives_sqrt_two_over_pi(self) -> None:
        kappa_bar = np.array([0.0])
        pred = csad_kappa_consistency(kappa_bar, sigma_xi=1.0)
        expected = np.sqrt(2.0 / np.pi)
        assert pred[0] == pytest.approx(expected)

    def test_kappa_above_one_gives_nan(self) -> None:
        kappa_bar = np.array([1.5])
        pred = csad_kappa_consistency(kappa_bar)
        assert np.isnan(pred[0])

    def test_sigma_xi_scales_output(self) -> None:
        kappa_bar = np.array([0.5])
        a = csad_kappa_consistency(kappa_bar, sigma_xi=1.0)
        b = csad_kappa_consistency(kappa_bar, sigma_xi=2.0)
        assert b[0] == pytest.approx(2.0 * a[0])
