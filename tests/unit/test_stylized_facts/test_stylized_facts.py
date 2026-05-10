"""Tests for geomherd.stylized_facts."""

from __future__ import annotations

import numpy as np

from geomherd.stylized_facts import (
    excess_kurtosis,
    fat_tail_exponent,
    hill_estimator,
    volatility_clustering,
)


class TestHill:
    def test_pareto_alpha_recovered(self) -> None:
        rng = np.random.default_rng(0)
        alpha_true = 3.0
        sample = rng.pareto(alpha_true, size=20_000) + 1.0
        alpha_hat = hill_estimator(sample, tail_fraction=0.05)
        assert abs(alpha_hat - alpha_true) < 0.5

    def test_too_few_returns_nan(self) -> None:
        assert np.isnan(hill_estimator(np.array([1.0, 2.0, 3.0]), tail_fraction=0.5))


class TestFatTailExponent:
    def test_returns_dict_with_keys(self) -> None:
        rng = np.random.default_rng(1)
        r = rng.standard_t(df=4.0, size=5_000)
        out = fat_tail_exponent(r)
        for k in ("alpha_pos", "alpha_neg", "alpha_abs", "kurtosis", "skewness"):
            assert k in out


class TestVolatilityClustering:
    def test_acf_keys(self) -> None:
        rng = np.random.default_rng(2)
        r = rng.normal(0.0, 1.0, size=2_000)
        out = volatility_clustering(r, max_lag=50)
        for k in ("lags", "acf", "beta", "r_squared"):
            assert k in out

    def test_iid_acf_decays_quickly(self) -> None:
        rng = np.random.default_rng(3)
        r = rng.normal(0.0, 1.0, size=2_000)
        out = volatility_clustering(r, max_lag=50)
        assert abs(float(np.mean(out["acf"][1:50]))) < 0.1


class TestExcessKurtosis:
    def test_normal_close_to_zero(self) -> None:
        rng = np.random.default_rng(4)
        r = rng.normal(0.0, 1.0, size=10_000)
        assert abs(excess_kurtosis(r)) < 0.2

    def test_t_distribution_positive(self) -> None:
        rng = np.random.default_rng(5)
        r = rng.standard_t(df=4.0, size=10_000)
        assert excess_kurtosis(r) > 1.0

    def test_too_few_returns_nan(self) -> None:
        assert np.isnan(excess_kurtosis(np.array([1.0])))
