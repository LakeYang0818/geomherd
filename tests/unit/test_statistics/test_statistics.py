"""Tests for geomherd.statistics."""

from __future__ import annotations

import numpy as np
import pytest

from geomherd.statistics import (
    auroc_mwu,
    auroc_with_bootstrap_ci,
    bca_ci,
    benjamini_hochberg,
    bonferroni_holm,
    cluster_bootstrap_lead,
    cluster_robust_se,
    fit_pooled_ols_clustered,
    newey_west_se,
    paired_bootstrap_diff,
    paired_bootstrap_median_diff,
    wilson_ci,
)


class TestWilsonCI:
    def test_zero_count_returns_zeros(self) -> None:
        p, lo, hi = wilson_ci(0, 0)
        assert (p, lo, hi) == (0.0, 0.0, 0.0)

    def test_typical_proportion(self) -> None:
        p, lo, hi = wilson_ci(8, 10)
        assert p == 0.8
        assert 0.4 < lo < 0.6
        assert 0.9 < hi <= 1.0


class TestBcaCI:
    def test_estimate_recovered(self, rng: np.random.Generator) -> None:
        data = rng.normal(5.0, 1.0, size=200)
        est, lo, hi = bca_ci(data, statistic=np.mean, n_boot=500, rng=rng)
        assert abs(est - 5.0) < 0.3
        assert lo < est < hi

    def test_returns_nan_for_empty(self) -> None:
        est, lo, hi = bca_ci(np.array([]), statistic=np.mean, n_boot=100)
        assert np.isnan(lo) and np.isnan(hi)


class TestPairedBootstrap:
    def test_difference_recovered(self, rng: np.random.Generator) -> None:
        n = 200
        a = rng.normal(2.0, 1.0, size=n)
        b = a - 0.5 + rng.normal(0.0, 0.1, size=n)
        out = paired_bootstrap_diff(a, b, n_boot=2000, rng=rng)
        assert out["n_pairs"] == n
        assert abs(out["diff"] - 0.5) < 0.1
        assert out["p_value"] < 0.05

    def test_no_significant_diff_when_paired_zero(self, rng: np.random.Generator) -> None:
        n = 200
        a = rng.normal(2.0, 1.0, size=n)
        b = a + rng.normal(0.0, 0.05, size=n)
        out = paired_bootstrap_diff(a, b, n_boot=2000, rng=rng)
        assert out["p_value"] > 0.05

    def test_median_diff_uses_median(self, rng: np.random.Generator) -> None:
        n = 200
        a = rng.normal(2.0, 1.0, size=n)
        b = a - 1.0
        out = paired_bootstrap_median_diff(a, b, n_boot=1000, rng=rng)
        assert abs(out["diff"] - 1.0) < 0.2

    def test_too_few_pairs_returns_nan(self) -> None:
        a = np.array([1.0, 2.0])
        b = np.array([1.5, 2.5])
        out = paired_bootstrap_diff(a, b, n_boot=100)
        assert np.isnan(out["diff"])
        assert out["n_pairs"] == 2


class TestClusterBootstrapLead:
    def test_basic_shape(self, rng: np.random.Generator) -> None:
        leads = rng.normal(50.0, 10.0, size=30)
        out = cluster_bootstrap_lead(leads, n_boot=1000, rng=rng)
        assert "median_lead" in out and "ci_lower" in out and "ci_upper" in out
        assert "iqm_lead" in out
        assert out["n_seeds"] == 30
        assert abs(out["median_lead"] - 50.0) < 5.0

    def test_no_detections(self) -> None:
        leads = np.full(20, np.nan)
        out = cluster_bootstrap_lead(leads, n_boot=100)
        assert np.isnan(out["median_lead"])
        assert out["detection_rate"] == 0.0


class TestNeweyWest:
    def test_returns_correct_shape(self) -> None:
        rng = np.random.default_rng(0)
        n, k = 100, 3
        X = rng.normal(0.0, 1.0, size=(n, k))
        residuals = rng.normal(0.0, 1.0, size=n)
        se = newey_west_se(X, residuals, lag=4)
        assert se.shape == (k,)
        assert np.all(se >= 0)

    def test_white_noise_se_is_close_to_OLS_se(self) -> None:
        rng = np.random.default_rng(1)
        n, k = 1000, 2
        X = np.column_stack([np.ones(n), rng.normal(0.0, 1.0, size=n)])
        beta_true = np.array([1.0, 2.0])
        residuals = rng.normal(0.0, 1.0, size=n)
        y = X @ beta_true + residuals
        beta_hat = np.linalg.solve(X.T @ X, X.T @ y)
        resid_hat = y - X @ beta_hat
        nw_se = newey_west_se(X, resid_hat, lag=4)
        ols_var = np.linalg.inv(X.T @ X) * float(np.var(resid_hat, ddof=k))
        ols_se = np.sqrt(np.diag(ols_var))
        assert np.allclose(nw_se, ols_se, rtol=0.5)


class TestClusterRobust:
    def test_pooled_ols_recovers_known_coefs(self) -> None:
        rng = np.random.default_rng(2)
        n_clusters = 50
        per_cluster = 30
        n = n_clusters * per_cluster
        cluster_id = np.repeat(np.arange(n_clusters), per_cluster)
        X = np.column_stack([np.ones(n), rng.normal(0.0, 1.0, size=n)])
        beta_true = np.array([0.5, -1.5])
        cluster_effects = rng.normal(0.0, 0.5, size=n_clusters)
        eps = rng.normal(0.0, 0.5, size=n) + cluster_effects[cluster_id]
        y = X @ beta_true + eps
        out = fit_pooled_ols_clustered(y, X, cluster_id)
        assert out["n_clusters"] == n_clusters
        assert out["n_obs"] == n
        assert np.allclose(out["beta"], beta_true, atol=0.2)
        assert out["se"].shape == (2,)
        assert np.all(out["se"] > 0)

    def test_cluster_robust_se_inflates_with_cluster_correlation(self) -> None:
        rng = np.random.default_rng(3)
        n_clusters = 20
        per_cluster = 50
        n = n_clusters * per_cluster
        cluster_id = np.repeat(np.arange(n_clusters), per_cluster)
        X = np.column_stack([np.ones(n), rng.normal(0.0, 1.0, size=n)])
        cluster_eps = rng.normal(0.0, 1.5, size=n_clusters)
        eps = cluster_eps[cluster_id] + rng.normal(0.0, 0.1, size=n)
        y = X @ np.array([0.0, 0.0]) + eps
        out = fit_pooled_ols_clustered(y, X, cluster_id)
        ols_se = newey_west_se(X, y - X @ out["beta"], lag=0)
        assert out["se"][0] > ols_se[0]


class TestAUROC:
    def test_perfect_separation_gives_one(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        assert auroc_mwu(y, s) == 1.0

    def test_random_scores_near_half(self, rng: np.random.Generator) -> None:
        y = rng.integers(0, 2, size=1000)
        s = rng.normal(0.0, 1.0, size=1000)
        assert abs(auroc_mwu(y, s) - 0.5) < 0.05

    def test_with_bootstrap_ci(self, rng: np.random.Generator) -> None:
        n = 200
        y = rng.integers(0, 2, size=n)
        s = y + rng.normal(0.0, 0.5, size=n)
        out = auroc_with_bootstrap_ci(y, s, n_boot=500, rng=rng)
        assert out["n"] == n
        assert 0.5 < out["auroc"] <= 1.0
        assert out["ci_lower"] < out["auroc"] < out["ci_upper"]


class TestMultipleTesting:
    def test_holm_bonferroni_against_known(self) -> None:
        p = np.array([0.001, 0.01, 0.025, 0.5])
        adj = bonferroni_holm(p)
        assert adj.shape == p.shape
        assert adj[0] == pytest.approx(0.004)
        assert np.all(adj >= p)

    def test_bh_against_known(self) -> None:
        p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])
        adj = benjamini_hochberg(p)
        assert adj.shape == p.shape
        assert np.all(np.diff(adj[np.argsort(p)]) >= -1e-9)
        assert adj[0] < adj[-1]
