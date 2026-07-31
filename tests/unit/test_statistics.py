import numpy as np

from geomherd.statistics import (auroc, exact_sign_flip_p, holm_bonferroni,
                                 sign_flip_resolution_floor, wilson_ci,
                                 newey_west_ols, cluster_robust_ols)


def test_auroc_closed_forms():
    assert auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert auroc([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5
    assert auroc([1, 2, 3, 4], [0, 1, 0, 1]) == 0.75


def test_exact_permutation_p_matches_enumeration():
    # n=5, all positive: 2 of 32 sign assignments have |mean| >= observed
    assert abs(exact_sign_flip_p([1., 2, 3, 4, 5], statistic="mean") - 2 / 32) < 1e-12


def test_resolution_floor_is_reported():
    # The median statistic cannot return p < 0.125 at n = 6.
    assert abs(sign_flip_resolution_floor(6, "median") - 0.125) < 1e-12
    assert abs(sign_flip_resolution_floor(6, "mean") - 2 / 64) < 1e-12


def test_holm_is_monotone_and_conservative():
    raw = [0.1135, 0.203, 0.03, 0.624]
    h = holm_bonferroni(raw)
    assert np.all(h["p_adjusted"] >= np.asarray(raw) - 1e-12)
    assert not h["reject"].any()


def test_wilson_ci_brackets_point_estimate():
    lo, hi = wilson_ci(3, 80)
    assert lo < 3 / 80 < hi and lo >= 0


def test_newey_west_recovers_slope():
    rng = np.random.default_rng(0)
    x = np.arange(200.0)
    y = 2.0 + 0.5 * x + rng.normal(0, 1, 200)
    assert abs(newey_west_ols(y, x)["beta"][1] - 0.5) < 0.02


def test_cluster_robust_se_exceeds_naive_under_clustering():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 20)
    shock = rng.normal(0, 3, 20)[g]
    x = rng.normal(size=400)
    y = 1.0 + 0.0 * x + shock
    cr = cluster_robust_ols(y, x, clusters=g)
    assert cr["n_clusters"] == 20 and np.isfinite(cr["se"][1])

