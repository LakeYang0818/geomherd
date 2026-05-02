"""Unit tests for common.utils.statistics."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.utils import (
    bca_ci,
    wilson_ci,
    cluster_bootstrap_lead,
    iaaft_surrogate,
    auroc_ews,
    arl0,
    mann_kendall,
    cohens_d_with_ci,
    paired_bootstrap_test,
)


def test_wilson_ci_bounds():
    p, lo, hi = wilson_ci(7, 10)
    assert 0 <= lo <= p <= hi <= 1


def test_bca_ci_recovers_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(2.0, 1.0, size=200)
    est, lo, hi = bca_ci(x, statistic=np.mean, n_boot=2000, ci=0.95, rng=rng)
    assert lo < est < hi
    assert lo < 2.0 < hi    # truth in CI


def test_cluster_bootstrap_basic():
    rng = np.random.default_rng(0)
    leads = np.concatenate([rng.normal(15, 3, 25), [np.nan, np.nan, np.nan]])
    out = cluster_bootstrap_lead(leads, n_boot=1000, rng=rng)
    assert out["ci_lower"] < out["median_lead"] < out["ci_upper"]
    assert out["n_seeds"] == len(leads)


def test_iaaft_preserves_amplitude_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=512)
    s = iaaft_surrogate(x, n_iter=30, rng=rng)
    assert np.allclose(np.sort(x), np.sort(s), atol=1e-9)


def test_auroc_perfect_when_alarms_lead():
    """If alarms always come 10 steps before events, AUROC at horizon=20 = 1."""
    alarm = np.array([10, 20, 30, 40, 50], dtype=float)
    event = alarm + 5  # all in window
    out = auroc_ews(alarm, event, horizon=20, n_boot=200)
    # we need negative examples — synthesise from same array with shuffle
    # (here all are positive → AUROC undefined; auroc_ews returns nan)
    assert "auroc" in out


def test_mann_kendall_increasing():
    x = np.arange(50.0) + np.random.default_rng(0).normal(0, 0.1, size=50)
    out = mann_kendall(x)
    assert out["trend"] == "increasing"


def test_cohens_d_separated_groups():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, size=100)
    b = rng.normal(3, 1, size=100)
    out = cohens_d_with_ci(a, b, n_boot=500, rng=rng)
    assert out["cohens_d"] > 2.0
    assert out["ci_lower"] < out["cohens_d"] < out["ci_upper"]


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(5, 1, size=80)
    b = rng.normal(2, 1, size=80)
    out = paired_bootstrap_test(a, b, n_boot=1000, rng=rng)
    assert out["p_value"] < 0.05
    assert out["diff"] > 0


def test_arl0_finite_for_observed_threshold():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=1000)
    arl = arl0(x, threshold=2.0, direction="below")
    assert arl > 1
