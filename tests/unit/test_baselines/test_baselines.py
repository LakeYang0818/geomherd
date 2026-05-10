"""Tests for geomherd.baselines."""

from __future__ import annotations

import numpy as np
import pytest

from geomherd.baselines import (
    AaMiConfig,
    CsadCckConfig,
    JiangConfig,
    LapCsadConfig,
    LsvConfig,
    SandhuConfig,
    SrinivasanConfig,
    aa_mi_alarm,
    csad_cck_alarm,
    jiang_alarm,
    lap_csad_alarm,
    lsv_alarm,
    sandhu_alarm,
    srinivasan_alarm,
)
from geomherd.geometry.ollivier_ricci import has_pot


class TestSandhu:
    def test_returns_expected_keys(
        self, synthetic_prices_with_break: np.ndarray
    ) -> None:
        out = sandhu_alarm(synthetic_prices_with_break, baseline_T=150)
        for k in ("alarm_t", "baseline_mean", "baseline_std",
                  "threshold", "traj", "method"):
            assert k in out
        assert out["method"] == "sandhu"

    def test_short_baseline_returns_minus_one(
        self, synthetic_prices_iid: np.ndarray
    ) -> None:
        out = sandhu_alarm(synthetic_prices_iid, baseline_T=10)
        assert out["alarm_t"] == -1


class TestSrinivasan:
    @pytest.mark.skipif(not has_pot(), reason="POT not installed")
    def test_returns_expected_keys(
        self, synthetic_prices_with_break: np.ndarray
    ) -> None:
        out = srinivasan_alarm(synthetic_prices_with_break, baseline_T=150)
        for k in ("alarm_t", "kappa_star", "baseline_snaps", "traj", "method"):
            assert k in out
        assert out["method"] == "srinivasan"


class TestLapCsad:
    def test_returns_expected_keys(
        self, synthetic_prices_with_break: np.ndarray
    ) -> None:
        out = lap_csad_alarm(synthetic_prices_with_break, baseline_T=150)
        for k in ("alarm_t", "baseline_mean", "threshold",
                  "regression", "traj", "method"):
            assert k in out
        assert out["method"] == "lap_csad"


class TestCsadCck:
    def test_returns_expected_keys(
        self, synthetic_prices_with_break: np.ndarray
    ) -> None:
        out = csad_cck_alarm(synthetic_prices_with_break, baseline_T=150)
        for k in ("alarm_t", "baseline_mean", "threshold",
                  "trace", "snap_times", "method"):
            assert k in out
        assert out["method"] == "csad_cck"


class TestLsv:
    def test_basic_smoke(self) -> None:
        rng = np.random.default_rng(0)
        T, N, n_a = 600, 30, 2
        actions = rng.choice([-1, 0, 1], size=(T, N, n_a))
        out = lsv_alarm(actions, baseline_T=300)
        assert out["method"] == "lsv"
        assert "alarm_t" in out

    def test_2d_actions_promoted(self) -> None:
        rng = np.random.default_rng(0)
        actions = rng.choice([-1, 0, 1], size=(600, 30))
        out = lsv_alarm(actions, baseline_T=300)
        assert out["method"] == "lsv"


class TestJiang:
    def test_basic_smoke(self, synthetic_actions_supercritical: np.ndarray) -> None:
        out = jiang_alarm(synthetic_actions_supercritical, baseline_T=200,
                          cfg=JiangConfig(window=80, baseline_window=80, stride=10))
        assert out["method"] == "jiang"


class TestAaMi:
    def test_basic_smoke(self, synthetic_actions_supercritical: np.ndarray) -> None:
        out = aa_mi_alarm(synthetic_actions_supercritical, baseline_T=200)
        assert out["method"] == "aa_mi"
        assert "traj" in out
