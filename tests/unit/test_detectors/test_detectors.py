"""Tests for geomherd.detectors."""

from __future__ import annotations

import numpy as np
import pytest

from geomherd.detectors import (
    CompositeORDetector,
    EWMADetector,
    KendallTauSlope,
    OneSidedCUSUM,
    ZScoreThreshold,
)


class TestOneSidedCUSUM:
    def test_invalid_direction_raises(self) -> None:
        with pytest.raises(ValueError, match="direction"):
            OneSidedCUSUM(direction="sideways")

    def test_no_alarm_on_baseline_only(self, rng: np.random.Generator) -> None:
        trace = rng.normal(0.0, 1.0, size=500)
        det = OneSidedCUSUM(direction="up", baseline_window=200, k_sigma=0.5, h_sigma=10.0)
        result = det.detect(trace)
        assert result.alarm_idx is None

    def test_fires_on_drift(self, cusum_drift_trace: np.ndarray) -> None:
        det = OneSidedCUSUM(direction="up", baseline_window=200, k_sigma=0.5, h_sigma=4.0)
        result = det.detect(cusum_drift_trace)
        assert result.alarm_idx is not None
        assert result.alarm_idx >= 200
        assert result.alarm_idx <= 280

    def test_does_not_fire_when_drift_is_in_wrong_direction(self) -> None:
        rng = np.random.default_rng(1)
        pre = rng.normal(0.0, 1.0, size=200)
        drift = np.linspace(0.0, 5.0, 100) + rng.normal(0.0, 1.0, size=100)
        trace = np.concatenate([pre, drift])
        det = OneSidedCUSUM(direction="down", baseline_window=200, k_sigma=0.5, h_sigma=4.0)
        result = det.detect(trace)
        assert result.alarm_idx is None

    def test_compute_alarm_t_legacy_api(self, cusum_drift_trace: np.ndarray) -> None:
        det = OneSidedCUSUM(direction="up", baseline_window=200, k_sigma=0.5, h_sigma=4.0)
        alarm = det.compute_alarm_t(cusum_drift_trace)
        assert alarm is not None
        assert isinstance(alarm, int)


class TestKendallTauSlope:
    def test_no_alarm_on_pure_noise(self, rng: np.random.Generator) -> None:
        trace = rng.normal(0.0, 1.0, size=500)
        det = KendallTauSlope(direction="up", baseline_window=200,
                              tau_window=80, tau_thresh=0.7)
        result = det.detect(trace)
        assert result.alarm_idx is None

    def test_fires_on_monotonic_drift(self, rng: np.random.Generator) -> None:
        pre = rng.normal(0.0, 1.0, size=200)
        drift = np.linspace(0.0, 10.0, 200) + rng.normal(0.0, 0.5, size=200)
        trace = np.concatenate([pre, drift])
        det = KendallTauSlope(direction="up", baseline_window=200,
                              tau_window=80, tau_thresh=0.5)
        result = det.detect(trace)
        assert result.alarm_idx is not None


class TestZScoreThreshold:
    def test_fires_on_outlier(self, rng: np.random.Generator) -> None:
        trace = np.concatenate([rng.normal(0.0, 1.0, size=200), [10.0]])
        det = ZScoreThreshold(direction="up", baseline_window=200, k_sigma=3.0)
        result = det.detect(trace)
        assert result.alarm_idx == 200

    def test_abs_direction(self, rng: np.random.Generator) -> None:
        trace = np.concatenate([rng.normal(0.0, 1.0, size=200), [-10.0]])
        det = ZScoreThreshold(direction="abs", baseline_window=200, k_sigma=3.0)
        result = det.detect(trace)
        assert result.alarm_idx == 200


class TestEWMADetector:
    def test_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError, match="ewma_alpha"):
            EWMADetector(ewma_alpha=0.0)
        with pytest.raises(ValueError, match="ewma_alpha"):
            EWMADetector(ewma_alpha=1.5)

    def test_fires_on_drift(self, cusum_drift_trace: np.ndarray) -> None:
        det = EWMADetector(direction="up", baseline_window=200,
                           k_sigma=2.5, ewma_alpha=0.1)
        result = det.detect(cusum_drift_trace)
        assert result.alarm_idx is not None


class TestCompositeORDetector:
    def test_picks_earliest_alarm(self, cusum_drift_trace: np.ndarray) -> None:
        cusum = OneSidedCUSUM(direction="up", baseline_window=200, k_sigma=0.5, h_sigma=4.0)
        kendall = KendallTauSlope(direction="up", baseline_window=200,
                                  tau_window=80, tau_thresh=0.5)
        comp = CompositeORDetector(cusum, kendall)
        comp_result = comp.detect(cusum_drift_trace)
        cusum2 = OneSidedCUSUM(direction="up", baseline_window=200, k_sigma=0.5, h_sigma=4.0)
        kendall2 = KendallTauSlope(direction="up", baseline_window=200,
                                   tau_window=80, tau_thresh=0.5)
        cusum_alone = cusum2.detect(cusum_drift_trace)
        kendall_alone = kendall2.detect(cusum_drift_trace)
        candidates = [r.alarm_idx for r in (cusum_alone, kendall_alone) if r.alarm_idx is not None]
        if candidates:
            assert comp_result.alarm_idx == min(candidates)

    def test_empty_construction_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            CompositeORDetector()
