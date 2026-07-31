import numpy as np

from geomherd.detectors import OneSidedCUSUM, SchefferCSD, ZScoreThreshold, make_detector


def test_cusum_no_false_alarm_on_flat_noise():
    x = np.random.default_rng(0).normal(0, 1, 300)
    d = OneSidedCUSUM("up", 20, 3.0, 8.0)
    assert d.fit_baseline(x).detect(x).alarm_idx is None


def test_cusum_fires_shortly_after_a_step():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 100), rng.normal(5, 1, 100)])
    a = OneSidedCUSUM("up", 20, 2.0, 4.0).fit_baseline(x).detect(x).alarm_idx
    assert a is not None and 100 <= a <= 110


def test_detector_is_causal():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0, 1, 100), rng.normal(5, 1, 100)])
    a1 = OneSidedCUSUM("up", 20, 2.0, 4.0).fit_baseline(x).detect(x).alarm_idx
    a2 = OneSidedCUSUM("up", 20, 2.0, 4.0).fit_baseline(x[:150]).detect(x[:150]).alarm_idx
    assert a1 == a2


def test_scheffer_needs_both_hallmarks():
    rng = np.random.default_rng(0)
    flat = rng.normal(0, 1, 200)
    assert SchefferCSD().fit_baseline(flat).detect(flat).alarm_idx is None


def test_registry_roundtrip():
    assert isinstance(make_detector("zscore"), ZScoreThreshold)

