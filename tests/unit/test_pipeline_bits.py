import numpy as np

from geomherd.cache import TraceCache, TraceRecord
from geomherd.evaluation import excursion_score
from geomherd.pipelines import ExperimentConfig
from geomherd.baselines import available, runnable, PROFILE


def test_cache_key_ignores_detector_but_not_kernel(tmp_path=None):
    import tempfile
    tc = TraceCache(tempfile.mkdtemp())
    a = ExperimentConfig()
    b = ExperimentConfig(); b.alarm_rule.cusum.k_sigma = 0.5
    c = ExperimentConfig(); c.alarm_rule.agent_graph.window = 50
    ka = tc.key(a.geometry_payload(), 1.8, 0)
    assert ka == tc.key(b.geometry_payload(), 1.8, 0)
    assert ka != tc.key(c.geometry_payload(), 1.8, 0)


def test_cache_roundtrip():
    import tempfile
    tc = TraceCache(tempfile.mkdtemp())
    rec = TraceRecord(np.arange(5), {"kappa_bar": np.arange(5.0)}, np.zeros(5), 3, 1.8, 0, True)
    tc.save("k/x", rec)
    got = tc.load("k/x")
    assert got is not None and got.event_t == 3 and np.allclose(got.signals["kappa_bar"], np.arange(5.0))


def test_config_rejects_undetectable_cadence():
    cfg = ExperimentConfig()
    cfg.alarm_rule.snap_every = 50
    cfg.alarm_rule.cusum.baseline_window = 20
    assert cfg.validate(), "snap_every=50 leaves too few post-baseline snapshots"


def test_excursion_score_orders_step_above_flat():
    step = np.concatenate([np.zeros(20), np.ones(30) * 5])
    flat = np.random.default_rng(0).normal(size=50)
    assert excursion_score(step, 10, 0.5) > excursion_score(flat, 10, 0.5)


def test_capability_gap_is_structural():
    # On an action-only substrate every price comparator is unavailable.
    assert runnable(PROFILE, {"actions"}) == ["aa_mi"]
    assert len(available()) >= 8

