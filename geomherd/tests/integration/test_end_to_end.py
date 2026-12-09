
"""One trajectory through the whole chain: substrate -> geometry -> cache -> panel."""
import tempfile

import numpy as np

from geomherd.evaluation import build_panel, lead_summary, score_discrimination
from geomherd.pipelines import ExperimentConfig, run_trajectory


def _tiny_cfg():
    cfg = ExperimentConfig(experiment_id="TEST")
    cfg.substrate.n_agents = 14
    cfg.substrate.horizon = 400
    cfg.substrate.n_seeds = 2
    cfg.substrate.sweep_values = [0.6, 1.8]
    cfg.alarm_rule.snap_every = 50
    cfg.alarm_rule.agent_graph.window = 60
    cfg.alarm_rule.agent_graph.threshold = 0.25
    cfg.alarm_rule.cusum.baseline_window = 3
    cfg.baselines = {k: (k in ("srinivasan", "csad_cck")) for k in cfg.baselines}
    return cfg


def test_trajectory_produces_all_core_signals():
    rec = run_trajectory(_tiny_cfg(), 1.8, 0)
    for s in ("kappa_bar", "kappa_pos_mean", "beta_minus", "density", "afr3"):
        assert s in rec.signals, s
        assert rec.signals[s].size == rec.snap_times.size
    assert np.all(np.isfinite(rec.signals["kappa_bar"]))


def test_subcritical_orders_less_than_supercritical():
    # An absolute "no event" assertion is wrong at this tiny N: with 14 agents
    # the order parameter fluctuates by ~1/sqrt(N) and can cross any fixed
    # threshold by chance. The phase relationship is what must hold.
    sub = run_trajectory(_tiny_cfg(), 0.6, 0)
    sup = run_trajectory(_tiny_cfg(), 1.8, 0)
    assert sub.order_parameter.mean() < sup.order_parameter.mean()


def test_panel_and_metrics_are_computable():
    cfg = _tiny_cfg()
    traces = [run_trajectory(cfg, sv, sd) for sv in cfg.substrate.sweep_values for sd in range(2)]
    panel = build_panel(traces, ["kappa_bar", "density"], 0.5, 2.0, 3)
    assert len(panel) == 8
    s = lead_summary(panel, "kappa_bar", n_boot=50)
    d = score_discrimination(panel, "kappa_bar", n_boot=50)
    assert set(("median_lead", "recall", "far", "arl0_snapshots")) <= set(s)
    assert "auroc_score" in d and "auroc_binarised_alarm" in d


def test_determinism_same_seed_same_trace():
    a = run_trajectory(_tiny_cfg(), 1.8, 1)
    b = run_trajectory(_tiny_cfg(), 1.8, 1)
    assert np.allclose(a.signals["kappa_bar"], b.signals["kappa_bar"])
    assert a.event_t == b.event_t



