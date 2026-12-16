"""Locks on scripts/community_study.py: the arm rule, the negatives, the density test,
and that the coupling statistics describe the graph the run actually used."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cs():
    spec = importlib.util.spec_from_file_location("community_study", ROOT / "scripts/community_study.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pilot_row(p_in, p_out, q, runway, vis):
    return {"p_in": p_in, "p_out": p_out, "imitation_rate": q,
            "modularity": (p_in - p_out) / (p_in + p_out), "runway_share": runway,
            "visibility_auroc": vis, "passes": runway >= 0.3 and vis >= 0.7}


def test_arm_rule_keeps_the_smallest_passing_imitation_rate(cs):
    g = pd.DataFrame([_pilot_row(0.5, 0.01, 0.01, 0.8, 0.65),    # fails visibility
                      _pilot_row(0.5, 0.01, 0.02, 0.7, 0.71),
                      _pilot_row(1.0, 0.01, 0.01, 0.8, 0.72),
                      _pilot_row(1.0, 0.01, 0.02, 0.6, 0.75),    # passes, larger rate
                      _pilot_row(0.25, 0.02, 0.02, 0.2, 0.90)])  # fails runway
    arms = cs.choose_arms(g)
    assert arms["meanfield"] == {}
    assert (arms["moderate"]["p_in"], arms["moderate"]["imitation_rate"]) == (0.5, 0.02)
    assert (arms["high"]["p_in"], arms["high"]["imitation_rate"]) == (1.0, 0.01)


def test_arm_rule_with_nothing_passing_leaves_only_mean_field(cs):
    g = pd.DataFrame([_pilot_row(0.25, 0.01, 0.0, 0.1, 0.5)])
    assert cs.choose_arms(g) == {"meanfield": {}}


def test_recorded_arms_follow_from_the_recorded_pilot(cs):
    d = ROOT / "results_community"
    if not (d / "pilot.csv").exists():
        pytest.skip("results_community/ not present")
    arms = json.loads((d / "arms.json").read_text())["arms"]
    assert cs.choose_arms(pd.read_csv(d / "pilot.csv")) == arms


def test_negatives_leave_out_subcritical_runs_that_tip(cs):
    d = pd.DataFrame({"supercritical": [False, False, True, True],
                      "has_event": [False, True, True, False]})
    assert cs._negatives(d).tolist() == [True, False, False, False]


def _panel(rng, n=400, informative=True):
    """Density and a second score; the label depends on the second score's own part."""
    rows = []
    for i in range(n):
        dens = rng.gamma(2.0, 1.0)
        own = rng.normal()
        z = 0.8 * np.log1p(dens) + (1.5 * own if informative else 0.0) + rng.normal(scale=0.5)
        y = z > np.median([0.8 * np.log1p(2.0)])
        k = dens * np.exp(0.6 * own) if informative else dens * 1.0
        for sig, v in (("density", dens), ("kappa_bar", k), ("kappa_bar_hop", k), ("kappa_pos_mean", k)):
            rows.append({"signal": sig, "score_pre": v, "sweep_value": 1.0, "seed": i,
                         "has_event": bool(y), "supercritical": bool(y)})
    return pd.DataFrame(rows)


def test_density_test_finds_information_beyond_density_only_when_there_is_some(cs, monkeypatch):
    monkeypatch.setattr(cs, "N_BOOT", 200)
    rng = np.random.default_rng(0)
    res = cs.density_test({"meanfield": _panel(rng, informative=False),
                           "high": _panel(rng, informative=True)})
    kb = res[(res.signal == "kappa_bar")].set_index("arm")
    assert abs(kb.loc["meanfield", "increment"]) < 0.02          # a copy of density adds nothing
    assert kb.loc["high", "increment_lo"] > 0                     # a real second channel is found
    assert kb.loc["high - meanfield", "increment_lo"] > 0


def test_coupling_stats_describe_the_graph_the_run_used(cs):
    from geomherd.pipelines.trajectory import simulate
    extra = {"topology": "block", "n_blocks": 4, "p_in": 1.0, "p_out": 0.01, "imitation_rate": 0.01}
    cfg = cs.arm_cfg(extra)
    cfg.substrate.horizon = 5
    o = simulate(cfg, 1.2, 81)
    A = (o.coupling > 0).astype(float)
    same = o.agent_block[:, None] == o.agent_block[None, :]
    st = cs.coupling_stats(extra, [(1.2, 81)])
    assert np.isclose(st["deg_within"], (A * same).sum(1).mean())
    assert np.isclose(st["deg_between"], (A * ~same).sum(1).mean())
    assert 0.5 < st["newman_q"] < 0.75          # four blocks: at most 1 - 1/4
