"""Locks on scripts/spread_study.py: local events, bridge statistics, pseudo-cuts, the
pilot rule and the from-the-herd scoring."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def ss():
    spec = importlib.util.spec_from_file_location("spread_study", ROOT / "scripts/spread_study.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _orders(T=100, B=3, on=None):
    bo = np.full((T, B), 0.2)
    for b, (start, stop) in (on or {}).items():
        bo[start:stop, b] = 0.95
    return bo


def test_local_events_herd_spread_and_hold(ss):
    bo = _orders(on={1: (30, 100), 2: (60, 100)})
    assert ss.local_events(bo, 0.8, 1) == (30, 1, 60)
    assert ss.local_events(bo, 0.8, 10) == (39, 1, 69)       # completed after 10 steps above


def test_local_events_ignore_flickers_shorter_than_hold(ss):
    bo = _orders(on={0: (10, 15), 2: (50, 100)})               # block 0 above for 5 steps only
    assert ss.local_events(bo, 0.8, 1)[:2] == (10, 0)
    assert ss.local_events(bo, 0.8, 10) == (59, 2, -1)


def test_local_events_none_and_agrees_with_substrate_for_hold_one(ss):
    from geomherd.substrates.base import SubstrateOutput
    assert ss.local_events(_orders(), 0.8, 1) == (-1, -1, -1)
    bo = _orders(on={2: (20, 100), 0: (45, 100)})
    o = SubstrateOutput(actions=np.zeros((100, 3), int), order_parameter=np.zeros(100), block_order=bo)
    t1, _, t2 = ss.local_events(bo, 0.8, 1)
    assert (t1, t2) == (o.event_time(0.8, "first_block"), o.event_time(0.8, "spread"))


def test_bridge_stats_on_a_hand_built_graph(ss):
    blocks = np.array([0, 0, 1, 1, 2, 2])
    W = np.zeros((6, 6))
    K = np.full((6, 6), np.nan)
    for (i, j, k) in [(0, 1, 0.5), (0, 2, -0.2), (1, 4, 0.1), (2, 3, 0.4), (3, 5, 0.3)]:
        W[i, j] = W[j, i] = 1.0
        K[i, j] = K[j, i] = k
    kb, bd = ss.bridge_stats(W, K, blocks, c_star=0)
    assert np.isclose(kb, (-0.2 + 0.1) / 2)                     # edges 0-2 and 1-4 leave block 0
    assert np.isclose(bd, 2 / (2 * 4))                          # 2 of the 8 possible bridge pairs
    kb2, bd2 = ss.bridge_stats(np.zeros((6, 6)), np.full((6, 6), np.nan), blocks, 0)
    assert np.isnan(kb2) and bd2 == 0.0


def test_pseudo_cut_is_reproducible_and_time_matched(ss):
    gaps = [40, 60, 80]
    a = ss.pseudo_cut(300, 1.2, 207, gaps, 1200)
    assert a == ss.pseudo_cut(300, 1.2, 207, gaps, 1200)
    assert a - 300 in gaps
    assert ss.pseudo_cut(1190, 1.2, 207, gaps, 1200) == 1200


def test_pilot_rule(ss):
    g = pd.DataFrame([
        {"arm": "high", "theta": 0.8, "hold": 1, "usable_share": 0.56, "spread_share": 0.43, "median_gap": 62, "passes": True},
        {"arm": "high", "theta": 0.7, "hold": 50, "usable_share": 0.60, "spread_share": 0.53, "median_gap": 55, "passes": True},
        {"arm": "moderate", "theta": 0.7, "hold": 50, "usable_share": 0.52, "spread_share": 0.65, "median_gap": 121, "passes": True},
        {"arm": "high_noimit", "theta": 0.8, "hold": 1, "usable_share": 0.70, "spread_share": 0.9, "median_gap": 96, "passes": False},
    ])
    arms = ss.choose_arms(g)
    assert list(arms) == ["high", "moderate"]
    assert (arms["high"]["theta"], arms["high"]["hold"]) == (0.7, 50)
    assert ss.choose_arms(g.assign(passes=False)) == {}


def test_scores_start_at_the_herd(ss):
    base = np.r_[np.random.default_rng(0).normal(0, 1, 10)]
    times = np.arange(10 + 6) * 10 + 200
    flat = np.r_[base, np.zeros(6)]
    jump = np.r_[base, np.full(6, 8.0)]
    s0, a0, _, _ = ss.score_series(flat, "kappa_bridge", times, int(times[-1]))
    s1, a1, _, _ = ss.score_series(jump, "kappa_bridge", times, int(times[-1]))
    assert s1 > s0 and a1 == times[10] and a0 == -1
    assert ss.score_series(base, "kappa_bridge", times[:10], 290)[:2] == (0.0, -1)  # no post snapshot
