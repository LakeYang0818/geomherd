
"""WO-7 smoke tests: the runway grid, and that it reproduces the adapter exactly."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from geomherd.cache import TraceCache, TraceRecord
from geomherd.pipelines.schema import GEOMETRY_SIGNAL_NAMES

from . import adapter, detect, runway, select


def _tranche(n=40, horizon=1200, window=100, snap_every=20, cross_at=None):
    """A tranche whose order parameters cross theta at a known step."""
    rng = np.random.default_rng(7)
    d = tempfile.mkdtemp()
    c = TraceCache(d)
    h = "aaaaaaaaaaaaaaaa"
    snap_times = np.arange(window, horizon + 1, snap_every)
    T = snap_times.size
    for i in range(n):
        at = int(cross_at[i]) if cross_at is not None else int(400 + 20 * i)
        op = np.zeros(horizon)
        if 0 <= at < horizon:
            op[at:] = 0.9
        ev = int(np.flatnonzero(op > 0.5)[0]) if (op > 0.5).any() else -1
        c.save(f"{h}/sw1.8_seed{i:05d}", TraceRecord(
            snap_times=snap_times,
            signals={k: rng.normal(size=T) for k in GEOMETRY_SIGNAL_NAMES},
            order_parameter=op, event_t=ev, sweep_value=1.8, seed=i,
            supercritical=True, meta={"signal_schema": "wo4.1"}))
    return d, h, window, snap_every


def t_grid_reproduces_the_adapter_projection():
    """runway: tau* from the grid matches the adapter's, trace for trace"""
    d, h, w, s = _tranche()
    facts = runway.load_facts(d, h)
    assert facts.source_window == w and facts.source_snap_every == s
    et = runway.event_times(facts, 0.5)
    T = int(np.floor((facts.horizon - w) / s)) + 1
    mine = runway._tau_star_snapshots(et, w, s, T)
    sl = adapter.load_slate(d, h, strict_length=False)
    assert np.array_equal(mine, sl.tau_star), (mine[:8], sl.tau_star[:8])
    return (f"{facts.n} traces: the grid's tau* equals the adapter's element for "
            "element, so a design scored without simulating is scored on the "
            "same projection the frontier uses")


def t_runway_matches_the_measured_timing():
    """runway: predicted window and ceiling equal the ones measured from the Slate"""
    d, h, w, s = _tranche()
    facts = runway.load_facts(d, h)
    dp = runway.current_design(facts, baseline_steps=350, theta=0.5)
    row = runway.evaluate_design(facts, dp)
    sl = adapter.load_slate(d, h, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, 350)
    meas = select.tau_star_timing(sl, bw["baseline_w"])
    assert row["baseline_w"] == bw["baseline_w"]
    assert abs(row["recall_ceiling"] - meas["reachable_fraction"]) < 1e-12
    assert abs(row["median_detection_window"]
               - meas["median_detection_window_snapshots"]) < 1e-12
    return (f"ceiling {row['recall_ceiling']:.3f} and window "
            f"{row['median_detection_window']:.1f} snapshots predicted from the "
            "cached order parameters alone -- identical to the measured values, "
            "which is what licenses scanning designs without geometry")


def t_dead_time_is_what_moves_the_runway():
    """runway: cutting window and baseline buys runway without touching the event"""
    d, h, _, _ = _tranche()
    facts = runway.load_facts(d, h)
    bad = runway.evaluate_design(facts, runway.DesignPoint(100, 20, 350, 0.5))
    good = runway.evaluate_design(facts, runway.DesignPoint(25, 10, 150, 0.5))
    assert good["median_detection_window"] > bad["median_detection_window"]
    assert good["recall_ceiling"] >= bad["recall_ceiling"]
    assert good["n_eligible"] == bad["n_eligible"], "the event must not move"
    assert bad["dead_time_steps"] == 450 and good["dead_time_steps"] == 175
    return (f"dead time 450 -> 175 steps takes the median window from "
            f"{bad['median_detection_window']:.0f} to "
            f"{good['median_detection_window']:.0f} snapshots and the ceiling "
            f"from {bad['recall_ceiling']:.2f} to {good['recall_ceiling']:.2f}, "
            "with the eligible set UNCHANGED -- runway bought without redefining "
            "the event")


def t_theta_buys_runway_by_shrinking_the_eligible_set():
    """runway: a higher theta lifts the ceiling AND drops trajectories, always both"""
    rng = np.random.default_rng(2)
    n, horizon = 40, 1200
    d = tempfile.mkdtemp()
    c = TraceCache(d)
    h = "bbbbbbbbbbbbbbbb"
    snap_times = np.arange(100, horizon + 1, 20)
    T = snap_times.size
    peaks = np.linspace(0.4, 0.95, n)          # only some cross a high theta
    for i in range(n):
        op = np.clip(np.linspace(0, peaks[i] * 1.4, horizon), 0, peaks[i])
        ev = int(np.flatnonzero(op > 0.5)[0]) if (op > 0.5).any() else -1
        c.save(f"{h}/sw1.8_seed{i:05d}", TraceRecord(
            snap_times=snap_times,
            signals={k: rng.normal(size=T) for k in GEOMETRY_SIGNAL_NAMES},
            order_parameter=op, event_t=ev, sweep_value=1.8, seed=i,
            supercritical=True, meta={"signal_schema": "wo4.1"}))
    facts = runway.load_facts(d, h)
    lo = runway.evaluate_design(facts, runway.DesignPoint(100, 20, 350, 0.5))
    hi = runway.evaluate_design(facts, runway.DesignPoint(100, 20, 350, 0.8))
    assert hi["n_eligible"] < lo["n_eligible"], (lo["n_eligible"], hi["n_eligible"])
    assert hi["tau_star_median_snap"] >= lo["tau_star_median_snap"]
    return (f"theta 0.5 -> 0.8 moves tau* later "
            f"({lo['tau_star_median_snap']:.0f} -> "
            f"{hi['tau_star_median_snap']:.0f} snapshots) and drops the eligible "
            f"set from {lo['n_eligible']} to {hi['n_eligible']}; reporting only "
            "the first movement would flatter the table")


def t_a13_threshold_is_not_a_free_pass():
    """runway: a design clears A13 only on BOTH legs"""
    d, h, _, _ = _tranche()
    facts = runway.load_facts(d, h)
    rows = {dp.label(): runway.evaluate_design(facts, dp) for dp in (
        runway.DesignPoint(100, 20, 350, 0.5),
        runway.DesignPoint(25, 10, 150, 0.5))}
    for r in rows.values():
        legs = (r["median_detection_window"] >= runway.A13_MIN_WINDOW,
                r["recall_ceiling"] >= runway.A13_MIN_CEILING)
        assert r["clears_a13"] == (legs[0] and legs[1]), r
    df = runway.scan(facts, (25, 100), (10, 20), (150, 350))
    assert len(df) == 8 and "clears_a13" in df
    assert df["clears_a13"].iloc[0] >= df["clears_a13"].iloc[-1]
    return (f"{int(df['clears_a13'].sum())} of {len(df)} grid designs clear both "
            "legs; a wide window with a low ceiling does not pass, and the scan "
            "sorts clearing designs first at the LOWEST theta -- runway bought by "
            "reducing dead time ranks above runway bought by redefining the event")


def t_preregistration_names_both_outcomes():
    """runway: the reading is on disk before the runs, for both directions"""
    with tempfile.TemporaryDirectory() as td:
        dp = runway.DesignPoint(25, 10, 150, 0.5)
        p = runway.write_preregistration(Path(td) / "pre.json", dp,
                                         {"median_detection_window": 14.0,
                                          "recall_ceiling": 0.95},
                                         "kappa_neg_mass", ["lsv", "csad_cck"])
        doc = json.loads(Path(p).read_text())
    keys = doc["readings_declared_in_advance"]
    assert "paired_advantage_stays_negative" in keys
    assert "paired_advantage_turns_positive" in keys
    assert any("theta" in n for n in doc["not_permitted"])
    assert doc["design"]["window"] == 25 and doc["written_utc"]
    return (f"{len(keys)} readings declared in advance, including the one that "
            "kills L2; without this a negative-turned-positive is indistinguishable "
            "from a lead that was always there")


TESTS = [
    t_grid_reproduces_the_adapter_projection,
    t_runway_matches_the_measured_timing,
    t_dead_time_is_what_moves_the_runway,
    t_theta_buys_runway_by_shrinking_the_eligible_set,
    t_a13_threshold_is_not_a_free_pass,
    t_preregistration_names_both_outcomes,
]


