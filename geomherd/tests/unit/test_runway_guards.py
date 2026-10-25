
"""Locks on the three guards that were added after the manuscript audit.

Each test encodes a number that reached a document in a form the evidence did
not support. They are written against a synthetic panel rather than a fixture on
disk so they keep passing when the cache is re-keyed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from geomherd.evaluation.metrics import (
    agent_vs_price_lag,
    infer_cadence,
    lead_summary,
    runway_diagnostics,
)
from geomherd.evaluation.orientation import HIGHER_IS_ALARM, mechanism_audit
from geomherd.evaluation.slate import family_of, reportable_slate

DEAD_TIME = 300.0
STRIDE = 20.0


def _panel(n_super=60, n_sub=40, *, fire_at_dead_time=True, seed=0,
           event_lo=400, event_hi=1100, signals=("kappa_bar", "srinivasan")):
    """A panel in the shape `build_panel` produces.

    `fire_at_dead_time` is the switch the guards exist to catch: when True every
    alarm lands on the first eligible snapshot, so the lead is the event time
    minus a constant and carries no timing information at all.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_super + n_sub):
        is_super = i < n_super
        event_t = float(rng.integers(event_lo, event_hi)) if is_super else -1.0
        # Alarms live on the snapshot lattice at or after the dead time, which
        # is what the detector can actually do. Letting a fixture alarm earlier
        # than the dead time would make the guards untestable, since the dead
        # time is inferred from the earliest alarm in the panel.
        if fire_at_dead_time:
            alarm_t = DEAD_TIME
        else:
            target = (event_t - 200.0) if is_super else 900.0
            k = max(0, int(round((target - DEAD_TIME) / STRIDE)))
            alarm_t = DEAD_TIME + k * STRIDE
        lead = (event_t - alarm_t) if event_t >= 0 else np.nan
        for sig in signals:
            rows.append({
                "signal": sig, "alarm_idx": (alarm_t - DEAD_TIME) / STRIDE,
                "alarm_t": alarm_t, "lead": lead,
                "lead_positive": lead if (np.isfinite(lead) and lead > 0) else np.nan,
                "score": float(rng.normal(3.0 if is_super else 0.0, 1.0)),
                "fired": True, "sweep_value": 1.8 if is_super else 0.6,
                "seed": i, "supercritical": is_super, "event_t": event_t,
                "has_event": event_t >= 0, "horizon": 1200, "n_snapshots": 56,
            })
    return pd.DataFrame(rows)


def test_cadence_is_read_off_the_panel():
    dead, stride = infer_cadence(_panel(fire_at_dead_time=False))
    assert dead == pytest.approx(DEAD_TIME)
    assert stride == pytest.approx(STRIDE)


def test_events_inside_the_dead_time_are_counted():
    p = _panel(event_lo=100, event_hi=1100, fire_at_dead_time=False)
    rw = runway_diagnostics(p)
    assert rw["n_events_before_dead_time"] > 0
    assert rw["recall_ceiling"] < 1.0


def test_short_runway_makes_the_lead_unreportable():
    # Events land just after the dead time, so there is no room to anticipate.
    p = _panel(event_lo=320, event_hi=360, fire_at_dead_time=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = lead_summary(p, "kappa_bar", n_boot=50)
    assert not s["runway_ok"]
    assert not s["lead_reportable"]


def test_firing_at_the_dead_time_shows_up_as_length_bias():
    p = _panel(fire_at_dead_time=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = lead_summary(p, "kappa_bar", n_boot=50)
        assert any("event time" in str(x.message) for x in w)
    assert s["frac_fired_at_earliest_snapshot"] == pytest.approx(1.0)
    assert s["lead_vs_event_corr"] > 0.99
    assert abs(s["lead_vs_alarm_corr"]) < 1e-6 or np.isnan(s["lead_vs_alarm_corr"])


def test_a_detector_that_times_the_event_does_not_trip_the_guard():
    p = _panel(fire_at_dead_time=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = lead_summary(p, "kappa_bar", n_boot=50)
    assert s["frac_fired_at_earliest_snapshot"] < 0.5


def test_paired_set_refuses_the_unfiltered_construction():
    p = _panel()
    ok = agent_vs_price_lag(p, "kappa_bar", ["srinivasan"], n_boot=50)
    assert ok["reportable"]
    assert ok["audit"]["n_paired"] <= ok["audit"]["cofire_bound"]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        loose = agent_vs_price_lag(p, "kappa_bar", ["srinivasan"], n_boot=50,
                                   supercritical_only=False, require_event=False,
                                   require_pre_event=False)
        assert any("diagnostic contrast" in str(x.message) for x in w)
    assert not loose["reportable"]
    # The looser set is strictly larger, which is the whole problem with it.
    assert loose["audit"]["n_paired"] >= ok["audit"]["n_paired"]


def test_slate_puts_the_free_structural_family_in_the_same_table():
    p = _panel(signals=("kappa_bar", "density", "srinivasan"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sl = reportable_slate(p, n_boot_lead=50, n_boot_auroc=50)
    fams = set(sl["family"])
    assert {"geometry", "structural", "price_graph"} <= fams
    assert "lead_reportable" in sl.columns
    assert family_of("density") == "structural"


def test_mechanism_redeclarations_are_disclosed_and_applied():
    rows = {r["signal"]: r for r in mechanism_audit()}
    assert set(rows) == {"beta_minus", "kappa_neg_mass", "kappa_neg_mean"}
    for sig, r in rows.items():
        assert r["changed"], f"{sig} is listed but its direction did not change"
        assert HIGHER_IS_ALARM[sig] is not r["previously_declared"]
        assert r["within_trajectory_sign_consistency"] >= 0.90
    # The bridge fraction falls as the graph densifies, so down is alarming.
    assert HIGHER_IS_ALARM["beta_minus"] is False
    assert HIGHER_IS_ALARM["beta_minus_guarded"] is False


