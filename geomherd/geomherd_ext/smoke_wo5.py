
"""WO-5 smoke tests: the baseline-window units fix and mechanism orientation.

Imported by `geomherd_ext.smoke`. No cache, no config, no network.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from geomherd.geometry.ollivier_ricci import (
    augmented_forman_ricci,
    augmented_forman_ricci_reference,
)

from . import adapter, detect, mechanism
from .smoke_rebuild import _toy_slate


def t_baseline_window_is_cadence_invariant():
    """detect: the baseline window is specified in STEPS, so halving the cadence
    cannot silently double it"""
    a = detect.resolve_baseline_w(111, 10)          # the cadence D2 was pinned at
    b = detect.resolve_baseline_w(56, 20)           # the cadence the cache uses
    legacy = detect.resolve_baseline_w(56, 20, baseline_w=35)
    assert a["baseline_w"] == 35, a               # reproduces D2 exactly
    assert b["baseline_w"] == 18, b
    assert abs(a["fraction_of_trajectory"] - b["fraction_of_trajectory"]) < 0.02
    assert not a["too_large"] and not b["too_large"]
    assert legacy["too_large"] and legacy["post_baseline_snapshots"] == 21
    return (f"350 steps -> 35 snapshots at stride 10 and 18 at stride 20, both "
            f"~{a['fraction_of_trajectory']:.0%} of the run; the legacy 35 on a "
            f"56-snapshot cache is {legacy['fraction_of_trajectory']:.0%} and "
            f"leaves {legacy['post_baseline_snapshots']} snapshots to detect in")


def t_baseline_window_flags_itself():
    """detect: a window that swallows the trajectory is flagged, not left to look
    like a weak detector"""
    r = detect.resolve_baseline_w(56, 20, baseline_frac=0.62)
    assert r["too_large"] and r["fraction_of_trajectory"] > detect.MAX_BASELINE_FRACTION
    ok = detect.resolve_baseline_w(56, 20, baseline_frac=0.30)
    assert not ok["too_large"]
    assert detect.resolve_baseline_w(56, 20)["baseline_w"] < 56 - 2
    return (f"0.62 of the run trips the {detect.MAX_BASELINE_FRACTION:.0%} guard; "
            "without it a misconfigured window is indistinguishable in every "
            "table from a signal that does not work")


def _mechanism_slate(n=40, T=40, invert=True):
    """density rises with the event; `falling` falls with density, `rising` rises."""
    rng = np.random.default_rng(17)
    sup = np.arange(n) >= n // 2
    dens = np.zeros((n, T))
    falling = np.zeros((n, T))
    rising = np.zeros((n, T))
    noise = np.zeros((n, T))
    for i in range(n):
        ramp = np.clip((np.arange(T) - T * 0.4) / (T * 0.3), 0, 1) if sup[i] \
            else np.zeros(T)
        d = 0.25 + 0.40 * ramp + 0.01 * rng.normal(size=T)
        dens[i] = d
        falling[i] = 0.60 - 0.90 * d + 0.005 * rng.normal(size=T)
        rising[i] = 0.10 + 0.80 * d + 0.005 * rng.normal(size=T)
        noise[i] = rng.normal(size=T)
    raw = {"density": dens, "falling": falling, "rising": rising, "noise": noise}
    # `falling` is DECLARED higher-is-alarm, which is the error to be caught.
    from geomherd.evaluation.orientation import HIGHER_IS_ALARM
    for k in ("falling", "rising", "noise"):
        HIGHER_IS_ALARM.setdefault(k, True)
    scores = {k: v.copy() for k, v in raw.items()}
    tau = np.where(sup, int(T * 0.8), -1)
    return adapter.Slate(scores=scores, raw=raw, tau_star=tau,
                         event_label=tau >= 0, parameter_label=sup,
                         snap_stride=10, sweep_value=np.where(sup, 1.8, 0.8),
                         seeds=np.arange(n), content_hash="mech")


def t_mechanism_catches_a_backwards_declaration():
    """mechanism: a channel that FALLS with density is caught as contradicted"""
    sl = _mechanism_slate()
    cfg = detect.AlarmConfig(baseline_w=10)
    mt = mechanism.mechanism_table(sl, cfg)
    by = {r["signal"]: r for _, r in mt.iterrows()}
    assert by["falling"]["verdict"] == "CONTRADICTS", by["falling"].to_dict()
    assert by["rising"]["verdict"] == "AGREES"
    assert by["noise"]["verdict"] == "UNDETERMINED"
    assert by["falling"]["calm_slope_vs_density"] < 0
    assert by["falling"]["calm_r2"] > 0.5
    return (f"'falling' slope {by['falling']['calm_slope_vs_density']:+.3f} at R2 "
            f"{by['falling']['calm_r2']:.3f} -> CONTRADICTS; 'rising' AGREES; pure "
            "noise stays UNDETERMINED rather than being re-declared on a "
            "meaningless coefficient")


def t_mechanism_is_label_free():
    """mechanism: inverting every label cannot change the verdict"""
    sl = _mechanism_slate()
    cfg = detect.AlarmConfig(baseline_w=10)
    a = mechanism.mechanism_table(sl, cfg)[["signal", "calm_slope_vs_density",
                                            "calm_r2", "verdict"]]
    sl.event_label = ~sl.event_label
    sl.parameter_label = ~sl.parameter_label
    b = mechanism.mechanism_table(sl, cfg)[["signal", "calm_slope_vs_density",
                                            "calm_r2", "verdict"]]
    assert a.reset_index(drop=True).equals(b.reset_index(drop=True))
    return ("bit-identical after inverting every label -- so the re-declaration "
            "cannot be steered by the outcome it will be scored against, which "
            "is the whole reason it is admissible at all")


def t_mechanism_fit_is_causal():
    """mechanism: only pre-baseline snapshots enter the fit"""
    sl = _mechanism_slate()
    cfg = detect.AlarmConfig(baseline_w=10)
    v1 = mechanism.mechanism_orientation(sl, "falling", cfg.baseline_w)
    sl.raw["falling"][:, 10:] = 999.0            # destroy every post-baseline value
    sl.raw["density"][:, 10:] = -999.0
    v2 = mechanism.mechanism_orientation(sl, "falling", cfg.baseline_w)
    assert abs(v1.slope - v2.slope) < 1e-12 and v1.verdict == v2.verdict
    return (f"slope {v1.slope:+.4f} unchanged after corrupting every snapshot at "
            "or after the baseline -- no post-event value can reach the fit")


def t_applying_orientation_leaves_raw_intact():
    """mechanism: applying a flip changes `scores` only, so audits still recompute"""
    sl = _mechanism_slate()
    cfg = detect.AlarmConfig(baseline_w=10)
    before = sl.raw["falling"].copy()
    mt = mechanism.mechanism_table(sl, cfg)
    flipped = mechanism.apply_mechanism_orientation(sl, mt)
    assert flipped == ["falling"], flipped
    assert np.array_equal(sl.raw["falling"], before)
    assert np.allclose(sl.scores["falling"], -before)
    assert np.allclose(sl.scores["rising"], sl.raw["rising"])
    return ("flipped ['falling'] in `scores`; `raw` is byte-identical, so the "
            "mechanism table that justified the change can always be recomputed "
            "against the series as stored")


def t_forman_is_warning_free_on_a_degenerate_graph():
    """geometry: near-zero weights no longer produce 0*inf on off-edge cells"""
    import warnings
    W = np.zeros((6, 6))
    W[0, 1] = W[1, 0] = 1e-12                    # denormal-small real edge
    for i in (2, 3, 4):
        for j in (2, 3, 4):
            if i != j:
                W[i, j] = 0.9
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        K = augmented_forman_ricci(W)
        R = augmented_forman_ricci_reference(W)
    rt = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not rt, [str(w.message) for w in rt]
    assert np.array_equal(np.isfinite(K), np.isfinite(R))
    assert np.isnan(K[0, 2]) and np.isfinite(K[2, 3])
    return ("no RuntimeWarning on a graph with a 1e-12 edge; the support mask is "
            "applied before the arithmetic, not after it")


TESTS = [
    t_baseline_window_is_cadence_invariant,
    t_baseline_window_flags_itself,
    t_mechanism_catches_a_backwards_declaration,
    t_mechanism_is_label_free,
    t_mechanism_fit_is_causal,
    t_applying_orientation_leaves_raw_intact,
    t_forman_is_warning_free_on_a_degenerate_graph,
]


