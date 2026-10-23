
"""WO-6 smoke tests: nested selection, control families, co-fire diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomherd.geometry import curvature_matrix, reset_solver_stats, solver_stats

from . import detect, select
from .adapter import Slate


def _slate(n=60, T=40, seed=3):
    """One real channel, seven noise channels, and a strong density control."""
    rng = np.random.default_rng(seed)
    sup = np.arange(n) >= n // 2
    scores = {}
    ramp = np.vstack([np.clip((np.arange(T) - T * .4) / (T * .3), 0, 1)
                      if s else np.zeros(T) for s in sup])
    scores["density"] = 0.25 + 0.40 * ramp + 0.01 * rng.normal(size=(n, T))
    scores["kappa_neg_mean"] = 0.20 + 0.50 * ramp + 0.02 * rng.normal(size=(n, T))
    for k in ("kappa_neg_mass", "beta_minus", "kappa_pos_mean", "kappa_pos_mass",
              "kappa_pos_frac", "kappa_bar", "tau_sing", "neck_margin",
              "n_components", "largest_component_frac", "dyad_node_share",
              "dyad_edge_share", "lsv", "csad_cck"):
        scores[k] = rng.normal(size=(n, T))
    tau = np.where(sup, int(T * .85), -1)
    return Slate(scores=scores, raw={k: v.copy() for k, v in scores.items()},
                 tau_star=tau, event_label=tau >= 0, parameter_label=sup,
                 snap_stride=10, sweep_value=np.where(sup, 1.8, 0.8),
                 seeds=np.arange(n), content_hash="sel")


def t_nested_selection_reports_its_own_optimism():
    """select: choosing the best of nine on a sample and scoring it there is biased"""
    sl = _slate()
    cfg = detect.AlarmConfig(baseline_w=8)
    r = select.nested_selection(sl, cfg, [
        "kappa_neg_mean", "kappa_neg_mass", "beta_minus", "kappa_pos_mean",
        "kappa_pos_mass", "kappa_pos_frac", "kappa_bar", "tau_sing",
        "neck_margin"], n_folds=5)
    assert r["full_sample_winner"] == "kappa_neg_mean", r["full_sample_winner"]
    assert np.isfinite(r["nested_auroc"]) and np.isfinite(r["optimism"])
    assert len(r["per_fold"]) == 5
    assert set(r["per_fold"].columns) >= {"winner_on_train", "auroc_heldout"}
    return (f"full-sample {r['full_sample_auroc']:.3f} vs nested "
            f"{r['nested_auroc']:.3f} (optimism {r['optimism']:+.3f}); the real "
            f"channel wins {r['selection_stability']:.0%} of folds against 8 "
            "pure-noise candidates")


def t_pure_noise_still_produces_a_winner():
    """select: nine noise channels yield a max above chance, and stability is not evidence"""
    sl = _slate()
    cfg = detect.AlarmConfig(baseline_w=8)
    noise = ["kappa_neg_mass", "beta_minus", "kappa_pos_mean", "kappa_pos_mass",
             "kappa_pos_frac", "kappa_bar", "tau_sing", "neck_margin", "lsv"]
    r = select.nested_selection(sl, cfg, noise, n_folds=5)
    assert r["full_sample_auroc"] > 0.5, r["full_sample_auroc"]
    assert len(r["per_fold"]) == 5 and np.isfinite(r["nested_auroc"])
    assert np.isfinite(r["selection_stability"])
    return (f"nine PURE NOISE channels still yield a full-sample maximum of "
            f"{r['full_sample_auroc']:.3f}, and one of them wins "
            f"{r['selection_stability']:.0%} of folds -- because "
            "leave-one-fold-out training sets overlap by 80%, so the same "
            "accident wins every time. High stability is evidence of overlapping "
            "folds, never of a channel; only the held-out gap prices a selection")


def t_families_are_disjoint_and_structure_is_free():
    """select: the control families partition the comparators, structure included"""
    fams = select.CONTROL_FAMILIES
    seen = [s for m in fams.values() for s in m]
    assert len(seen) == len(set(seen)), "a signal is in two families"
    assert select.family_of("n_components") == "struct"
    assert select.family_of("largest_component_frac") == "struct"
    assert select.family_of("srinivasan") == "price"
    assert select.family_of("tau_sing") == "flow"
    assert select.family_of("kappa_pos_mean") == "geometry"
    return (f"{len(fams)} disjoint families covering {len(seen)} comparators; "
            f"{len(select.STRUCTURE_CONTROLS)} of them are counts on the agent "
            "graph that cost no optimal transport, which is the comparison the "
            "price-graph-only test was not making")


def t_dominance_splits_price_from_structure():
    """select: a channel can beat every price comparator and lose to a free one"""
    ft = pd.DataFrame([
        {"signal": "kappa_neg_mean", "budget": .05, "censored_mean_lead_steps": 2.7},
        {"signal": "srinivasan", "budget": .05, "censored_mean_lead_steps": 2.4},
        {"signal": "sandhu", "budget": .05, "censored_mean_lead_steps": 1.1},
        {"signal": "dyad_node_share", "budget": .05, "censored_mean_lead_steps": 19.2},
        {"signal": "tau_sing", "budget": .05, "censored_mean_lead_steps": 0.4},
    ])
    d = select.dominance_by_family(ft, "kappa_neg_mean")
    row = d.iloc[0]
    assert bool(row["beats_price"]) and bool(row["beats_flow"])
    assert not bool(row["beats_struct"])
    assert row["best_struct_signal"] == "dyad_node_share"
    return ("beats price 2.7 > 2.4 and flow 2.7 > 0.4, loses to structure "
            "2.7 < 19.2 (dyad_node_share) -- the WO-5 numbers exactly, and "
            "'dominates every comparator' was true only of the family it tested")


def t_cofire_explains_a_disagreement():
    """select: higher recall wins the censored frontier and can lose the paired test"""
    sl = _slate()
    cfg = detect.AlarmConfig(baseline_w=8)
    cd = select.cofire_diagnostics(sl, "kappa_neg_mean",
                                   ["density", "lsv", "csad_cck"], cfg, 0.25)
    assert len(cd) == 3
    for c in ("n_cofire", "n_only_ours", "median_advantage_steps_on_cofire",
              "censored_lead_ours_steps", "verdicts_disagree"):
        assert c in cd.columns, c
    assert (cd["n_cofire"] <= np.minimum(cd["recall_ours"],
                                         cd["recall_other"]) * sl.n + 1).all()
    return (f"{len(cd)} comparators with co-fire counts, the trajectories only we "
            "fire on, and both verdicts in the same row -- so the tension is "
            "stated rather than resolved by quoting the flattering one")


def t_recall_ceiling_is_structural():
    """select: an event at or before the baseline window can never be preceded"""
    sl = _slate(T=40)
    early = select.tau_star_timing(sl, baseline_w=39)
    fine = select.tau_star_timing(sl, baseline_w=8)
    assert early["reachable_fraction"] == 0.0
    assert fine["reachable_fraction"] == 1.0
    assert fine["median_detection_window_snapshots"] == 34 - 8
    return ("with the window at 39 of 40 snapshots the attainable recall is "
            "exactly 0.000 -- a configuration reporting 'recall 0.02' there is "
            "reporting the window, and nothing about the signal")


def t_solver_nonconvergence_is_counted():
    """transport: solves are counted, so an approximate curvature is reportable"""
    reset_solver_stats()
    assert solver_stats()["total_calls"] == 0
    rng = np.random.default_rng(0)
    W = rng.uniform(0.3, 1, (10, 10))
    W = np.triu(W, 1)
    W = W + W.T
    W[W < 0.5] = 0.0
    curvature_matrix(W)
    st = solver_stats()
    assert st["total_calls"] > 0
    assert 0.0 <= st["nonconvergence_rate"] <= 1.0
    return (f"{st['total_calls']} solves counted, {st['total_nonconverged']} "
            "non-converged; POT warns once per process and then returns its best "
            "iterate, so without this a wrong curvature is silent")


TESTS = [
    t_nested_selection_reports_its_own_optimism,
    t_pure_noise_still_produces_a_winner,
    t_families_are_disjoint_and_structure_is_free,
    t_dominance_splits_price_from_structure,
    t_cofire_explains_a_disagreement,
    t_recall_ceiling_is_structural,
    t_solver_nonconvergence_is_counted,
]


