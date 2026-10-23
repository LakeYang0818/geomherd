
"""Choosing a channel without letting the choice contaminate its own test.

**The leak this closes.** WO-5's Step 3 picked the primary channel by
out-of-fold increment over density on the full sample, and Step 4 then evaluated
that channel's frontier on the same 800 trajectories. The *increment* was honest
-- it was scored out of fold -- but the *selection* was not: choosing the best of
nine candidates on a sample and then reporting its performance on that sample is
a maximum, not an estimate, and it is optimistically biased by roughly the
spread of the nine. With `kappa_neg_mean` at +0.036 and `kappa_neg_mass` at
+0.018 the gap between first and second is smaller than that bias plausibly is.

`nested_selection` fixes it the only way that costs nothing: an outer loop over
seed blocks in which the channel is chosen on the training blocks and scored on
the held-out block, never both. The reported number is then an estimate of "the
performance of a procedure that selects a channel", which is what a reader gets
if they run the pipeline, rather than "the performance of the channel that won
here".

**The control family this adds.** WO-5 tested dominance against the price-graph
comparators only, and reported "dominates at every budget". On the same run,
`dyad_node_share` posted a censored lead of 19.2 steps at FAR 0.05 against 2.7
for the curvature channel, and `largest_component_frac` 23.8 against 9.1 at
0.10. Those are *counts of connected components* on the same agent graph -- no
optimal transport at all. Beating price graphs is a much weaker claim than
beating the free statistics of the graph the method already builds, and a
reviewer will find these before the second page.

So dominance is reported against three families, separately:

    price   the external comparators the paper argues with
    struct  density and component structure -- FREE on the same graph
    flow    the Ricci-flow channels

A curvature claim survives `struct` or it is a claim about having built a graph.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomherd.statistics import auroc

from . import detect, enhance
from .adapter import Slate

__all__ = ["CONTROL_FAMILIES", "family_of", "nested_selection",
           "dominance_by_family", "cofire_diagnostics", "tau_star_timing"]

#: Free statistics of the agent graph. If curvature cannot beat these, the
#: contribution is the graph, not the geometry.
STRUCTURE_CONTROLS = ("density", "n_components", "largest_component_frac",
                      "dyad_node_share", "dyad_edge_share")
PRICE_CONTROLS = ("srinivasan", "sandhu", "lap_csad", "jiang", "csad_cck",
                  "lsv", "aa_mi", "veff", "scheffer")
FLOW_CONTROLS = ("tau_sing", "tau_sing_censored", "neck_margin")

CONTROL_FAMILIES = {"struct": STRUCTURE_CONTROLS, "price": PRICE_CONTROLS,
                    "flow": FLOW_CONTROLS}


def family_of(signal: str) -> str:
    for fam, members in CONTROL_FAMILIES.items():
        if signal in members:
            return fam
    return "geometry"


# ------------------------------------------------------------------ selection
def nested_selection(sl: Slate, cfg: detect.AlarmConfig, candidates,
                     label: str = "event", n_folds: int = 5,
                     control: str = "density") -> dict:
    """Select on the training blocks, score on the held-out block. Never both.

    Returns the held-out AUROC of the *selection procedure*, the per-fold
    winner, and how often the full-sample winner is reproduced.

    Read `selection_stability` with care in one direction only. LOW stability is
    informative -- a channel winning 2 of 5 folds is a coin flip dressed as a
    result. HIGH stability is not: leave-one-fold-out training sets overlap by
    (k-1)/k, so the same channel wins repeatedly for the same accidental reason,
    and the smoke suite demonstrates nine pure-noise channels reaching full
    stability. Only `optimism` -- the gap between the full-sample maximum and the
    held-out estimate -- prices the selection.
    """
    y = sl.label(label).astype(int)
    cands = [c for c in candidates if c in sl.scores
             and np.isfinite(sl.scores[c]).any()]
    if not cands:
        return {"error": "no candidate channels present"}
    peaks = {c: detect.peak_statistic(sl.scores[c], cfg) for c in cands}
    d = detect.peak_statistic(sl.scores[control], cfg) if control in sl.scores \
        else None

    folds = enhance.seed_blocks(sl, n_folds)
    rows, held = [], np.full(sl.n, np.nan)
    for k, test in enumerate(folds):
        train = ~test
        if train.sum() < 10 or test.sum() < 2 or len(np.unique(y[train])) < 2:
            continue
        scored = {}
        for c in cands:
            v = peaks[c]
            m = train & np.isfinite(v)
            if m.sum() < 10 or len(np.unique(y[m])) < 2:
                continue
            scored[c] = auroc(v[m], y[m])
        if not scored:
            continue
        win = max(scored, key=lambda c: scored[c])
        te = test & np.isfinite(peaks[win])
        a_out = auroc(peaks[win][te], y[te]) if te.sum() >= 2 else np.nan
        held[te] = peaks[win][te]
        rows.append({"fold": k, "winner_on_train": win,
                     "auroc_train": scored[win], "auroc_heldout": a_out,
                     "n_test": int(te.sum())})
    df = pd.DataFrame(rows)
    full = {c: auroc(peaks[c], y) for c in cands}
    full_win = max(full, key=lambda c: full[c])
    ok = np.isfinite(held)
    stability = float((df["winner_on_train"] == full_win).mean()) if len(df) else np.nan
    return {
        "per_fold": df,
        "full_sample_winner": full_win,
        "full_sample_auroc": full[full_win],
        "nested_auroc": float(auroc(held[ok], y[ok])) if ok.sum() > 2 else np.nan,
        "selection_stability": stability,
        "optimism": (full[full_win] - float(auroc(held[ok], y[ok])))
        if ok.sum() > 2 else np.nan,
        "n_candidates": len(cands),
        "density_auroc": float(auroc(d, y)) if d is not None else np.nan,
    }


# ------------------------------------------------------------------ dominance
def dominance_by_family(frontier_df: pd.DataFrame, ours: str,
                        metric: str = "censored_mean_lead_steps") -> pd.DataFrame:
    """Our lead against the best member of each control family, per budget.

    Reported separately rather than pooled: "beats every price-graph comparator"
    and "beats counting the components of its own graph" are different claims and
    only the second one is about curvature.
    """
    rows = []
    for b in sorted(frontier_df["budget"].unique()):
        sub = frontier_df[frontier_df["budget"] == b]
        if ours not in set(sub["signal"]):
            continue
        mine = float(sub.loc[sub["signal"] == ours, metric].iloc[0])
        row = {"budget": float(b), "ours": ours, "ours_value": mine}
        for fam, members in CONTROL_FAMILIES.items():
            v = sub[sub["signal"].isin(members)][metric]
            best = float(v.max()) if len(v) else np.nan
            arg = (str(sub.loc[v.idxmax(), "signal"])
                   if len(v) and np.isfinite(best) else None)
            row[f"best_{fam}"] = best
            row[f"best_{fam}_signal"] = arg
            row[f"beats_{fam}"] = bool(np.isfinite(best) and mine > best)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- diagnostics
def cofire_diagnostics(sl: Slate, ours: str, others, cfg: detect.AlarmConfig,
                       budget: float, label: str = "event") -> pd.DataFrame:
    """Why the frontier and the paired test can disagree.

    WO-5 had our channel dominating every price comparator on censored lead
    while posting NEGATIVE median advantage against three of them on the co-fire
    set. Both are true and they measure different things: the censored frontier
    rewards firing at all, the paired test asks who fired first *given that both
    did*. A detector with higher recall wins the first and can lose the second.

    This table puts the two side by side so the tension is stated rather than
    resolved by choosing whichever is more flattering.
    """
    y = sl.label(label)
    neg = ~y
    tau = np.where(y, sl.tau_star, -1)
    elig = tau >= 0

    def alarms(name):
        X = sl.scores[name]
        S = detect.statistic_matrix(X, cfg)
        thr = detect.threshold_for_far(detect.peak_statistic(X, cfg, stat=S)[neg],
                                       budget)
        if not np.isfinite(thr):
            return np.full(sl.n, -1, dtype=int)
        return detect.alarm_from_threshold(X, cfg, thr, stat=S)

    a = alarms(ours)
    fa = elig & (a >= 0) & (a <= tau)
    rows = []
    for o in others:
        if o not in sl.scores:
            continue
        b = alarms(o)
        fb = elig & (b >= 0) & (b <= tau)
        both = fa & fb
        only_us = fa & ~fb
        adv = ((tau - a) - (tau - b)).astype(float)[both] * sl.snap_stride
        rows.append({
            "other": o, "family": family_of(o), "budget": float(budget),
            "recall_ours": float(fa[elig].mean()) if elig.any() else np.nan,
            "recall_other": float(fb[elig].mean()) if elig.any() else np.nan,
            "n_cofire": int(both.sum()),
            "n_only_ours": int(only_us.sum()),
            "n_only_other": int((fb & ~fa).sum()),
            "median_advantage_steps_on_cofire": float(np.median(adv)) if adv.size else np.nan,
            "frac_we_fire_first": float((adv > 0).mean()) if adv.size else np.nan,
            # The censored view credits the trajectories only we fire on; the
            # paired view discards them. This column is the size of that gap.
            "censored_lead_ours_steps": float(
                np.where(fa, (tau - a), 0.0)[elig].mean() * sl.snap_stride)
            if elig.any() else np.nan,
            "censored_lead_other_steps": float(
                np.where(fb, (tau - b), 0.0)[elig].mean() * sl.snap_stride)
            if elig.any() else np.nan,
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["frontier_says_we_win"] = (df["censored_lead_ours_steps"]
                                      > df["censored_lead_other_steps"])
        df["paired_says_we_win"] = df["median_advantage_steps_on_cofire"] > 0
        df["verdicts_disagree"] = (df["frontier_says_we_win"]
                                   != df["paired_says_we_win"])
    return df


def tau_star_timing(sl: Slate, baseline_w: int) -> dict:
    """Where events sit relative to the baseline window -- the recall ceiling.

    A detector cannot fire before `baseline_w`, so an event at or before it is
    structurally undetectable however good the signal is. `reachable_fraction`
    is the highest recall any detector in this configuration can attain, and
    every recall in the frontier should be read against it rather than against 1.
    """
    tau = sl.tau_star
    have = tau >= 0
    t = tau[have].astype(float)
    if t.size == 0:
        return {"n_eligible": 0, "reachable_fraction": float("nan")}
    reachable = float((t > baseline_w).mean())
    return {
        "n_eligible": int(t.size),
        "baseline_w": int(baseline_w),
        "tau_star_min": float(t.min()), "tau_star_median": float(np.median(t)),
        "tau_star_max": float(t.max()),
        "n_before_baseline": int((t <= baseline_w).sum()),
        "reachable_fraction": reachable,
        "median_detection_window_snapshots": float(np.median(t) - baseline_w),
    }


