
"""Aggregate metrics: lead, recall, false alarms, discrimination, paired tests.

[CHANGED] Three additions, all of them guards on numbers that reached a
manuscript in a form the evidence did not support.

1. **Runway.** A detector cannot fire before its baseline has been estimated, so
   there is a dead time of `graph window + baseline_window x stride` at the head
   of every trajectory. Any event landing inside it is undetectable, and the
   largest lead arithmetically available on a trajectory is `event_t - dead_time`.
   `lead_summary` now reports that ceiling, the detection window in snapshots,
   and a `lead_reportable` flag that is False when the median detection window
   is too short for a lead number to mean anything.

2. **Length bias.** When a detector fires at the earliest eligible snapshot on
   most trajectories, its "lead" is `event_t` minus a constant, so the lead
   distribution is the event-time distribution and carries no information about
   detection. The two correlations that reveal this cost nothing to compute and
   are now columns: a detector whose lead correlates with the event time and not
   with its own alarm time is measuring when the event happened.

3. **Paired-set bound.** `n_paired` cannot exceed the number of eligible
   trajectories. Recording the bound alongside the count is what makes an
   impossible pairing visible in the artifact rather than in review.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from geomherd.statistics import (
    auroc_with_bootstrap_ci,
    cluster_bootstrap_lead,
    holm_bonferroni,
    paired_bootstrap_median_diff,
    wilson_ci,
)

#: Below this many snapshots between the first eligible alarm and the event,
#: a median lead is length bias rather than anticipation. Five is the smallest
#: window in which a CUSUM can accumulate and still precede the event.
MIN_RUNWAY_SNAPSHOTS = 5

#: Above this correlation between lead and event time, the lead statistic is a
#: re-description of when the event happened.
LEAD_EVENT_CORR_WARN = 0.7


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    if np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def infer_cadence(panel: pd.DataFrame) -> tuple[float, float]:
    """(dead_time, stride) in simulator steps, read off the panel itself.

    Taking these from the panel rather than from a config is deliberate. The
    config that a result was produced under is frequently not the config sitting
    in the repository, and every number here has to describe the run that
    actually happened.
    """
    at = panel["alarm_t"].to_numpy(dtype=float)
    at = at[np.isfinite(at)]
    if at.size == 0:
        return float("nan"), float("nan")
    dead_time = float(at.min())
    u = np.unique(at)
    if u.size > 1:
        d = np.diff(u)
        d = d[d > 0]
        stride = float(d.min()) if d.size else float("nan")
    else:
        hz = float(panel["horizon"].median())
        ns = float(panel["n_snapshots"].median())
        stride = hz / ns if ns else float("nan")
    return dead_time, stride


def runway_diagnostics(panel: pd.DataFrame,
                       min_runway_snapshots: int = MIN_RUNWAY_SNAPSHOTS) -> dict:
    """Signal-independent: how much room the design leaves for a lead at all."""
    dead_time, stride = infer_cadence(panel)
    traj = panel.drop_duplicates(subset=["sweep_value", "seed"])
    ev = traj[traj["has_event"].astype(bool)]
    et = ev["event_t"].to_numpy(dtype=float)
    n_ev = int(et.size)
    stranded = int((et <= dead_time).sum()) if n_ev else 0
    room = et - dead_time
    room = room[room > 0]
    med_room = float(np.median(room)) if room.size else float("nan")
    win_snaps = (med_room / stride) if (stride and np.isfinite(stride)) else float("nan")
    return {
        "dead_time_steps": dead_time,
        "stride_steps": stride,
        "n_events": n_ev,
        "n_events_before_dead_time": stranded,
        "recall_ceiling": (n_ev - stranded) / n_ev if n_ev else float("nan"),
        "attainable_lead_median_steps": med_room,
        "median_detection_window_snapshots": win_snaps,
        "min_runway_snapshots": int(min_runway_snapshots),
        "runway_ok": bool(np.isfinite(win_snaps) and win_snaps >= min_runway_snapshots),
    }


def lead_summary(panel: pd.DataFrame, signal: str, n_boot: int = 10000,
                 alpha: float = 0.05,
                 min_runway_snapshots: int = MIN_RUNWAY_SNAPSHOTS) -> dict:
    d = panel[panel.signal == signal]
    ev = d[d.has_event]
    sub = d[~d.supercritical]

    lp = ev["lead_positive"].to_numpy(dtype=float)
    valid = np.isfinite(lp)
    med, ci = cluster_bootstrap_lead(lp[valid], ev["seed"].to_numpy()[valid],
                                     n_boot=n_boot, alpha=alpha)
    n_ev = int(len(ev))
    n_hit = int(valid.sum())
    recall = n_hit / n_ev if n_ev else float("nan")
    n_sub = int(len(sub))
    n_fa = int(sub["fired"].sum())
    far = n_fa / n_sub if n_sub else float("nan")
    # Per-unit-time false alarm rate: a run-length view is what a practitioner
    # needs, since FAR-per-trajectory is not comparable across horizons.
    snaps = float(sub["n_snapshots"].mean()) if n_sub else float("nan")
    arl0 = (snaps / far) if (far and np.isfinite(far) and far > 0) else float("inf")

    # ---- runway and length bias ------------------------------------------
    rw = runway_diagnostics(panel, min_runway_snapshots)
    dead_time = rw["dead_time_steps"]
    fired = d[d["fired"].astype(bool)]
    at = fired["alarm_t"].to_numpy(dtype=float)
    frac_earliest = (float(np.mean(np.isclose(at, dead_time)))
                     if at.size and np.isfinite(dead_time) else float("nan"))

    both = ev[ev["fired"].astype(bool)]
    lead_all = both["event_t"].to_numpy(dtype=float) - both["alarm_t"].to_numpy(dtype=float)
    corr_event = _corr(lead_all, both["event_t"].to_numpy(dtype=float))
    corr_alarm = _corr(lead_all, both["alarm_t"].to_numpy(dtype=float))

    ceiling = rw["attainable_lead_median_steps"]
    ratio = (med / ceiling) if (np.isfinite(med) and ceiling and np.isfinite(ceiling)
                                and ceiling > 0) else float("nan")
    # A conditional median lead above the pool-wide ceiling is length bias in
    # its purest form: the detector only fired on the trajectories that had
    # room, so its lead describes that subset and not the population.
    exceeds = bool(np.isfinite(ratio) and ratio > 1.0)
    reportable = bool(rw["runway_ok"]) and not exceeds
    if not rw["runway_ok"]:
        warnings.warn(
            f"lead for {signal!r} is not reportable: median detection window is "
            f"{rw['median_detection_window_snapshots']:.1f} snapshots against a "
            f"minimum of {min_runway_snapshots}. The value is returned for "
            f"diagnosis only.", RuntimeWarning, stacklevel=2)
    elif exceeds:
        warnings.warn(
            f"lead for {signal!r} is {med:.0f} steps against a pool-wide ceiling "
            f"of {ceiling:.0f}: it fired only on trajectories with above-median "
            f"runway, so this is length bias, not anticipation.",
            RuntimeWarning, stacklevel=2)
    elif np.isfinite(corr_event) and corr_event > LEAD_EVENT_CORR_WARN:
        warnings.warn(
            f"lead for {signal!r} correlates {corr_event:.2f} with the event time "
            f"and {corr_alarm:.2f} with its own alarm time: it is close to a "
            f"re-description of when the event happened.",
            RuntimeWarning, stacklevel=2)

    return {
        "signal": signal,
        "median_lead": med, "lead_ci_lo": ci[0], "lead_ci_hi": ci[1],
        "n_events": n_ev, "n_leading_alarms": n_hit,
        "recall": recall, "recall_ci": wilson_ci(n_hit, n_ev, alpha),
        "n_subcritical": n_sub, "n_false_alarms": n_fa,
        "far": far, "far_ci": wilson_ci(n_fa, n_sub, alpha),
        "arl0_snapshots": arl0,
        "fire_rate_all": float(d["fired"].mean()) if len(d) else float("nan"),
        # ---- guards ------------------------------------------------------
        "dead_time_steps": dead_time,
        "stride_steps": rw["stride_steps"],
        "attainable_lead_median_steps": ceiling,
        "lead_ceiling_ratio": ratio,
        "median_detection_window_snapshots": rw["median_detection_window_snapshots"],
        "n_events_before_dead_time": rw["n_events_before_dead_time"],
        "recall_ceiling": rw["recall_ceiling"],
        "frac_fired_at_earliest_snapshot": frac_earliest,
        "lead_vs_event_corr": corr_event,
        "lead_vs_alarm_corr": corr_alarm,
        "runway_ok": rw["runway_ok"],
        "lead_exceeds_pool_ceiling": exceeds,
        "lead_reportable": reportable,
    }


def score_discrimination(panel: pd.DataFrame, signal: str, n_boot: int = 2000,
                         alpha: float = 0.05, score_col: str = "score",
                         label_col: str = "supercritical") -> dict:
    """C6: AUROC on the CONTINUOUS excursion score.

    Defaults reproduce the submitted figure: whole-trajectory peak against the
    design label, which is regime classification. ``score_col="score_pre"`` with
    ``label_col="has_event"`` is the early-warning version: only snapshots
    before the event (or a time-matched pseudo-event) enter the score.
    """
    d = panel[panel.signal == signal]
    if score_col != "score":
        d = d[np.isfinite(d[score_col].to_numpy(dtype=float))]
    res = auroc_with_bootstrap_ci(d[score_col].to_numpy(dtype=float),
                                  d[label_col].to_numpy().astype(int),
                                  n_boot=n_boot, alpha=alpha)
    binv = auroc_with_bootstrap_ci(d["fired"].to_numpy().astype(float),
                                   d[label_col].to_numpy().astype(int),
                                   n_boot=n_boot, alpha=alpha)
    return {"signal": signal, "auroc_score": res["auroc"], "auroc_ci": res["ci"],
            "n": res.get("n"), "n_pos": res.get("n_pos"), "n_neg": res.get("n_neg"),
            "auroc_binarised_alarm": binv["auroc"],
            "score_col": score_col, "label_col": label_col,
            "note": "auroc_score is the reportable figure; the binarised value is "
                    "shown only to document how much it understates discrimination"}


def paired_comparison(panel: pd.DataFrame, method: str, baselines,
                      n_boot: int = 10000, alpha: float = 0.05,
                      co_firing_only: bool = True, statistic: str = "mean") -> pd.DataFrame:
    """Paired lead differences vs each baseline, Holm-corrected across the family."""
    piv = panel.pivot_table(index=["sweep_value", "seed"], columns="signal",
                            values="lead_positive", aggfunc="first")
    rows = []
    for b in baselines:
        if b not in piv.columns or method not in piv.columns:
            continue
        sub = piv[[method, b]]
        sub = sub.dropna() if co_firing_only else sub.fillna(0.0)
        r = paired_bootstrap_median_diff(sub[method].to_numpy(), sub[b].to_numpy(),
                                         n_boot=n_boot, alpha=alpha, statistic=statistic)
        rows.append({"baseline": b, **r})
    if not rows:
        return pd.DataFrame(columns=["baseline", "median_diff", "p_value", "p_holm"])
    df = pd.DataFrame(rows)
    h = holm_bonferroni(df["p_value"].to_numpy())
    df["p_holm"] = h["p_adjusted"]
    df["significant_holm"] = h["reject"]
    df["ci_lo"] = [c[0] for c in df["ci"]]
    df["ci_hi"] = [c[1] for c in df["ci"]]
    return df.drop(columns=["ci"])


def agent_vs_price_lag(panel: pd.DataFrame, agent_signal: str,
                       price_signals, n_boot: int = 10000, *,
                       supercritical_only: bool = True,
                       require_event: bool = True,
                       require_pre_event: bool = True) -> dict:
    """C4: same-event, same-trajectory lag between the agent alarm and the
    earliest price-graph alarm.

    This is the cleanest form of the thesis, paired within a trajectory, so it
    is immune to the sparsity that makes the binary metrics hard to read.

    [INVARIANT] "Both alarms fire before the event" is three conditions, and all
    three are enforced here rather than assumed. The previous version pivoted
    the whole panel on alarm_t with no filter, so a trajectory counted as a pair
    whenever both detectors fired *anywhere*: subcritical trajectories carrying
    no event at all, and supercritical trajectories where one or both alarms
    landed after tau*, were both silently included. At an operating point with a
    high subcritical alarm rate that inflates n_paired towards the full
    trajectory count and turns the headline claim into a statement about false
    alarms. Set the three flags to False only to reproduce that older, wider
    set; the returned `audit` block reports how many trajectories each filter
    removes so the number that reaches the paper can be traced back.

    [CHANGED] The result now carries `reportable`, False whenever any filter was
    disabled, and `audit.cofire_bound`, the count `n_paired` cannot exceed. A
    macro emitter or table builder is expected to refuse a row with
    `reportable=False`. The wider set stays reachable because a before/after on
    the same trajectories is the only honest way to show what the filter did,
    and unreachable code cannot be shown.
    """
    from geomherd.statistics import exact_sign_flip_p

    keys = ["sweep_value", "seed"]
    n_all = int(panel[keys].drop_duplicates().shape[0])
    filters = {"supercritical_only": bool(supercritical_only),
               "require_event": bool(require_event),
               "require_pre_event": bool(require_pre_event)}
    reportable = all(filters.values())

    d = panel
    if supercritical_only:
        d = d[d["supercritical"].astype(bool)]
    n_super = int(d[keys].drop_duplicates().shape[0])
    if require_event:
        d = d[d["has_event"].astype(bool)]
    n_eligible = int(d[keys].drop_duplicates().shape[0])

    def _audit(n_cofire=0, n_dropped=0, n_paired=0):
        return {"n_trajectories": n_all, "n_supercritical": n_super,
                "n_eligible": n_eligible, "n_cofire": n_cofire,
                "n_dropped_post_event": n_dropped, "n_paired": n_paired,
                "cofire_bound": n_eligible,
                "bound_violated": bool(n_paired > n_eligible)}

    empty = {"n_paired": 0, "median_lag": float("nan"), "ci_lo": float("nan"),
             "ci_hi": float("nan"), "frac_agent_first": float("nan"),
             "p_value": float("nan"), "price_signals_used": [],
             "filters": filters, "reportable": reportable, "audit": _audit()}
    if d.empty:
        return empty

    piv = d.pivot_table(index=keys, columns="signal", values="alarm_t", aggfunc="first")
    have = [s for s in price_signals if s in piv.columns]
    if agent_signal not in piv.columns or not have:
        return empty

    price_first = piv[have].min(axis=1)
    both = pd.DataFrame({"agent": piv[agent_signal], "price": price_first}).dropna()
    n_cofire = int(len(both))

    n_dropped_post = 0
    if require_pre_event and not both.empty:
        ev = (d.drop_duplicates(subset=keys)
                .set_index(keys)["event_t"]
                .reindex(both.index)
                .to_numpy(dtype=float))
        keep = ((both["agent"].to_numpy(dtype=float) < ev)
                & (both["price"].to_numpy(dtype=float) < ev)
                & np.isfinite(ev))
        n_dropped_post = int((~keep).sum())
        both = both[keep]

    audit = _audit(n_cofire, n_dropped_post, int(len(both)))
    if audit["bound_violated"]:
        warnings.warn(
            f"n_paired={audit['n_paired']} exceeds the co-fire bound "
            f"{audit['cofire_bound']}: this pairing counts trajectories that "
            f"carry no event.", RuntimeWarning, stacklevel=2)
    if not reportable:
        off = [k for k, v in filters.items() if not v]
        warnings.warn(
            f"agent_vs_price_lag called with {off} disabled: the result is a "
            f"diagnostic contrast, not a reportable number.",
            RuntimeWarning, stacklevel=2)

    if both.empty:
        out = dict(empty)
        out["audit"] = audit
        out["price_signals_used"] = have
        return out

    lag = (both["price"] - both["agent"]).to_numpy(dtype=float)
    seeds = np.asarray([i[1] for i in both.index])
    med, ci = cluster_bootstrap_lead(lag, seeds, n_boot=n_boot)
    return {"n_paired": int(lag.size), "median_lag": med,
            "ci_lo": ci[0], "ci_hi": ci[1],
            "frac_agent_first": float((lag > 0).mean()),
            "p_value": exact_sign_flip_p(lag),
            "price_signals_used": have,
            "filters": filters, "reportable": reportable,
            "audit": audit}


