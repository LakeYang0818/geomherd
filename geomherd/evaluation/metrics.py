"""Aggregate metrics: lead, recall, false alarms, discrimination, paired tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomherd.statistics import (
    auroc_with_bootstrap_ci,
    cluster_bootstrap_lead,
    holm_bonferroni,
    paired_bootstrap_median_diff,
    wilson_ci,
)


def lead_summary(panel: pd.DataFrame, signal: str, n_boot: int = 10000,
                 alpha: float = 0.05) -> dict:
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

    return {
        "signal": signal,
        "median_lead": med, "lead_ci_lo": ci[0], "lead_ci_hi": ci[1],
        "n_events": n_ev, "n_leading_alarms": n_hit,
        "recall": recall, "recall_ci": wilson_ci(n_hit, n_ev, alpha),
        "n_subcritical": n_sub, "n_false_alarms": n_fa,
        "far": far, "far_ci": wilson_ci(n_fa, n_sub, alpha),
        "arl0_snapshots": arl0,
        "fire_rate_all": float(d["fired"].mean()) if len(d) else float("nan"),
    }


def score_discrimination(panel: pd.DataFrame, signal: str, n_boot: int = 2000,
                         alpha: float = 0.05) -> dict:
    """C6: AUROC on the CONTINUOUS excursion score, supercritical vs subcritical."""
    d = panel[panel.signal == signal]
    res = auroc_with_bootstrap_ci(d["score"].to_numpy(dtype=float),
                                  d["supercritical"].to_numpy().astype(int),
                                  n_boot=n_boot, alpha=alpha)
    binv = auroc_with_bootstrap_ci(d["fired"].to_numpy().astype(float),
                                   d["supercritical"].to_numpy().astype(int),
                                   n_boot=n_boot, alpha=alpha)
    return {"signal": signal, "auroc_score": res["auroc"], "auroc_ci": res["ci"],
            "n": res.get("n"), "n_pos": res.get("n_pos"), "n_neg": res.get("n_neg"),
            "auroc_binarised_alarm": binv["auroc"],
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
                       price_signals, n_boot: int = 10000) -> dict:
    """C4: same-event, same-trajectory lag between the agent alarm and the
    earliest price-graph alarm.

    This is the cleanest form of the thesis -- paired within a trajectory, so it
    is immune to the sparsity that makes the binary metrics hard to read.
    """
    piv = panel.pivot_table(index=["sweep_value", "seed"], columns="signal",
                            values="alarm_t", aggfunc="first")
    have = [s for s in price_signals if s in piv.columns]
    if agent_signal not in piv.columns or not have:
        return {"n_paired": 0, "median_lag": float("nan")}
    price_first = piv[have].min(axis=1)
    both = pd.DataFrame({"agent": piv[agent_signal], "price": price_first}).dropna()
    if both.empty:
        return {"n_paired": 0, "median_lag": float("nan")}
    lag = (both["price"] - both["agent"]).to_numpy(dtype=float)
    seeds = np.asarray([i[1] for i in both.index])
    med, ci = cluster_bootstrap_lead(lag, seeds, n_boot=n_boot)
    from geomherd.statistics import exact_sign_flip_p
    return {"n_paired": int(lag.size), "median_lag": med,
            "ci_lo": ci[0], "ci_hi": ci[1],
            "frac_agent_first": float((lag > 0).mean()),
            "p_value": exact_sign_flip_p(lag),
            "price_signals_used": have}
