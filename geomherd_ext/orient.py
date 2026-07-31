"""Which direction is alarming, declared per signal.

`geomherd/evaluation/panel.py::evaluate_trace` builds `OneSidedCUSUM("up", ...)`
for **every** signal. That is correct for the curvature-cohesion channel and
wrong for at least five comparators, and it is not a reporting nicety: a
detector scored in the wrong direction reflects its AUROC across chance, so
0.438 is really 0.562 and "we beat this baseline" is a statement about our own
sign convention.

Three rows of the manuscript's Table 3 sit just below 0.5 (LSV 0.438,
AA-MI 0.434, Jiang 0.481). Under the current code every one of them was scored
"up". Whether they are weak baselines or *reversed* baselines is the difference
between a fair head-to-head and an unfair one, and it is measurable.

The same bug is why `kappa_neg_mean` cannot be used as a detector at all: the
bridge channel deepens (becomes **more negative**) as contagion wiring forms, so
an upward CUSUM on it fires on the recovery, not the onset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["HIGHER_IS_ALARM", "orient", "direction_for", "orientation_audit",
           "GEOMETRY_SIGNALS", "PRICE_GRAPH_SIGNALS", "CONTROL_SIGNALS"]

#: signal -> is a LARGER value the more alarming one?
#: Anything absent defaults to True and is reported as an *assumption*.
HIGHER_IS_ALARM: dict[str, bool] = {
    # --- agent-graph geometry (ours) -------------------------------------
    "kappa_pos_mean": True,     # herd tightening
    "kappa_pos_mass": True,
    "kappa_pos_frac": True,
    "kappa_bar": True,
    "beta_minus": True,         # bridge FRACTION rises as bridges multiply
    "kappa_neg_mean": False,    # bridge DEPTH: more negative = deeper. NOT abs()
    "afr3": True,
    "tau_sing": False,          # fewer flow steps to neckpinch = closer to collapse
    "dyad_edge_share": True,
    # --- controls ---------------------------------------------------------
    "density": True,
    "veff": False,              # effective vocabulary CONTRACTS under herding
    # --- comparators ------------------------------------------------------
    "csad_cck": False,          # herding shows as REDUCED return dispersion
    "lap_csad": False,
    "jiang": False,             # contagion = more negative point-process curvature
    "lsv": True,
    "sandhu": True,
    "srinivasan": True,
    "aa_mi": True,
    "scheffer": True,
}

GEOMETRY_SIGNALS = ("kappa_pos_mean", "kappa_pos_mass", "kappa_pos_frac",
                    "kappa_bar", "beta_minus", "kappa_neg_mean", "afr3", "tau_sing")
PRICE_GRAPH_SIGNALS = ("srinivasan", "sandhu", "lap_csad", "jiang")
CONTROL_SIGNALS = ("density", "aa_mi", "veff")


def direction_for(signal: str) -> str:
    """'up' or 'down', for constructing a repo `OneSidedCUSUM`."""
    return "up" if HIGHER_IS_ALARM.get(signal, True) else "down"


def orient(x, signal: str):
    """Return the series rewritten so that LARGER always means MORE ALARMING.

    Every statistic downstream of this can then assume a single direction,
    which is what makes a nine-detector frontier comparable at all.
    """
    v = np.asarray(x, dtype=float)
    return v if HIGHER_IS_ALARM.get(signal, True) else -v


def orientation_audit(scores: dict, label: np.ndarray, score_fn) -> pd.DataFrame:
    """Score every signal as declared AND flipped, and flag the disagreements.

    ``score_fn(series_2d) -> per-trajectory scalar`` is injected so this works
    for any summarising statistic (peak CUSUM excursion, peak GLR, level at
    tau*, ...) without this module needing to know which one is in play.
    """
    from geomherd.statistics import auroc

    y = np.asarray(label).astype(int)
    rows = []
    for name in sorted(scores):
        X = np.asarray(scores[name], dtype=float)
        a_up = auroc(score_fn(X), y)
        a_dn = auroc(score_fn(-X), y)
        declared = HIGHER_IS_ALARM.get(name, True)
        a_cfg, a_flip = (a_up, a_dn) if declared else (a_dn, a_up)
        known = name in HIGHER_IS_ALARM
        rows.append({
            "signal": name,
            "declared_higher_is_alarm": declared,
            "orientation_known": known,
            "auroc_as_declared": a_cfg,
            "auroc_flipped": a_flip,
            "delta": (a_flip - a_cfg)
            if (np.isfinite(a_flip) and np.isfinite(a_cfg)) else np.nan,
            # The old code scored EVERYTHING up; this column is the size of the
            # bug for this signal.
            "auroc_under_legacy_all_up": a_up,
            "legacy_penalty": (a_cfg - a_up)
            if (np.isfinite(a_cfg) and np.isfinite(a_up)) else np.nan,
            "REVIEW": bool(np.isfinite(a_flip) and np.isfinite(a_cfg)
                           and (a_flip - a_cfg) > 0.05),
        })
    return pd.DataFrame(rows)
