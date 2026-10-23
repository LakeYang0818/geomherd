
"""Which direction is alarming, per signal.

[CHANGED IN WO-4] The table itself now lives in
`geomherd.evaluation.orientation` and is imported here, not restated. Two copies
that can drift apart is the same failure class as the five live values of
`baseline_w`, and this module previously *was* the second copy: the repo scored
everything "up" while this package declared six signals inverted, so the two
halves of the project disagreed about which direction meant "worse".
`geomherd/evaluation/panel.py` now reads the same table.

Why the table matters at all: `evaluate_trace` built `OneSidedCUSUM("up", ...)`
for every signal. A detector scored in the wrong direction reflects its AUROC
across chance, so 0.438 is really 0.562 and "we beat this baseline" becomes a
statement about our own sign convention. Three rows of Table 3 sit just below
0.5 and every one was scored up. Correcting it makes the head-to-head HARDER,
which is the point.

It is also why `kappa_neg_mean` could not be used as a detector at all: the
bridge channel deepens (becomes more negative) as contagion wiring forms, so an
upward CUSUM on it fires on the recovery rather than on the onset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomherd.evaluation.orientation import (
    CONTROL_SIGNALS,
    GEOMETRY_SIGNALS,
    HIGHER_IS_ALARM,
    PRICE_GRAPH_SIGNALS,
    is_declared,
    orient,
)

__all__ = ["HIGHER_IS_ALARM", "orient", "direction_for", "orientation_audit",
           "is_declared", "GEOMETRY_SIGNALS", "PRICE_GRAPH_SIGNALS",
           "CONTROL_SIGNALS"]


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


