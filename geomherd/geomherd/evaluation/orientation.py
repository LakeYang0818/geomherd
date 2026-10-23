
"""Which direction is alarming, declared once for the whole project.

`evaluate_trace` built `OneSidedCUSUM("up", ...)` for every signal. That is
right for the cohesion channel and wrong for the comparators that fall when
herding rises: a detector scored in the wrong direction reflects its AUROC
across chance, so 0.438 is really 0.562, and three rows of Table 3 sit just
below 0.5. Whether those are weak baselines or *reversed* baselines decides
whether "we beat this baseline" is a fact or a statement about our own sign
convention. Correcting it makes the head-to-head harder, which is the point.

**This file is the only copy of the table.** It previously existed twice --
once implicitly in the repo (everything "up") and once explicitly in
`geomherd_ext` -- and two tables that can drift apart is the same failure class
as the five live values of `baseline_w`. `geomherd_ext.orient` re-exports this
one rather than keeping its own.

Anything absent defaults to True and is reported as an *assumption*, never
silently adopted.

[CHANGED] Three channels are now declared in the direction the mechanism fit
measured rather than the direction the contagion intuition assumed. The fit is
run on pre-baseline snapshots only, against density, with no label in scope, so
it is a causal statement about the substrate and not a tuning step; the
supporting coefficients are recorded in `MECHANISM_EVIDENCE` so the change is
auditable from this file alone. The finding is that on this substrate
coordination *dissolves* bridge structure: the bridge fraction is a sparsity
statistic, falling as the graph densifies. Every re-declared entry carries
within-trajectory sign consistency above 0.93.

The evidence block exists so that nobody re-flips these by discrimination. A
channel is re-declared when the calm-pool slope and the sign consistency say
so, never when the AUROC would look better afterwards.
"""

from __future__ import annotations

import numpy as np

__all__ = ["HIGHER_IS_ALARM", "MECHANISM_EVIDENCE", "direction_for", "orient",
           "is_declared", "mechanism_audit", "GEOMETRY_SIGNALS",
           "PRICE_GRAPH_SIGNALS", "CONTROL_SIGNALS", "STRUCTURAL_SIGNALS"]

#: signal -> is a LARGER value the more alarming one?
HIGHER_IS_ALARM: dict[str, bool] = {
    # --- agent-graph geometry (ours) -------------------------------------
    "kappa_pos_mean": True,      # the herd tightens
    "kappa_pos_mass": True,
    "kappa_pos_frac": True,
    "kappa_bar": True,
    "beta_minus": False,         # RE-DECLARED: bridges DISSOLVE as the graph densifies
    "kappa_neg_mean": True,      # RE-DECLARED: see MECHANISM_EVIDENCE
    "kappa_neg_mass": True,      # RE-DECLARED: see MECHANISM_EVIDENCE
    "afr3": True,
    # --- discrete Ricci flow ---------------------------------------------
    "tau_sing": False,           # fewer steps to a neckpinch = closer to collapse
    "tau_sing_censored": False,  # 1.0 means "no pinch within max_iter"
    "neck_margin": False,        # smaller |kappa| on a heavy edge = nearer a neck
    # --- graph structure --------------------------------------------------
    "density": True,
    "dyad_edge_share": False,    # fragmentation, not coordination
    "dyad_node_share": False,
    "n_components": False,       # a herd is ONE component
    "largest_component_frac": True,
    "frac_direct_is_shortest": True,   # a diagnostic, not a detector
    # --- controls ---------------------------------------------------------
    "veff": False,               # effective vocabulary CONTRACTS under herding
    # --- comparators ------------------------------------------------------
    "csad_cck": False,           # herding shows as REDUCED return dispersion
    "lap_csad": True,            # LEL rises as the correlation graph densifies (assumed)
    "alg_connectivity": False,   # legacy submitted "lap_csad"; direction kept as submitted
    "jiang": False,              # contagion = more negative point-process curvature
    "lsv": True,
    "sandhu": True,
    "srinivasan": True,          # largest-block share after surgery rises as assets co-move
    "orc_corr_mean": True,       # legacy submitted "srinivasan"
    "samal_forman": True,        # legacy submitted "sandhu"
    # --- action-marginal controls (graph-free) ----------------------------
    "act_collision": True,       # agents agree more often
    "act_entropy": False,        # the pooled action histogram narrows
    "act_top_share": True,
    "act_switch_rate": False,    # aligned agents switch less (assumed)
    "veff_actions": False,       # effective action vocabulary contracts
    "veff_returns_causal": False,
    # --- oracle: the event variable itself ---------------------------------
    "order_param": True,
    "order_param_win": True,
    "block_order_max": True,     # privileged community oracle (rb2)
    "block_order_second": True,
    "aa_mi": True,
    "scheffer": True,
}

#: Channels whose declared direction was set by the label-free mechanism fit
#: rather than by prior intuition. Slope and R^2 are against density on
#: pre-baseline snapshots; consistency is the within-trajectory sign agreement.
#: Source: results/wo6/mechanism_orientation.csv, 18-snapshot baseline window.
MECHANISM_EVIDENCE: dict[str, dict] = {
    "beta_minus": {
        "calm_slope_vs_density": -0.782, "calm_r2": 0.662,
        "sign_consistency": 0.978, "was_declared_higher_is_alarm": True,
        "reading": "bridge fraction is a sparsity statistic: densifying the "
                   "graph lowers the share of edges that are bridges",
    },
    "kappa_neg_mass": {
        "calm_slope_vs_density": 0.306, "calm_r2": 0.636,
        "sign_consistency": 1.000, "was_declared_higher_is_alarm": False,
        "reading": "negative-curvature mass rises with density, so the "
                   "alarming direction is up, not down",
    },
    "kappa_neg_mean": {
        "calm_slope_vs_density": 0.469, "calm_r2": 0.165,
        "sign_consistency": 0.932, "was_declared_higher_is_alarm": False,
        "reading": "same direction as the mass channel at a weaker fit; "
                   "re-declared on sign consistency, reported with its R^2",
    },
}

# The guarded twins inherit their orientation from the unguarded name: masking
# edges changes the value, never the direction that means "worse".
for _s in [k for k in list(HIGHER_IS_ALARM)]:
    HIGHER_IS_ALARM.setdefault(f"{_s}_guarded", HIGHER_IS_ALARM[_s])
del _s

for _s in [k for k in list(MECHANISM_EVIDENCE)]:
    MECHANISM_EVIDENCE.setdefault(f"{_s}_guarded", MECHANISM_EVIDENCE[_s])
del _s

GEOMETRY_SIGNALS = ("kappa_pos_mean", "kappa_pos_mass", "kappa_pos_frac",
                    "kappa_bar", "beta_minus", "kappa_neg_mean", "kappa_neg_mass",
                    "afr3", "tau_sing", "neck_margin")
PRICE_GRAPH_SIGNALS = ("srinivasan", "sandhu", "lap_csad", "jiang",
                       "orc_corr_mean", "samal_forman", "alg_connectivity")
CONTROL_SIGNALS = ("density", "aa_mi", "veff", "veff_actions", "veff_returns_causal",
                   "order_param", "order_param_win")
#: Graph-free statistics of the action marginal: the sharper sufficiency control.
ACTION_MARGINAL_SIGNALS = ("act_collision", "act_entropy", "act_top_share",
                           "act_switch_rate")
#: The free structural family: computable from the same graph with no transport.
#: These are the null hypothesis for every geometry claim, not a courtesy
#: baseline, so they are named here rather than assembled per experiment.
STRUCTURAL_SIGNALS = ("density", "n_components", "largest_component_frac",
                      "dyad_node_share", "dyad_edge_share")


def is_declared(signal: str) -> bool:
    """False means the orientation is an assumption and must be reported as one."""
    return signal in HIGHER_IS_ALARM


def is_mechanism_declared(signal: str) -> bool:
    """True when this channel's direction came from the calm-pool fit."""
    return signal in MECHANISM_EVIDENCE


def direction_for(signal: str) -> str:
    """'up' or 'down', for constructing a `OneSidedCUSUM`."""
    return "up" if HIGHER_IS_ALARM.get(signal, True) else "down"


def orient(x, signal: str):
    """The series rewritten so LARGER always means MORE ALARMING.

    Applying this once, at the boundary, is what lets every statistic
    downstream assume a single direction, which is the only way a
    nine-detector frontier is comparable at all.
    """
    v = np.asarray(x, dtype=float)
    return v if HIGHER_IS_ALARM.get(signal, True) else -v


def mechanism_audit() -> list[dict]:
    """One row per re-declared channel, for the table that discloses the change.

    A paper that flips a sign owes the reader the coefficient that justified it
    and the direction it used to hold. Emitting that from the same dictionary
    the detector reads makes the two impossible to disagree.
    """
    rows = []
    for sig, ev in MECHANISM_EVIDENCE.items():
        if sig.endswith("_guarded"):
            continue
        rows.append({
            "signal": sig,
            "declared_higher_is_alarm": HIGHER_IS_ALARM[sig],
            "previously_declared": ev["was_declared_higher_is_alarm"],
            "changed": HIGHER_IS_ALARM[sig] != ev["was_declared_higher_is_alarm"],
            "calm_slope_vs_density": ev["calm_slope_vs_density"],
            "calm_r2": ev["calm_r2"],
            "within_trajectory_sign_consistency": ev["sign_consistency"],
            "reading": ev["reading"],
        })
    return rows


