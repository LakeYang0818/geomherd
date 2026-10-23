
"""Conditional-inference layer (WO-8 series).

Split out of a single 908-line module. Import surface is unchanged:
`from geomherd_ext.exchangeability import <n>` still resolves.

[CHANGED] The surface is now built from explicit imports instead of a chain of
star imports four modules deep.

The chain was `__init__ <- incremental <- reports <- controls <- conditional`,
and every name had to survive four hops of `from .x import *` to reach a caller.
That works until one module in the middle acquires an `__all__`, or a hop is
edited, at which point names silently stop arriving and the failure appears as
an `AttributeError` inside a long run rather than at import. It cost this
project two outages: `control_collinearity` raising `ImportError` on every call
after the split moved `from . import select` one level too deep, and
`pre_event_mask` failing to reach the package on at least one checkout.

Listing what the package exports, next to where each name comes from, makes the
surface a fact rather than an emergent property. It also documents the layout:
`conditional` holds the stratified machinery, `controls` the control fits,
`reports` the per-channel tables, `incremental` the out-of-fold layer.
"""

from .conditional import (  # stratified machinery
    CHANCE_BAND,
    DEFAULT_BINS,
    MIN_STRATUM,
    auroc_np,
    curve_verdict,
    permutation_null,
    pre_event_mask,
    refinement_curve,
    stratified_auroc,
)
from .controls import (  # control fits and null curves
    _ols,
    _pearson,
    _rank,
    collinearity_matrix,
    effective_rank,
    er_null_curve,
    fit_control_coeffs,
    kappa_excess,
    residualise,
    within_trajectory_spearman,
)
from .incremental import (  # out-of-fold layer
    _logistic_fit,
    _logistic_score,
    bootstrap_separation,
    calibrated_null_channel,
    collinear_blocks,
    expand_controls,
    hinge_basis,
    incremental_auroc,
    mask_audit,
    null_band,
    snapshot_index_control,
    time_matched_mask,
)
from .reports import (  # per-channel tables
    channel_report,
    control_collinearity,
)

__all__ = [
    "auroc_np",
    "bootstrap_separation",
    "calibrated_null_channel",
    "channel_report",
    "collinear_blocks",
    "collinearity_matrix",
    "control_collinearity",
    "curve_verdict",
    "effective_rank",
    "er_null_curve",
    "expand_controls",
    "fit_control_coeffs",
    "hinge_basis",
    "incremental_auroc",
    "kappa_excess",
    "mask_audit",
    "null_band",
    "permutation_null",
    "pre_event_mask",
    "refinement_curve",
    "residualise",
    "snapshot_index_control",
    "stratified_auroc",
    "time_matched_mask",
    "within_trajectory_spearman",
    # constants the callers read
    "CHANCE_BAND",
    "DEFAULT_BINS",
    "MIN_STRATUM",
]


