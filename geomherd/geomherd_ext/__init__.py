
"""geomherd_ext -- the evaluation and rebuild layer over the geomherd repository.

    orient    which direction is alarming (re-exports the repo table)
    adapter   frozen cache -> oriented Slate
    detect    GLR / CUSUM statistics, matched-FAR thresholds, censored delay
    frontier  the matched false-alarm frontier, paired tests, label audit
    enhance   density-controlled channels and leakage-free fusion
    audit     per-trajectory bookkeeping and the reported-n tripwire
    rebuild   plan the one expensive pass; pair old and new tranches by seed
    wo3_gate  everything the pre-WO-4 cache already supported, no rebuild
    wo4_gate  the rebuild gate: guard, bridge depth, flow, before/after
    mechanism label-free orientation from the calm-pool density relationship
    wo5_gate  cadence-invariant baseline window, mechanism audit, the frontier
    flow_audit  does the cheap flow backend order snapshots like the exact one?
    select    nested channel selection, control families, co-fire diagnostics
    wo6_gate  dominance vs FREE structure statistics; the recall ceiling
    runway    score a design's detection runway without simulating it
    wo7_gate  the runway sweep (A13), config emission, pre-registration

WO-3 was read-only with respect to `geomherd/`. WO-4 is not, and cannot be: the
missing signals are produced by the geometry pass, which lives there. Every
changed file is listed in WO4_MANIFEST.md with its behavioural delta.

Run `python -m geomherd_ext.smoke` first: it needs no cache and no config, so
the wiring is provable before any hours are spent.
"""

__version__ = "0.8.0"

from . import (  # noqa: F401
    adapter, audit, detect, enhance, frontier, mechanism, orient, rebuild,
    runway,
    select,
)

__all__ = ["orient", "adapter", "detect", "frontier", "enhance", "audit",
           "rebuild", "mechanism", "select", "runway"]


