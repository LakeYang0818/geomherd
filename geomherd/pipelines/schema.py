"""The signal schema, and the reason it exists.

[INVARIANT] Adding a signal MUST change the cache key.

Before WO-4 it did not. `ExperimentConfig.geometry_payload()` hashed the
substrate, the graph kernel and the curvature settings -- everything that
describes *how* geometry is computed -- but nothing that describes *what is
written out*. Adding `kappa_neg_mean` to `run_trajectory` therefore left the
content hash untouched, so every existing trace remained a cache hit and the new
signal silently never appeared. The failure mode is the bad one: no error, no
warning, and a table built from traces that predate the signal it claims to
report.

This module is a leaf -- it imports nothing from the rest of the package -- so
both `config.py` and `trajectory.py` can depend on it without a cycle. The
names below are the contract between them: `run_trajectory` must emit exactly
this set, and `geometry_payload` hashes it.

Bump `SIGNAL_SCHEMA_VERSION` whenever the *meaning* of an existing name changes
even though the name set does not. Changing a name set is caught automatically;
changing a definition is not.
"""

from __future__ import annotations

#: Bumped when a signal's DEFINITION changes under an unchanged name.
SIGNAL_SCHEMA_VERSION = "wo4.1"

#: Curvature spectrum scalars over the full (unguarded) edge set.
#: These keep their pre-WO-4 names and definitions on purpose: the whole point
#: of the rebuild is a before/after on identical trajectories, and that is only
#: possible if the old names still mean what they meant.
CURVATURE_SIGNALS = (
    "kappa_pos_mean",     # mean curvature over edges above kappa_plus
    "kappa_pos_mass",     # their summed curvature per edge -- sees a clique GROW
    "kappa_pos_frac",     # fraction of edges above kappa_plus
    "kappa_neg_mean",     # bridge DEPTH. Negative. Never an absolute value.
    "kappa_neg_mass",     # summed negative curvature per edge
    "beta_minus",         # fraction of edges below kappa_minus
    "kappa_bar",          # global mean -- the two signs partially cancel here
)

#: The same scalars recomputed with isolated dyads removed (M-7).
#: Both are persisted from the SAME curvature matrix, so the guard costs
#: nothing and its effect is measurable without a second rebuild.
GUARDED_SIGNALS = tuple(f"{s}_guarded" for s in CURVATURE_SIGNALS)

#: Graph structure. `dyad_edge_share` is the guard's own diagnostic: if the
#: separation was a fragmentation artifact, this is the variable carrying it.
STRUCTURE_SIGNALS = (
    "density",                  # deliberately UNGUARDED -- it is the co-activity
                                # control and must measure what it measured before
    "dyad_edge_share",
    "dyad_node_share",
    "n_components",
    "largest_component_frac",
)

#: Discrete Ricci flow (contribution 3). Implemented since v1 and called by
#: nothing until now, so the contribution had no data at all behind it.
FLOW_SIGNALS = (
    "tau_sing",            # iterations to the first neckpinch; censored at max_iter
    "tau_sing_censored",   # 1.0 when no pinch formed -- tau_sing is a bound, not a time
    "neck_margin",         # min |kappa| over heavy edges NOW: continuous, uncensored
)

#: Free diagnostics off the shortest-path matrix the curvature pass already builds.
DIAGNOSTIC_SIGNALS = (
    "frac_direct_is_shortest",  # metric consistency (M-6), per snapshot
    "afr3",                     # Forman comparator
)

#: Everything `run_trajectory` emits from the geometry pass. Baselines and
#: V_eff are added on top of this and are keyed separately by `baselines`.
GEOMETRY_SIGNAL_NAMES = tuple(sorted(
    CURVATURE_SIGNALS + GUARDED_SIGNALS + STRUCTURE_SIGNALS
    + FLOW_SIGNALS + DIAGNOSTIC_SIGNALS
))

#: name -> the unguarded name it is the guarded twin of.
GUARDED_OF = {f"{s}_guarded": s for s in CURVATURE_SIGNALS}

#: Signals the manuscript reports a number for. Absence from a cache is a
#: paper-blocking gap, not a tidiness item.
REPORTED_SIGNALS = ("kappa_pos_mean", "beta_minus", "kappa_bar", "density",
                    "kappa_neg_mean", "tau_sing")


def schema_fingerprint() -> dict:
    """The part of the cache key that covers WHAT is written, not HOW."""
    return {"schema_version": SIGNAL_SCHEMA_VERSION,
            "signals": list(GEOMETRY_SIGNAL_NAMES)}
