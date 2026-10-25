
"""Component structure of a snapshot graph, and the dyad guard.

**The defect this closes (M-7).** For an isolated 2-node component {x, y} the
two lazy random-walk measures are mu_x = (alpha at x, 1-alpha at y) and
mu_y = (1-alpha at x, alpha at y). At the repository's alpha = 0.5 they are
*identical*, so W1 = 0 and

    kappa(x, y) = 1 - 0 / d(x, y) = +1   exactly.

That is above any real clique -- K4 gives +0.667, K5 gives +0.625 -- so a
fragmented, **non-coordinating** graph reads as maximal positive curvature. A
subcritical trajectory that simply falls apart into pairs can therefore score
*higher* on the cohesion channel than a supercritical one that forms a herd.
Whether the reported separation is partly this artifact is an empirical
question, and `dyad_edge_share` is the variable that answers it.

The guard is a mask, not a different curvature: the same curvature matrix is
aggregated twice, once over all edges and once over edges in components of at
least `min_component` nodes. Both are persisted, so the effect is measured
rather than assumed, and no second geometry pass is needed to see it.

**Why by component and not by degree.** A degree-1 test also removes the
pendant edges of a real herd, which are informative. Membership of a size-2
component is the exact condition under which the transport problem degenerates,
so it is the condition the mask uses.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

__all__ = ["component_labels", "component_sizes", "small_component_edge_mask",
           "structure_scalars", "DYAD_MIN_COMPONENT"]

#: Components strictly smaller than this are masked. 3 removes isolated dyads
#: and nothing else, because a 1-node component carries no edges.
DYAD_MIN_COMPONENT = 3


def component_labels(W: np.ndarray) -> np.ndarray:
    """Connected-component label per node, on the unweighted support of W."""
    A = np.asarray(W, dtype=float) > 0
    if A.shape[0] == 0:
        return np.zeros(0, dtype=int)
    _, lab = connected_components(csr_matrix(A), directed=False)
    return np.asarray(lab, dtype=int)


def component_sizes(W: np.ndarray) -> np.ndarray:
    """Size of the component each node belongs to; shape (n,)."""
    lab = component_labels(W)
    if lab.size == 0:
        return np.zeros(0, dtype=int)
    counts = np.bincount(lab)
    return counts[lab].astype(int)


def small_component_edge_mask(W: np.ndarray,
                              min_component: int = DYAD_MIN_COMPONENT) -> np.ndarray:
    """(n, n) boolean: True on edges inside a component of fewer than `min_component` nodes.

    True means *masked*. Non-edges are False, so the mask can be combined with
    an edge-existence test by a plain AND without a second guard.
    """
    A = np.asarray(W, dtype=float) > 0
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=bool)
    sizes = component_sizes(W)
    small = sizes < int(min_component)
    return A & small[:, None] & small[None, :]


def structure_scalars(W: np.ndarray,
                      min_component: int = DYAD_MIN_COMPONENT) -> dict:
    """Component structure of one snapshot, on the upper triangle.

    `dyad_edge_share` is a *share of edges*, not of node pairs: the denominator
    is the number of surviving edges, so it is comparable across snapshots whose
    density differs, which is exactly the comparison the guard has to survive.
    """
    A = np.asarray(W, dtype=float) > 0
    n = A.shape[0]
    if n < 2:
        return {"density": 0.0, "dyad_edge_share": 0.0, "dyad_node_share": 0.0,
                "n_components": float(n), "largest_component_frac": 1.0 if n else 0.0}
    iu = np.triu_indices(n, 1)
    edge = A[iu]
    n_edges = int(edge.sum())
    masked = small_component_edge_mask(W, min_component)[iu]
    sizes = component_sizes(W)
    lab = component_labels(W)
    n_comp = int(np.unique(lab).size)
    largest = int(np.bincount(lab).max()) if lab.size else 0
    return {
        "density": float(edge.mean()),
        "dyad_edge_share": float(masked.sum() / n_edges) if n_edges else 0.0,
        "dyad_node_share": float((sizes < int(min_component)).mean()),
        "n_components": float(n_comp),
        "largest_component_frac": float(largest / n),
    }


