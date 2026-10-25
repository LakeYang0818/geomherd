
"""Actions -> curvature series, in one call.

This is the entry point `tests/test_sign_lock.py` was written against and could
never import: the module was marked `>>> INTEGRATE: point this at the actual
entry point` and nothing ever did, so the guard the Golden Resource calls "the
single most important guard before touching real data" has never executed.

It guards the one failure that is invisible: if the similarity/distance
convention is inverted anywhere in the chain, every real result comes out
backwards and still looks entirely plausible in a table. A herding stream must
produce a RISING cohesion channel; a dispersing stream must not.

Nothing here is new computation -- it is `build_agent_graph` plus the curvature
pass with a signature the test can call.
"""

from __future__ import annotations

import numpy as np

from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph
from geomherd.geometry.components import small_component_edge_mask
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
from geomherd.geometry.sign_decomposition import SignDecompositionConfig, kappa_pos_mean


def curvature_from_actions(actions: np.ndarray, edge_semantic: str = "action_corr",
                           window: int = 100, snap_every: int = 20,
                           threshold: float = 0.25, alpha: float = 0.5,
                           method: str = "lp", guard_dyads: bool = True,
                           kappa_plus: float = 0.1) -> np.ndarray:
    """Cohesion channel (kappa_pos_mean) per snapshot for an (T, N) action matrix.

    `guard_dyads` masks isolated 2-node components, whose curvature is +1 exactly
    and would otherwise let a *fragmenting* stream read as a tightening one --
    which is the precise failure this guard exists to catch.
    """
    A = np.asarray(actions)
    cfg = AgentGraphConfig(edge_semantic=edge_semantic, window=window,
                           threshold=threshold)
    orc = OllivierRicciCurvature(method=method, alpha=alpha)
    scfg = SignDecompositionConfig(kappa_plus=kappa_plus)
    out = []
    t = window
    while t <= A.shape[0]:
        W = build_agent_graph(A[t - window:t], cfg)
        K = orc.compute(W)
        iu = np.triu_indices(W.shape[0], 1)
        v = K[iu]
        keep = np.isfinite(v)
        if guard_dyads:
            keep &= ~small_component_edge_mask(W, cfg.min_component)[iu]
        out.append(kappa_pos_mean(v[keep], scfg))
        t += snap_every
    return np.asarray(out, dtype=float)


