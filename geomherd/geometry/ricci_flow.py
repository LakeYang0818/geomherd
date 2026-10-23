
"""Discrete Ricci flow used as a forecast operator.

w <- w (1 - eps * kappa): positively curved (intra-clique) edges contract,
negatively curved (bridge) edges stretch. `tau_sing` is the first iteration at
which a neckpinch appears when the flow is run forward from the *current*
graph -- a time-to-collapse estimate, not a segmentation of history.

**Why this was never in the cache.** The flow needs a curvature evaluation at
every iteration, so running it with Ollivier curvature costs `max_iter` times
the single most expensive operation in the project: a thirty-fold blow-up of
the one step that already dominates the wall clock. Contribution 3 was
implemented and called by nothing, and that is the arithmetic reason why.

The flow operator only needs *a* curvature to decide which edges contract and
which stretch. Augmented Forman-Ricci is a closed form -- no transport problem
at all -- and, vectorised, evaluates about 160x faster than the loop version it
replaces, which makes the whole flow cheaper than a single Ollivier pass. The
default inner curvature for trajectory work is therefore `afr3`; `orc` remains
available and the two are compared on a subsample by the WO-4 gate, so the
substitution is measured rather than asserted.

`tau_sing` is discrete and censored at `max_iter`, and a censored statistic
cannot rank the trajectories that never pinch. `neck_margin` is the
uncensored companion: the smallest |kappa| over the heavy edges of the graph as
it stands, which falls continuously as a neck forms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geomherd.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    augmented_forman_ricci,
)


@dataclass
class RicciFlowConfig:
    eps: float = 0.1
    max_iter: int = 30
    neck_kappa: float = 0.05
    weight_sigma: float = 2.0
    #: "orc" (exact, expensive) or "afr3" (closed form, ~160x cheaper).
    curvature: str = "orc"
    #: Heaviness rule for `neck_margin` ONLY. tau_sing keeps its published
    #: mean + weight_sigma * sd rule so the statistic does not change meaning;
    #: that rule selects nothing at all on a uniform-weight graph, which would
    #: make the companion NaN exactly where it is most wanted. A quantile is
    #: non-empty whenever an edge exists.
    heavy_quantile: float = 0.90
    #: Rescale each step to preserve the mean edge weight. Without it a bridge
    #: edge compounds to inf within ~30 iterations and tau_sing becomes an
    #: artifact of overflow rather than of geometry.
    normalise: bool = True


def _curvature(W: np.ndarray, cfg: RicciFlowConfig,
               orc: OllivierRicciCurvature | None) -> np.ndarray:
    if cfg.curvature == "afr3":
        return augmented_forman_ricci(W)
    if cfg.curvature != "orc":
        raise ValueError(f"unknown flow curvature {cfg.curvature!r}; use 'orc' or 'afr3'")
    return (orc or OllivierRicciCurvature()).compute(W)


def ricci_flow_step(W: np.ndarray, K: np.ndarray, eps: float,
                    normalise: bool = True) -> np.ndarray:
    """One flow step, rescaled to preserve the mean edge weight.

    Unnormalised, `w <- w(1 - eps*kappa)` grows every bridge edge without bound:
    kappa is strongly negative on a bridge, so the factor exceeds 1 and
    compounds. Over thirty iterations that overflows to inf, the next curvature
    evaluation returns NaN, and `tau_sing` becomes a number produced by a
    floating-point failure rather than by geometry -- silently, since NaN
    curvature simply never satisfies the pinch condition.

    Preserving the mean weight makes the flow scale-free, which is what the
    neckpinch criterion assumes anyway: it compares each edge against the
    weight distribution of the graph it sits in, not against an absolute scale.
    """
    Wn = W * (1.0 - eps * np.nan_to_num(K, nan=0.0))
    Wn = np.clip(Wn, 0.0, None)
    np.fill_diagonal(Wn, 0.0)
    if normalise:
        pos_old, pos_new = W[W > 0], Wn[Wn > 0]
        if pos_old.size and pos_new.size:
            scale = float(pos_old.mean()) / float(pos_new.mean())
            if np.isfinite(scale) and scale > 0:
                Wn = Wn * scale
    return Wn


def flow_diagnostics(W: np.ndarray, cfg: RicciFlowConfig | None = None,
                     orc: OllivierRicciCurvature | None = None) -> dict:
    """Run the flow once and return every scalar it can support.

    * `tau_sing`   -- first pinch iteration; `max_iter` when none forms.
    * `censored`   -- 1.0 when no pinch formed, so `tau_sing` is a lower bound
                      on the true time rather than the time. A detector fed a
                      censored value without this flag cannot tell a graph that
                      pinched at 30 from one that never pinched at all.
    * `neck_margin`-- min |kappa| over the heavy edges of the CURRENT graph
                      (iteration 1, before any flow). Continuous and uncensored.
    """
    cfg = cfg or RicciFlowConfig()
    Wc = np.asarray(W, dtype=float).copy()
    n = Wc.shape[0]
    iu = np.triu_indices(n, 1) if n >= 2 else (np.array([], int), np.array([], int))
    margin = float("nan")
    for s in range(1, cfg.max_iter + 1):
        if not np.any(Wc > 0):
            return {"tau_sing": float(s), "censored": 0.0, "neck_margin": margin}
        K = _curvature(Wc, cfg, orc)
        w = Wc[iu]
        k = K[iu]
        m = np.isfinite(k) & (w > 0)
        if not np.any(m):
            return {"tau_sing": float(s), "censored": 0.0, "neck_margin": margin}
        heavy = w[m] > (w[m].mean() + cfg.weight_sigma * w[m].std())
        if s == 1:
            # Reported on the graph as observed, not on a flowed one, so it is a
            # property of the snapshot rather than of the integration.
            cut = float(np.quantile(w[m], cfg.heavy_quantile))
            top = w[m] >= cut
            margin = float(np.abs(k[m][top]).min()) if np.any(top) else float("nan")
        pinch = (np.abs(k[m]) < cfg.neck_kappa) & heavy
        if np.any(pinch):
            return {"tau_sing": float(s), "censored": 0.0, "neck_margin": margin}
        Wc = ricci_flow_step(Wc, K, cfg.eps, cfg.normalise)
    return {"tau_sing": float(cfg.max_iter), "censored": 1.0, "neck_margin": margin}


def tau_sing(W: np.ndarray, cfg: RicciFlowConfig | None = None,
             orc: OllivierRicciCurvature | None = None) -> float:
    """Iterations until the first neckpinch; max_iter when none forms."""
    return float(flow_diagnostics(W, cfg, orc)["tau_sing"])


def tau_sing_trace(graphs, cfg=None, orc=None) -> np.ndarray:
    return np.asarray([tau_sing(W, cfg, orc) for W in graphs], dtype=float)


def flow_diagnostics_trace(graphs, cfg=None, orc=None) -> dict:
    """Column-wise diagnostics over a list of snapshot graphs."""
    rows = [flow_diagnostics(W, cfg, orc) for W in graphs]
    if not rows:
        return {k: np.zeros(0) for k in ("tau_sing", "censored", "neck_margin")}
    return {k: np.asarray([r[k] for r in rows], dtype=float) for k in rows[0]}


