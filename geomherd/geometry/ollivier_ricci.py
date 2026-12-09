
"""Ollivier-Ricci curvature on weighted graphs.

kappa(x,y) = 1 - W1(mu_x, mu_y) / d(x,y)

[INVARIANT] Edge length is the similarity itself, d(i,j) = w(i,j) -- deliberately
not 1-w and not -log w. Reversing this convention inverts the sign of the herding
signal, because a denser agreement clique would then read as *longer* edges. The
only 1-w anywhere in the pipeline is the curvature formula above.

[REBUTTAL FIX D1] ``metric`` selects the ground metric. ``"similarity"`` is the
legacy convention above and stays the default so every cached number keeps its
meaning. It is not a metric: a strong edge is a long edge, and the direct edge is
the shortest path on only about three quarters of edges, so its magnitudes are
upper bounds. The metric-consistent alternatives use the graph geodesic as the
denominator, which makes ``frac_direct_is_shortest`` equal 1 by construction:

    "hop"       unit edge lengths; the lazy walk is still weighted by w
    "inverse"   length 1/w, so strong agreement is a SHORT edge
<<<<<<< HEAD
    "one_minus_w"  length 1 - w (camera-ready metric comparison)
    "neg_log_w"    length -log w (camera-ready metric comparison)
=======
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
    "custom"    lengths passed to ``compute(W, L=...)`` (used by the
                correlation-distance baseline of Sandhu et al.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import shortest_path

from geomherd.geometry.transport import (
    ExactTransportBackend,
    SinkhornTransportBackend,
    TransportBackend,
    has_pot,
    make_backend,
)

__all__ = [
    "OllivierRicciCurvature",
    "curvature_matrix",
    "augmented_forman_ricci",
    "augmented_forman_ricci_reference",
    "ExactTransportBackend",
    "SinkhornTransportBackend",
    "TransportBackend",
    "has_pot",
    "make_backend",
]


<<<<<<< HEAD
#: Ground metrics accepted by OllivierRicciCurvature.
METRICS = ("similarity", "hop", "inverse", "one_minus_w", "neg_log_w", "custom")
#: Floor for metric edge lengths: 1 - w and -log w vanish on a perfect-agreement
#: edge, and a zero length would merge its endpoints in the geodesic.
_MIN_LENGTH = 1e-6


=======
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
@dataclass
class OllivierRicciCurvature:
    """Edge curvature of a weighted adjacency matrix.

    alpha is the laziness of the random walk (0.5 matches Sandhu 2016 so the
    price-graph baselines and the agent graph are read with the same kernel).
    """

    method: str = "lp"
    alpha: float = 0.5
    sinkhorn_reg: float = 0.1
    sinkhorn_max_iter: int = 200
    backend: TransportBackend | None = None
<<<<<<< HEAD
    #: "similarity" (legacy, d = w) | "hop" | "inverse" | "one_minus_w" |
    #: "neg_log_w" | "custom"
=======
    #: "similarity" (legacy, d = w) | "hop" | "inverse" | "custom"
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
    metric: str = "similarity"

    def __post_init__(self) -> None:
        if self.backend is None:
            self.backend = make_backend(self.method, self.sinkhorn_reg, self.sinkhorn_max_iter)
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
<<<<<<< HEAD
        if self.metric not in METRICS:
=======
        if self.metric not in ("similarity", "hop", "inverse", "custom"):
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
            raise ValueError(f"unknown metric {self.metric!r}")

    def lengths(self, W: np.ndarray, L: np.ndarray | None = None) -> np.ndarray:
        """Edge lengths for the ground metric, zero off the support of W."""
        W = np.asarray(W, dtype=np.float64)
        sup = W > 0
        if self.metric == "custom":
            if L is None:
                raise ValueError("metric='custom' needs a length matrix L")
            L = np.asarray(L, dtype=np.float64)
            return np.where(sup, np.maximum(L, 1e-12), 0.0)
        if self.metric == "hop":
            return sup.astype(np.float64)
        if self.metric == "inverse":
            with np.errstate(divide="ignore"):
                return np.where(sup, 1.0 / np.where(sup, W, 1.0), 0.0)
<<<<<<< HEAD
        if self.metric == "one_minus_w":
            return np.where(sup, np.maximum(1.0 - W, _MIN_LENGTH), 0.0)
        if self.metric == "neg_log_w":
            with np.errstate(divide="ignore"):
                return np.where(sup, np.maximum(-np.log(np.where(sup, W, 1.0)), _MIN_LENGTH), 0.0)
=======
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
        return W  # legacy: similarity is the length

    def _denominators(self, W: np.ndarray, D: np.ndarray) -> np.ndarray:
        """d(x, y) in the curvature formula.

        Legacy keeps d = w. Every other metric uses the geodesic, so the
        numerator and the denominator live in the same metric space.
        """
        return W if self.metric == "similarity" else D

    def _measure(self, W: np.ndarray, x: int) -> tuple[np.ndarray, np.ndarray]:
        nbr = np.flatnonzero(W[x] > 0)
        if nbr.size == 0:
            return np.array([x]), np.array([1.0])
        w = W[x, nbr]
        idx = np.concatenate([[x], nbr])
        mass = np.concatenate([[self.alpha], (1.0 - self.alpha) * w / w.sum()])
        return idx, mass

    @staticmethod
    def _cancel_common_mass(ix, mx, iy, my):
        """Remove mass sitting on the same node in both measures.

        With a metric cost an optimal plan can always leave min(mu_x(v), mu_y(v))
        in place at v, since d(v,v)=0. Cancelling it first is therefore *exact*
        and shrinks the transport problem enormously on dense graphs, where the
        two neighbourhoods overlap almost completely.
        """
        common = np.intersect1d(ix, iy, assume_unique=False)
        if common.size:
            px = {int(v): k for k, v in enumerate(ix)}
            py = {int(v): k for k, v in enumerate(iy)}
            for v in common:
                v = int(v)
                m = min(mx[px[v]], my[py[v]])
                mx[px[v]] -= m
                my[py[v]] -= m
        kx = mx > 1e-15
        ky = my > 1e-15
        return ix[kx], mx[kx], iy[ky], my[ky]

    def edge_curvature(self, W: np.ndarray, D: np.ndarray, x: int, y: int,
                       denom: np.ndarray | None = None) -> float:
        if W[x, y] <= 0:
            return float("nan")
        d_xy = float((W if denom is None else denom)[x, y])
        if not np.isfinite(d_xy) or d_xy <= 0:
            return float("nan")
        ix, mx = self._measure(W, x)
        iy, my = self._measure(W, y)
        ix, mx, iy, my = self._cancel_common_mass(ix, mx.copy(), iy, my.copy())
        if mx.size == 0 or my.size == 0:
            return 1.0
        sub = D[np.ix_(ix, iy)]
        if not np.all(np.isfinite(sub)):
            finite = sub[np.isfinite(sub)]
            sub = np.where(np.isfinite(sub), sub, (finite.max() if finite.size else 1.0) * 10.0)
        # Structurally identical reduced problems recur constantly on dense
        # agreement graphs, where many agents share a neighbourhood.
        memo = getattr(self, "_memo", None)
        key = None
        if memo is not None and mx.size * my.size <= 4096:
            key = (np.round(mx, 9).tobytes(), np.round(my, 9).tobytes(),
                   np.round(sub, 9).tobytes())
            hit = memo.get(key)
            if hit is not None:
                return float(1.0 - hit / d_xy)
        # Masses are equal by construction (both started at 1); emd2 renormalises.
        w1 = self.backend.emd2(mx, my, sub) * float(mx.sum())
        if key is not None:
            if len(memo) > 20000:
                memo.clear()
            memo[key] = w1
        return float(1.0 - w1 / d_xy)

    def compute(self, W: np.ndarray, L: np.ndarray | None = None) -> np.ndarray:
        """Return a dense symmetric curvature matrix; NaN off the edge set.

        ``W`` sets the lazy-walk measures; ``L`` (metric='custom' only) sets
        the edge lengths of the ground metric.
        """
        self._memo = {}
        W = np.asarray(W, dtype=np.float64)
        n = W.shape[0]
        K = np.full((n, n), np.nan)
        if n < 2 or not np.any(W > 0):
            return K
        Lw = self.lengths(W, L)
        D = shortest_path(Lw, method="D", directed=False, unweighted=False)
        den = self._denominators(W, D)
        xs, ys = np.triu_indices(n, k=1)
        edges = [(int(x), int(y)) for x, y in zip(xs, ys) if W[x, y] > 0]
        for x, y in edges:
            k = self.edge_curvature(W, D, x, y, den)
            K[x, y] = K[y, x] = k
        return K

    def compute_with_diagnostics(self, W: np.ndarray, tol: float = 1e-9):
        """Curvature plus the metric-consistency diagnostic, from one pass.

        Returns ``(K, diagnostics)``. The diagnostic answers M-6 and costs
        nothing: the numerator W1 is measured in the weighted *shortest-path*
        metric while the denominator is the *direct* edge weight, and the two
        agree only where the direct edge IS the geodesic. Under d = w a strong
        edge is a LONG edge, so every edge with w > 2*w0 has a cheaper two-hop
        detour -- and in a forming clique w tends to 1, which puts the defect
        exactly where the signal is claimed. `shortest_path` is already computed
        inside `compute`; this method simply keeps it instead of discarding it.

        `frac_direct_is_shortest` near 1 means the reported |kappa| is faithful;
        below 1 it is an upper bound, and `mean_overstatement` says by how much.
        """
        self._memo = {}
        W = np.asarray(W, dtype=np.float64)
        n = W.shape[0]
        K = np.full((n, n), np.nan)
        empty = {"frac_direct_is_shortest": float("nan"), "n_edges": 0,
                 "mean_overstatement": float("nan"), "max_overstatement": float("nan")}
        if n < 2 or not np.any(W > 0):
            return K, empty
        Lw = self.lengths(W)
        D = shortest_path(Lw, method="D", directed=False, unweighted=False)
        den = self._denominators(W, D)
        xs, ys = np.triu_indices(n, k=1)
        edges = [(int(x), int(y)) for x, y in zip(xs, ys) if W[x, y] > 0]
        for x, y in edges:
            K[x, y] = K[y, x] = self.edge_curvature(W, D, x, y, den)
        # The diagnostic compares the denominator actually used with the geodesic.
        w = np.asarray([den[x, y] for x, y in edges], dtype=float)
        d = np.asarray([D[x, y] for x, y in edges], dtype=float)
        ok = np.isfinite(d) & (d > 0)
        # ratio > 1 means the denominator used (w) exceeds the true geodesic (d),
        # which inflates |1 - W1/d_used| for that edge.
        ratio = np.divide(w, d, out=np.ones_like(w), where=ok)
        consistent = ok & (w <= d + tol)
        diag = {
            "frac_direct_is_shortest": float(consistent.mean()) if w.size else float("nan"),
            "n_edges": int(w.size),
            "mean_overstatement": float(ratio[ok].mean()) if ok.any() else float("nan"),
            "max_overstatement": float(ratio[ok].max()) if ok.any() else float("nan"),
        }
        return K, diag

    def edge_values(self, W: np.ndarray) -> np.ndarray:
        K = self.compute(W)
        iu = np.triu_indices(K.shape[0], k=1)
        v = K[iu]
        return v[np.isfinite(v)]


def curvature_matrix(W: np.ndarray, **kw) -> np.ndarray:
    return OllivierRicciCurvature(**kw).compute(W)


def augmented_forman_ricci(W: np.ndarray) -> np.ndarray:
    """Augmented Forman-Ricci curvature including triangle contributions (AFR-3).

    Cheaper than Ollivier (no transport problem per edge) and used as the
    curvature-notion ablation that answers "why Ollivier and not Forman?".

    Vectorised. The reference implementation below loops over every node pair in
    Python and costs ~20 ms on a 66-node graph, which is invisible at one call
    per snapshot and fatal at thirty calls per snapshot -- and thirty per
    snapshot is exactly what the discrete Ricci flow needs. With
    S = W^(-1/2) on the support of W and A the 0/1 support:

        triangles  ->  W * (S @ S)
        parallels  ->  sqrt(W) * (rowsum(S) - S @ A - S), symmetrised

    Both identities are exact, and `augmented_forman_ricci_reference` is kept so
    the smoke suite can assert equality on random graphs rather than trusting
    the derivation.
    """
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[0]
    K = np.full((n, n), np.nan)
    if n < 2 or not np.any(W > 0):
        return K
    A = (W > 0)
    deg = W.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(A, 1.0 / np.sqrt(np.where(A, W, 1.0)), 0.0)
    rowS = S.sum(axis=1)
    SA = S @ A.astype(np.float64)
    tri = S @ S                                   # sum_t S[x,t] S[t,y]
    par = (rowS[:, None] + rowS[None, :]) - (SA + SA.T) - 2.0 * S
    den = deg[:, None] + deg[None, :]
    den = np.where(den > 1e-12, den, 1e-12)
    sq = np.sqrt(np.where(A, W, 0.0))
    # Compute ON THE SUPPORT ONLY. Off-edge entries of `tri` and `par` can be
    # large or infinite when some weight is near zero, and 0 * inf is NaN --
    # harmless here because those cells are masked out immediately afterwards,
    # but it raises a RuntimeWarning on every snapshot and, with
    # sparsification="none", the contamination can reach a real edge. Zeroing
    # off-support first makes the arithmetic exact rather than merely masked.
    triS = np.where(A, tri, 0.0)
    parS = np.where(A, par, 0.0)
    val = (deg[:, None] + deg[None, :] - W * sq * parS) / den
    out = val + W * triS / den
    K = np.where(A, out, np.nan)
    np.fill_diagonal(K, np.nan)
    return 0.5 * (K + K.T)


def augmented_forman_ricci_reference(W: np.ndarray) -> np.ndarray:
    """The original loop implementation, kept as the equality oracle."""
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[0]
    K = np.full((n, n), np.nan)
    deg = W.sum(axis=1)
    xs, ys = np.triu_indices(n, k=1)
    for x, y in zip(xs, ys):
        w = W[x, y]
        if w <= 0:
            continue
        tri = np.flatnonzero((W[x] > 0) & (W[y] > 0))
        tri_term = float(np.sum([w / np.sqrt(W[x, t] * W[y, t]) for t in tri if t not in (x, y)]))
        par_x = np.sum([w / np.sqrt(w * W[x, k]) for k in np.flatnonzero(W[x] > 0)
                        if k != y and W[y, k] == 0])
        par_y = np.sum([w / np.sqrt(w * W[y, k]) for k in np.flatnonzero(W[y] > 0)
                        if k != x and W[x, k] == 0])
        val = w * (deg[x] / w + deg[y] / w - float(par_x + par_y)) / max(deg[x] + deg[y], 1e-12)
        K[x, y] = K[y, x] = val + tri_term / max(deg[x] + deg[y], 1e-12)
    return K



