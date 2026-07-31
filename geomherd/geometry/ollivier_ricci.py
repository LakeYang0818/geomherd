"""Ollivier-Ricci curvature on weighted graphs.

kappa(x,y) = 1 - W1(mu_x, mu_y) / d(x,y)

[INVARIANT] Edge length is the similarity itself, d(i,j) = w(i,j) -- deliberately
not 1-w and not -log w. Reversing this convention inverts the sign of the herding
signal, because a denser agreement clique would then read as *longer* edges. The
only 1-w anywhere in the pipeline is the curvature formula above.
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
    "ExactTransportBackend",
    "SinkhornTransportBackend",
    "TransportBackend",
    "has_pot",
    "make_backend",
]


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

    def __post_init__(self) -> None:
        if self.backend is None:
            self.backend = make_backend(self.method, self.sinkhorn_reg, self.sinkhorn_max_iter)
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")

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

    def edge_curvature(self, W: np.ndarray, D: np.ndarray, x: int, y: int) -> float:
        d_xy = W[x, y]
        if d_xy <= 0:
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

    def compute(self, W: np.ndarray) -> np.ndarray:
        """Return a dense symmetric curvature matrix; NaN off the edge set."""
        self._memo = {}
        W = np.asarray(W, dtype=np.float64)
        n = W.shape[0]
        K = np.full((n, n), np.nan)
        if n < 2 or not np.any(W > 0):
            return K
        D = shortest_path(W, method="D", directed=False, unweighted=False)
        xs, ys = np.triu_indices(n, k=1)
        edges = [(int(x), int(y)) for x, y in zip(xs, ys) if W[x, y] > 0]
        for x, y in edges:
            k = self.edge_curvature(W, D, x, y)
            K[x, y] = K[y, x] = k
        return K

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
    """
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

