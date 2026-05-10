"""Ollivier-Ricci curvature on weighted graphs."""

from __future__ import annotations

import os
from collections.abc import Hashable
from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

_pot_module: Any = None
_pot_import_attempted = False


def _import_pot() -> Any:
    global _pot_module, _pot_import_attempted
    if _pot_import_attempted:
        return _pot_module
    _pot_import_attempted = True
    try:
        import ot as _ot
        _pot_module = _ot
    except ImportError:
        _pot_module = None
    return _pot_module


def has_pot() -> bool:
    return _import_pot() is not None


def _csr_from_networkx(G: nx.Graph) -> tuple[sp.csr_matrix, list[Hashable]]:
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return sp.csr_matrix((0, 0)), []
    idx = {v: i for i, v in enumerate(nodes)}
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for u, v, w in G.edges(data="weight", default=1.0):
        ui, vi = idx[u], idx[v]
        if ui == vi:
            continue
        rows.append(ui); cols.append(vi); data.append(float(w))
        rows.append(vi); cols.append(ui); data.append(float(w))
    A = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    return A, nodes


def _all_pairs_shortest_paths(
    G: nx.Graph,
) -> tuple[np.ndarray, dict[Hashable, int]]:
    A, nodes = _csr_from_networkx(G)
    if A.shape[0] == 0:
        return np.zeros((0, 0)), {}
    D = csgraph.dijkstra(A, directed=False)
    return D, {v: i for i, v in enumerate(nodes)}


class OllivierRicciCurvature:

    def __init__(
        self,
        alpha: float = 0.5,
        method: str | None = None,
        sinkhorn_reg: float = 0.1,
        sinkhorn_max_iter: int = 200,
    ):
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        self.alpha = float(alpha)

        if method is None:
            method = os.environ.get("GEOMHERD_ORC_METHOD")
        if method is None:
            method = "lp" if has_pot() else "sinkhorn"
        if method == "auto":
            method = "lp" if has_pot() else "sinkhorn"
        if method == "lp" and not has_pot():
            raise ImportError(
                "method='lp' requires POT. Install with `pip install POT` "
                "or pass method='sinkhorn'."
            )
        if method not in ("lp", "sinkhorn"):
            raise ValueError(f"method must be 'lp' or 'sinkhorn'; got {method!r}")
        self.method = method
        self.sinkhorn_reg = float(sinkhorn_reg)
        self.sinkhorn_max_iter = int(sinkhorn_max_iter)

    def _lazy_measure(
        self,
        v: Hashable,
        nbrs: dict[Hashable, list[Hashable]],
        nbr_weights: dict[Hashable, np.ndarray],
    ) -> tuple[list[Hashable], np.ndarray]:
        ns = nbrs[v]
        if not ns:
            return [v], np.array([1.0])
        ws = nbr_weights[v]
        total = float(ws.sum())
        if total <= 0.0:
            return [v], np.array([1.0])
        p_neighbors = (1.0 - self.alpha) * ws / total
        support = [v, *ns]
        mass = np.concatenate([[self.alpha], p_neighbors])
        return support, mass

    def _wasserstein(
        self,
        p: np.ndarray,
        q: np.ndarray,
        D_sub: np.ndarray,
    ) -> float:
        if self.method == "lp":
            ot = _import_pot()
            if ot is None:
                raise RuntimeError("POT became unavailable mid-run")
            cost = ot.emd2(p, q, D_sub, numItermax=200_000)
            return float(cost)

        ot = _import_pot()
        if ot is None:
            d = float(np.abs(np.outer(p, np.ones_like(q)) - np.outer(np.ones_like(p), q)).sum())
            return d * float(D_sub.mean())
        cost = ot.sinkhorn2(
            p,
            q,
            D_sub,
            reg=self.sinkhorn_reg,
            numItermax=self.sinkhorn_max_iter,
            stopThr=1e-7,
        )
        return float(cost)

    def compute(self, G: nx.Graph) -> dict[tuple[Hashable, Hashable], float]:
        if G.number_of_edges() == 0:
            return {}

        D, node_to_idx = _all_pairs_shortest_paths(G)
        if D.size == 0:
            return {}

        nbrs: dict[Hashable, list[Hashable]] = {v: list(G.neighbors(v)) for v in G.nodes()}
        nbr_weights: dict[Hashable, np.ndarray] = {}
        for v, ns in nbrs.items():
            if not ns:
                nbr_weights[v] = np.zeros(0)
                continue
            ws = np.asarray([G[v][u].get("weight", 1.0) for u in ns], dtype=float)
            nbr_weights[v] = ws

        curvatures: dict[tuple[Hashable, Hashable], float] = {}
        for u, v in G.edges():
            d_uv = D[node_to_idx[u], node_to_idx[v]]
            if not np.isfinite(d_uv) or d_uv < 1e-12:
                curvatures[(u, v)] = 0.0
                curvatures[(v, u)] = 0.0
                continue

            mu_u_support, mu_u_mass = self._lazy_measure(u, nbrs, nbr_weights)
            mu_v_support, mu_v_mass = self._lazy_measure(v, nbrs, nbr_weights)
            support = list(set(mu_u_support) | set(mu_v_support))
            if len(support) <= 1:
                curvatures[(u, v)] = 1.0
                curvatures[(v, u)] = 1.0
                continue

            sup_idx = {s: i for i, s in enumerate(support)}
            n_sup = len(support)
            p = np.zeros(n_sup)
            q = np.zeros(n_sup)
            for s, m in zip(mu_u_support, mu_u_mass, strict=True):
                p[sup_idx[s]] = m
            for s, m in zip(mu_v_support, mu_v_mass, strict=True):
                q[sup_idx[s]] = m
            ps, qs = p.sum(), q.sum()
            if ps <= 0 or qs <= 0:
                curvatures[(u, v)] = 0.0
                curvatures[(v, u)] = 0.0
                continue
            p = p / ps
            q = q / qs

            D_sub = np.empty((n_sup, n_sup))
            for i, si in enumerate(support):
                for j, sj in enumerate(support):
                    D_sub[i, j] = D[node_to_idx[si], node_to_idx[sj]]
            D_sub[~np.isfinite(D_sub)] = D_sub[np.isfinite(D_sub)].max() * 100.0 if np.any(np.isfinite(D_sub)) else 1.0

            try:
                w1 = self._wasserstein(p, q, D_sub)
            except Exception:
                curvatures[(u, v)] = 0.0
                curvatures[(v, u)] = 0.0
                continue

            kappa = 1.0 - w1 / float(d_uv)
            curvatures[(u, v)] = float(kappa)
            curvatures[(v, u)] = float(kappa)

        return curvatures


def compute_geometric_metrics(
    G: nx.Graph,
    curvature_computer: OllivierRicciCurvature | None = None,
) -> dict[str, Any]:
    if curvature_computer is None:
        curvature_computer = OllivierRicciCurvature()

    n_edges = G.number_of_edges()
    n_nodes = G.number_of_nodes()
    if n_edges == 0:
        return {
            "kappa_mean": float("nan"),
            "kappa_var": float("nan"),
            "kappa_min": float("inf"),
            "kappa_max": float("-inf"),
            "kappa_distribution": np.zeros(0),
            "full_curvatures": {},
            "n_edges": 0,
            "n_nodes": n_nodes,
        }

    full_kappa = curvature_computer.compute(G)
    edge_kappa = np.array([full_kappa[(u, v)] for u, v in G.edges()])
    return {
        "kappa_mean": float(np.mean(edge_kappa)),
        "kappa_var": float(np.var(edge_kappa)),
        "kappa_min": float(np.min(edge_kappa)),
        "kappa_max": float(np.max(edge_kappa)),
        "kappa_distribution": edge_kappa,
        "full_curvatures": full_kappa,
        "n_edges": n_edges,
        "n_nodes": n_nodes,
    }
