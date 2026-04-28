"""
cross_token_orc.py
==================

Rolling cross-token correlation graphs and optional Networkit+POT
Ollivier–Ricci edge curvatures. Shared by ``experiments/04_*`` and
``experiments/06_llm_sweep.py``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

# Match ``experiments/build_abm_corpus`` / Path A corpus (standardized columns).
SINKHORN_REG = 0.1


def corr_matrix_from_window(returns_win: np.ndarray) -> np.ndarray:
    """Pearson correlation of standardized window columns, shape ``(n, n)``."""
    x = returns_win - returns_win.mean(axis=0, keepdims=True)
    s = x.std(axis=0, keepdims=True) + 1e-8
    x = x / s
    denom = max(1, returns_win.shape[0] - 1)
    c = (x.T @ x) / denom
    return np.clip(np.nan_to_num(c, nan=0.0), -1.0, 1.0)


def rolling_corr_graphs(returns_matrix: np.ndarray, window: int) -> Iterable[np.ndarray]:
    """Yield correlation matrix ``C`` at each end index ``t in [window, T)``."""
    t_total = returns_matrix.shape[0]
    for t in range(window, t_total):
        yield corr_matrix_from_window(returns_matrix[t - window : t])


def edge_list_from_corr(c: np.ndarray, top_k_per_node: int = 4) -> List[Tuple[int, int, float]]:
    """Undirected edges from per-node top-|corr| neighbors; weight ``1-|corr|``."""
    n = c.shape[0]
    abs_c = np.abs(c)
    np.fill_diagonal(abs_c, 0.0)
    edges: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        for j in np.argsort(-abs_c[i])[:top_k_per_node]:
            j = int(j)
            if j == i:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in edges:
                continue
            edges[(a, b)] = max(1e-3, 1.0 - float(abs_c[a, b]))
    return [(a, b, w) for (a, b), w in edges.items()]


def _proxy_edge_kappas(edges: List[Tuple[int, int, float]]) -> Tuple[np.ndarray, np.ndarray]:
    k = np.array([1.0 - 2.0 * w for _, _, w in edges], dtype=np.float64)
    w_arr = np.array([w for _, _, w in edges], dtype=np.float64)
    return k, w_arr


def compute_orc_for_graph(
    edges: List[Tuple[int, int, float]],
    *,
    force_proxy: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(edge_kappas, edge_weights)``.

    If ``force_proxy`` is True, use the correlation-weight proxy only.
    Otherwise try Networkit+POT Sinkhorn ORC; fall back to the same proxy if
    dependencies are missing.
    """
    if not edges:
        return np.zeros(0), np.zeros(0)
    if force_proxy:
        return _proxy_edge_kappas(edges)
    try:
        import networkit as nk  # type: ignore[import-untyped]
        import ot  # type: ignore[import-untyped]

        n_nodes = 1 + max(max(a, b) for a, b, _ in edges)
        g = nk.graph.Graph(n_nodes, weighted=True, directed=False)
        for a, b, w in edges:
            g.addEdge(int(a), int(b), float(w))
        apsp = nk.distance.APSP(g)
        apsp.run()
        dist = np.asarray(apsp.getDistances(), dtype=np.float64)
        dist[~np.isfinite(dist)] = 1e6

        def mu(x: int) -> Tuple[np.ndarray, np.ndarray]:
            nbrs = [int(v) for v in g.iterNeighbors(x)]
            if not nbrs:
                return np.array([x]), np.array([1.0])
            return np.asarray(nbrs, dtype=np.int64), np.ones(len(nbrs)) / len(nbrs)

        kappas = np.zeros(len(edges), dtype=np.float64)
        weights = np.zeros(len(edges), dtype=np.float64)
        for idx, (a, b, w) in enumerate(edges):
            xs, px = mu(int(a))
            ys, py = mu(int(b))
            m_xy = dist[np.ix_(xs, ys)]
            try:
                wd = float(ot.sinkhorn2(px, py, m_xy, reg=SINKHORN_REG, numItermax=50))
            except Exception:
                wd = float(ot.emd2(px, py, m_xy))
            kappas[idx] = 1.0 - wd / max(dist[a, b], 1e-6)
            weights[idx] = w
        return kappas, weights
    except ImportError:
        return _proxy_edge_kappas(edges)


__all__ = [
    "SINKHORN_REG",
    "corr_matrix_from_window",
    "rolling_corr_graphs",
    "edge_list_from_corr",
    "compute_orc_for_graph",
]


