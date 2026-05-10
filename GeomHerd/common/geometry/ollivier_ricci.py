"""Ollivier-Ricci curvature on weighted graphs (geometric measurement pipeline)."""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

_pot_mod = None  # type: ignore[assignment]
_pot_tried = False


def _import_pot():
    """Return the ``ot`` module, or None if unavailable."""
    global _pot_mod, _pot_tried
    if _pot_tried:
        return _pot_mod
    _pot_tried = True
    try:
        import ot as _ot  # type: ignore

        _pot_mod = _ot
    except ImportError:
        _pot_mod = None
    return _pot_mod


def has_pot() -> bool:
    return _import_pot() is not None


def _csr_from_nx(G: nx.Graph) -> Tuple[sp.csr_matrix, List]:
    """Convert weighted NetworkX graph to a SciPy CSR matrix.

    Returns
    -------
    A : csr_matrix (n × n)
    nodes : list of node identifiers; A[i, j] uses index `nodes.index(.)`.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return sp.csr_matrix((0, 0)), []
    idx = {v: i for i, v in enumerate(nodes)}
    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    for u, v, w in G.edges(data="weight", default=1.0):
        ui, vi = idx[u], idx[v]
        if ui == vi:
            continue
        rows.append(ui); cols.append(vi); data.append(float(w))
        rows.append(vi); cols.append(ui); data.append(float(w))
    A = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    return A, nodes


def _all_pairs_shortest_paths(G: nx.Graph) -> Tuple[np.ndarray, Dict]:
    """All-pairs Dijkstra via scipy CSR. Returns dense (n, n) distance matrix.

    Disconnected pairs receive np.inf (then handled by the caller).
    """
    A, nodes = _csr_from_nx(G)
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 0)), {}
    D = csgraph.dijkstra(A, directed=False)
    node_to_idx = {v: i for i, v in enumerate(nodes)}
    return D, node_to_idx


class OllivierRicciCurvature:
    """Edge-level Ollivier-Ricci curvature with exact-LP W₁ by default.

    Parameters
    ----------
    alpha : float in (0, 1)
        Lazy-walk laziness; default 0.5 per paper §3.2.
    method : str, optional
        "lp"      — exact 1-Wasserstein via POT's `ot.emd2` (default on Linux).
        "sinkhorn" — regularized OT, kept for benchmarking. Documented as
                    biasing W₁ upward by O(sinkhorn_reg).
        "auto"    — use LP if POT is available, else Sinkhorn.

        If *method* is omitted, the effective default is ``lp`` on Linux and
        ``sinkhorn`` on macOS (see module docstring).  Override with env
        ``GEOMHERD_ORC_METHOD`` or by passing this argument explicitly.
    sinkhorn_reg : float
        ε for Sinkhorn. Only used when method="sinkhorn".
    sinkhorn_max_iter : int
        Hard cap on Sinkhorn iterations. Convergence (tol=1e-7) usually
        triggers earlier; this prevents pathological non-convergent cases.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        method: Optional[str] = None,
        sinkhorn_reg: float = 0.1,
        sinkhorn_max_iter: int = 200,
    ):
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0,1); got {alpha}")
        self.alpha = float(alpha)
        if method is None:
            method = os.environ.get("GEOMHERD_ORC_METHOD")
            if method is None:
                method = "sinkhorn" if sys.platform == "darwin" else "lp"
        if method == "auto":
            method = "lp" if has_pot() else "sinkhorn"
        if method == "lp" and not has_pot():
            raise ImportError(
                "method='lp' requires POT (`pip install pot`). "
                "Either install POT or pass method='sinkhorn'."
            )
        if method not in ("lp", "sinkhorn"):
            raise ValueError(f"method must be 'lp' or 'sinkhorn'; got {method!r}")
        self.method = method
        self.reg = float(sinkhorn_reg)
        self.max_iter = int(sinkhorn_max_iter)


    def compute(self, G: nx.Graph) -> Dict[Tuple, float]:
        """Compute κ_OR for every edge of G. Stores both (u,v) and (v,u) keys."""
        if G.number_of_edges() == 0:
            return {}

        D, node_to_idx = _all_pairs_shortest_paths(G)
        if D.size == 0:
            return {}

        nbrs: Dict = {v: list(G.neighbors(v)) for v in G.nodes()}
        nbr_weights: Dict = {}
        for v, ns in nbrs.items():
            if not ns:
                nbr_weights[v] = np.zeros(0)
                continue
            ws = np.asarray([G[v][u].get("weight", 1.0) for u in ns], dtype=float)
            nbr_weights[v] = ws

        curvatures: Dict[Tuple, float] = {}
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
            for s, m in zip(mu_u_support, mu_u_mass):
                p[sup_idx[s]] = m
            for s, m in zip(mu_v_support, mu_v_mass):
                q[sup_idx[s]] = m
            ps, qs = p.sum(), q.sum()
            if ps > 0:
                p /= ps
            if qs > 0:
                q /= qs

            sup_rows = np.fromiter(
                (node_to_idx[s] for s in support), dtype=int, count=n_sup
            )
            C = D[np.ix_(sup_rows, sup_rows)]
            if not np.all(np.isfinite(C)):
                finite_max = np.where(np.isfinite(C), C, 0).max()
                fill = max(finite_max * 10.0, 1.0)
                C = np.where(np.isfinite(C), C, fill)

            w1 = self._w1(p, q, C)
            k = 1.0 - w1 / d_uv
            curvatures[(u, v)] = k
            curvatures[(v, u)] = k
        return curvatures


    def _lazy_measure(self, x, nbrs, nbr_weights) -> Tuple[List, np.ndarray]:
        """Build the lazy-walk measure μ_x = α·δ_x + (1-α)·w(x,·)/W(x).

        Returns (support_list, mass_array) for non-zero atoms only.
        """
        ns = nbrs[x]
        ws = nbr_weights[x]
        if len(ns) == 0:
            return [x], np.array([1.0])
        Wx = float(ws.sum())
        if Wx <= 0:
            return [x], np.array([1.0])
        support = [x] + list(ns)
        mass = np.empty(len(support), dtype=float)
        mass[0] = self.alpha
        mass[1:] = (1.0 - self.alpha) * ws / Wx
        return support, mass

    def _w1(self, p: np.ndarray, q: np.ndarray, C: np.ndarray) -> float:
        """1-Wasserstein distance via the chosen solver."""
        if self.method == "lp":
            pot = _import_pot()
            if pot is None:
                raise RuntimeError("POT (ot) required for method='lp'")
            try:
                return float(
                    pot.emd2(p, q, C, numItermax=200_000, numThreads=1)
                )
            except TypeError:
                return float(pot.emd2(p, q, C, numItermax=200_000))
        return self._sinkhorn(p, q, C)

    def _sinkhorn(self, p: np.ndarray, q: np.ndarray, C: np.ndarray) -> float:
        """Sinkhorn-Knopp with early stopping (tol = 1e-7)."""
        eps = max(self.reg, 1e-8)
        K = np.exp(-C / eps)
        K = np.maximum(K, 1e-30)
        u = np.ones_like(p)
        u_prev = u.copy()
        for it in range(self.max_iter):
            v = q / (K.T @ u + 1e-30)
            u = p / (K @ v + 1e-30)
            if it > 0 and np.max(np.abs(u - u_prev)) < 1e-7:
                break
            u_prev = u.copy()
        T = (u[:, None] * K) * v[None, :]
        return float(np.sum(T * C))


class RicciFlow:
    """Discrete Ricci flow:  w^{s+1}(e) = w^s(e) · (1 − ε · κ(e)).

    Used as a *descriptor generator*: we extract scalars along the flow path
    (notably the first-passage time of a neckpinch) but never apply surgery.
    The simulator-time τ_sing detector lives in `pinch_points.py` and
    operates on the snapshot trajectory; this class is retained for
    standalone smoke-tests and the legacy `compute_singularity_timing` API.
    """

    def __init__(
        self,
        epsilon: float = 0.1,
        n_iterations: int = 20,
        surgery_threshold: float = 0.05,
        curvature_computer: Optional[OllivierRicciCurvature] = None,
    ):
        self.eps = float(epsilon)
        self.n_iter = int(n_iterations)
        self.surg_thresh = float(surgery_threshold)
        self.orc = curvature_computer or OllivierRicciCurvature()

    def flow(self, G: nx.Graph, track_history: bool = True) -> Dict:
        Gf = G.copy()
        hist: List[Dict] = []
        tau_sing = self.n_iter
        for s in range(self.n_iter):
            if Gf.number_of_edges() == 0:
                break
            curvs = self.orc.compute(Gf)
            if track_history:
                hist.append(curvs.copy())
            ws = [Gf[u][v].get("weight", 1.0) for u, v in Gf.edges()]
            if ws:
                mw, sw = float(np.mean(ws)), float(np.std(ws))
                for (u, v), k in curvs.items():
                    if Gf.has_edge(u, v):
                        w = Gf[u][v].get("weight", 1.0)
                        if abs(k) < self.surg_thresh and w > mw + 2 * sw:
                            tau_sing = min(tau_sing, s)
                            break
            remove: List[Tuple] = []
            for u, v in list(Gf.edges()):
                k = curvs.get((u, v), 0.0)
                nw = Gf[u][v].get("weight", 1.0) * (1.0 - self.eps * k)
                if nw < 1e-6:
                    remove.append((u, v))
                else:
                    Gf[u][v]["weight"] = nw
            Gf.remove_edges_from(remove)
            Gf.remove_nodes_from(list(nx.isolates(Gf)))
        clusters = list(nx.connected_components(Gf))
        return {
            "final_graph": Gf,
            "curvature_history": hist,
            "clusters": clusters,
            "n_clusters": len(clusters),
            "tau_sing": tau_sing,
        }


def agent_graph_to_networkx(adj: np.ndarray, threshold: float = 0.5) -> nx.Graph:
    """Convert adjacency matrix to NetworkX graph.

    Note
    ----
    Default threshold is now **0.5** (the paper §3.1 sparsification value w_0).
    The previous default of 0.05 silently produced much denser graphs and was
    a footgun when this function was called without override.
    """
    G = nx.Graph()
    N = adj.shape[0]
    for i in range(N):
        G.add_node(i)
    iu, ju = np.where(np.triu(adj, k=1) > threshold)
    for i, j in zip(iu, ju):
        G.add_edge(int(i), int(j), weight=float(adj[i, j]))
    return G


def compute_geometric_metrics(
    G_or_adj,
    curvature_computer: Optional[OllivierRicciCurvature] = None,
    threshold: float = 0.5,
) -> Dict:
    """Compute aggregate curvature metrics over G_or_adj.

    Returns dict with kappa_mean / kappa_var / distribution / counts.
    """
    if isinstance(G_or_adj, np.ndarray):
        G = agent_graph_to_networkx(G_or_adj, threshold=threshold)
    else:
        G = G_or_adj
    orc = curvature_computer or OllivierRicciCurvature()
    if G.number_of_edges() == 0:
        return {
            "kappa_mean": 0.0,
            "kappa_var": 0.0,
            "kappa_distribution": np.array([]),
            "n_positive": 0,
            "n_negative": 0,
            "n_near_zero": 0,
            "n_edges": 0,
            "full_curvatures": {},
        }
    curvs = orc.compute(G)
    seen = set()
    vals: List[float] = []
    for (u, v), k in curvs.items():
        e = (min(u, v), max(u, v))
        if e not in seen:
            vals.append(k)
            seen.add(e)
    ks = np.array(vals)
    return {
        "kappa_mean": float(np.mean(ks)),
        "kappa_var": float(np.var(ks)),
        "kappa_distribution": ks,
        "n_positive": int(np.sum(ks > 0)),
        "n_negative": int(np.sum(ks < 0)),
        "n_near_zero": int(np.sum(np.abs(ks) < 0.05)),
        "n_edges": len(ks),
        "full_curvatures": curvs,
    }


def compute_singularity_timing(
    G: nx.Graph,
    max_steps: int = 20,
    epsilon: float = 0.1,
    thresh: float = 0.05,
) -> int:
    """Run RicciFlow on G and return τ_sing (first-passage step).

    Default `max_steps` aligned to RicciFlow's own default (20). The previous
    default of 50 was inconsistent with the class default and caused
    silently-doubled flow lengths.
    """
    orc = OllivierRicciCurvature()
    flow = RicciFlow(epsilon, max_steps, thresh, orc)
    return int(flow.flow(G, track_history=False)["tau_sing"])
