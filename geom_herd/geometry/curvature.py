"""
Geometric Measurement Pipeline
Ollivier-Ricci curvature, Ricci flow, surgery, aggregate metrics.
Supports both adjacency matrices and NetworkX graphs.
"""

import numpy as np
import networkx as nx
from typing import Dict, Tuple


class OllivierRicciCurvature:
    """Compute OR curvature: κ(x,y) = 1 - W₁(μ_x,μ_y)/d(x,y)."""

    def __init__(self, alpha=0.5, method="sinkhorn", sinkhorn_reg=0.1):
        self.alpha = alpha
        self.method = method
        self.reg = sinkhorn_reg

    def compute(self, G: nx.Graph) -> Dict[Tuple, float]:
        """Compute curvature for all edges."""
        curvatures = {}
        # Shortest paths (for small graphs)
        try:
            sp = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
        except (nx.NetworkXError, ValueError):
            sp = {}
            for cc in nx.connected_components(G):
                sub = G.subgraph(cc)
                sp.update(dict(nx.all_pairs_dijkstra_path_length(sub, weight="weight")))

        for u, v in G.edges():
            d_uv = sp.get(u, {}).get(v, G[u][v].get("weight", 1.0))
            if d_uv < 1e-10:
                curvatures[(u, v)] = curvatures[(v, u)] = 0.0
                continue
            mu_u = self._lazy_measure(G, u)
            mu_v = self._lazy_measure(G, v)
            support = list(set(mu_u) | set(mu_v))
            if len(support) <= 1:
                curvatures[(u, v)] = curvatures[(v, u)] = 1.0
                continue
            w1 = self._w1(mu_u, mu_v, support, sp)
            k = 1.0 - w1 / d_uv
            curvatures[(u, v)] = curvatures[(v, u)] = k
        return curvatures

    def _lazy_measure(self, G, x):
        nbrs = list(G.neighbors(x))
        if not nbrs:
            return {x: 1.0}
        ws = np.array([G[x][n].get("weight", 1.0) for n in nbrs])
        Wx = ws.sum()
        mu = {x: self.alpha}
        for i, n in enumerate(nbrs):
            mu[n] = (1 - self.alpha) * ws[i] / Wx
        return mu

    def _w1(self, mu1, mu2, support, sp):
        n = len(support)
        si = {s: i for i, s in enumerate(support)}
        p = np.zeros(n)
        q = np.zeros(n)
        for s, m in mu1.items():
            if s in si:
                p[si[s]] = m
        for s, m in mu2.items():
            if s in si:
                q[si[s]] = m
        ps, qs = p.sum(), q.sum()
        if ps > 0:
            p /= ps
        if qs > 0:
            q /= qs
        C = np.zeros((n, n))
        for i, si_ in enumerate(support):
            for j, sj_ in enumerate(support):
                C[i, j] = sp.get(si_, {}).get(sj_, 1.0) if si_ != sj_ else 0
        return self._sinkhorn(p, q, C)

    def _sinkhorn(self, p, q, C):
        eps = max(self.reg, 1e-8)
        K = np.exp(-C / eps)
        K = np.maximum(K, 1e-30)
        u = np.ones(len(p))
        for _ in range(50):
            v = q / (K.T @ u + 1e-30)
            u = p / (K @ v + 1e-30)
        T = np.diag(u) @ K @ np.diag(v)
        return np.sum(T * C)


class RicciFlow:
    """Discrete Ricci flow: w^{s+1}(e) = w^s(e) × (1 - ε × κ(e))."""

    def __init__(
        self, epsilon=0.1, n_iterations=20, surgery_threshold=0.05, curvature_computer=None
    ):
        self.eps = epsilon
        self.n_iter = n_iterations
        self.surg_thresh = surgery_threshold
        self.orc = curvature_computer or OllivierRicciCurvature()

    def flow(self, G: nx.Graph, track_history=True):
        Gf = G.copy()
        hist = []
        tau_sing = self.n_iter
        for s in range(self.n_iter):
            if Gf.number_of_edges() == 0:
                break
            curvs = self.orc.compute(Gf)
            if track_history:
                hist.append(curvs.copy())
            # Check neckpinch
            ws = [Gf[u][v].get("weight", 1.0) for u, v in Gf.edges()]
            if ws:
                mw, sw = np.mean(ws), np.std(ws)
                for (u, v), k in curvs.items():
                    if Gf.has_edge(u, v):
                        w = Gf[u][v].get("weight", 1.0)
                        if abs(k) < self.surg_thresh and w > mw + 2 * sw:
                            tau_sing = min(tau_sing, s)
                            break
            # Update weights
            remove = []
            for u, v in Gf.edges():
                k = curvs.get((u, v), 0)
                nw = Gf[u][v].get("weight", 1.0) * (1 - self.eps * k)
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


def agent_graph_to_networkx(adj: np.ndarray, threshold: float = 0.05) -> nx.Graph:
    """Convert adjacency matrix to NetworkX graph."""
    G = nx.Graph()
    N = adj.shape[0]
    for i in range(N):
        G.add_node(i)
    for i in range(N):
        for j in range(i + 1, N):
            if adj[i, j] > threshold:
                G.add_edge(i, j, weight=adj[i, j])
    return G


def compute_geometric_metrics(G_or_adj, curvature_computer=None) -> Dict:
    """Compute aggregate curvature metrics."""
    if isinstance(G_or_adj, np.ndarray):
        G = agent_graph_to_networkx(G_or_adj, threshold=0.05)
    else:
        G = G_or_adj
    orc = curvature_computer or OllivierRicciCurvature()
    if G.number_of_edges() == 0:
        return {
            "kappa_mean": 0,
            "kappa_var": 0,
            "kappa_distribution": np.array([]),
            "n_positive": 0,
            "n_negative": 0,
            "n_near_zero": 0,
            "n_edges": 0,
            "full_curvatures": {},
        }
    curvs = orc.compute(G)
    seen = set()
    vals = []
    for (u, v), k in curvs.items():
        e = (min(u, v), max(u, v))
        if e not in seen:
            vals.append(k)
            seen.add(e)
    ks = np.array(vals)
    return {
        "kappa_mean": np.mean(ks),
        "kappa_var": np.var(ks),
        "kappa_distribution": ks,
        "n_positive": int(np.sum(ks > 0)),
        "n_negative": int(np.sum(ks < 0)),
        "n_near_zero": int(np.sum(np.abs(ks) < 0.05)),
        "n_edges": len(ks),
        "full_curvatures": curvs,
    }


def compute_singularity_timing(G, max_steps=50, epsilon=0.1, thresh=0.05):
    orc = OllivierRicciCurvature()
    flow = RicciFlow(epsilon, max_steps, thresh, orc)
    return flow.flow(G, track_history=False)["tau_sing"]


