"""Cont & Bouchaud (2000): Percolation herding → fat tails."""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class ContBouchaudParams:
    N: int = 5000
    c: float = 0.9  # Connection prob = c/N. Near-critical: c ≈ 0.9
    a: float = 0.02  # Activity rate per cluster
    market_depth: float = 1.0
    T: int = 10000
    seed: Optional[int] = None


class ContBouchaudModel:
    def __init__(self, params=None):
        if params is None:
            params = ContBouchaudParams()
        self.params = params
        self.rng = np.random.default_rng(params.seed)
        self.returns = self.prices = None
        self.cluster_sizes_hist = []

    def _find_clusters_union_find(self, N, c):
        """Union-Find based Erdos-Renyi clustering."""
        parent = list(range(N))
        rank = [0] * N

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx == ry:
                return
            if rank[rx] < rank[ry]:
                rx, ry = ry, rx
            parent[ry] = rx
            if rank[rx] == rank[ry]:
                rank[rx] += 1

        p = c / N
        n_edges = self.rng.binomial(N * (N - 1) // 2, p)
        for _ in range(n_edges):
            i, j = self.rng.integers(0, N, size=2)
            if i != j:
                union(i, j)

        clusters = {}
        for i in range(N):
            r = find(i)
            clusters.setdefault(r, []).append(i)
        return [len(v) for v in clusters.values()]

    def simulate(self):
        p = self.params
        returns = np.zeros(p.T)
        prices = np.zeros(p.T + 1)
        prices[0] = 100.0

        for t in range(p.T):
            sizes = self._find_clusters_union_find(p.N, p.c)
            if t % 200 == 0:
                self.cluster_sizes_hist.append(sizes)
            excess = 0
            for s in sizes:
                r = self.rng.random()
                if r < p.a:
                    excess += s
                elif r < 2 * p.a:
                    excess -= s
            returns[t] = excess / (p.market_depth * p.N)
            prices[t + 1] = prices[t] * np.exp(returns[t])

        self.returns = returns
        self.prices = prices
        return {"prices": prices, "returns": returns}

    def get_stylized_facts(self):
        from geom_herd.utils.stylized_facts import compute_all_stylized_facts

        return compute_all_stylized_facts(self.returns, self.prices)


