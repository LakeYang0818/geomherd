
"""Holm-Bonferroni step-down correction.

The paired comparison against K baselines is a family of K tests. Reporting a
raw p where the method section promises a corrected one is the single most
likely reason a reviewer stops trusting the table.
"""

from __future__ import annotations

import numpy as np


def holm_bonferroni(pvals, alpha: float = 0.05):
    p = np.asarray(pvals, dtype=float)
    n = p.size
    if n == 0:
        return {"p_adjusted": p, "reject": np.zeros(0, dtype=bool), "alpha": alpha}
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * p[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return {"p_adjusted": adj, "reject": adj < alpha, "alpha": float(alpha),
            "n_tests": int(n)}



