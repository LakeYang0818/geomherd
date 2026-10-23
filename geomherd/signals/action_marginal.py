
"""Graph-free statistics of the action marginal: the sufficiency control.

On an exchangeable population the agreement graph is (conditionally) a random
graph whose edge probability is the collision probability of the action
marginal, so every permutation-invariant graph statistic -- density, component
counts, and mean curvature alike -- concentrates on a functional of that
marginal. The free *graph* family has about two effective degrees of freedom;
the marginal itself has (alphabet size - 1). Conditioning a curvature channel
on these graph-free statistics is therefore the sharper sufficiency test: an
increment that survives them is information in the ARRANGEMENT of edges, one
that does not is another moment of the action histogram.

All statistics use the trailing window only, so they are causal.
"""

from __future__ import annotations

import numpy as np

__all__ = ["action_marginal_scalars", "ACTION_MARGINAL_SIGNALS"]

ACTION_MARGINAL_SIGNALS = ("act_collision", "act_entropy", "act_top_share",
                           "act_switch_rate")


def action_marginal_scalars(window_actions: np.ndarray, null_action: int = 0) -> dict:
    """Four graph-free scalars of one (T, N) action window.

    act_collision   mean over steps of sum_k p_k(t)^2: the chance two random
                    agents agree at a step, i.e. the expected edge weight
    act_entropy     entropy of the pooled action histogram (nats)
    act_top_share   share of the most common action in the pooled histogram
    act_switch_rate share of (agent, step) pairs on which the action changed
    """
    A = np.asarray(window_actions)
    T, N = A.shape
    if T == 0 or N == 0:
        return {k: float("nan") for k in ACTION_MARGINAL_SIGNALS}
    col = []
    for t in range(T):
        row = A[t][A[t] != null_action]
        if row.size == 0:
            col.append(0.0)
            continue
        _, c = np.unique(row, return_counts=True)
        p = c / float(N)
        col.append(float((p ** 2).sum()))
    pooled = A[A != null_action]
    if pooled.size:
        _, c = np.unique(pooled, return_counts=True)
        p = c / c.sum()
        ent = float(-(p * np.log(p)).sum())
        top = float(p.max())
    else:
        ent, top = 0.0, 0.0
    sw = float((A[1:] != A[:-1]).mean()) if T > 1 else 0.0
    return {"act_collision": float(np.mean(col)), "act_entropy": ent,
            "act_top_share": top, "act_switch_rate": sw}
