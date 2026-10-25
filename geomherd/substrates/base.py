
"""The substrate contract.

Anything that emits a discrete action per agent per step can be measured by
GeomHerd: a hand-coded ABM, an LLM agent swarm, a flocking simulation, or a
disclosure-data replay. Only ``actions`` and ``order_parameter`` are required;
prices exist so the price-graph comparators have something to read.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SubstrateOutput:
    actions: np.ndarray                       # (T, N) int, 0 = no action
    order_parameter: np.ndarray               # (T,) float in [0, 1]
    prices: np.ndarray | None = None          # (T, n_assets)
    returns: np.ndarray | None = None         # (T, n_assets)
    trades: np.ndarray | None = None          # (T, N, n_assets)
    meta: dict = field(default_factory=dict)
    #: [rb2] ground truth for modular substrates, None elsewhere
    block_order: np.ndarray | None = None     # (T, B) alignment within each block
    agent_block: np.ndarray | None = None     # (N,) block label of each agent
    coupling: np.ndarray | None = None        # (N, N) planted coupling, 0/1

    def event_time(self, theta: float = 0.5, kind: str = "global") -> int:
        """First crossing of an order parameter; -1 when it never crosses.

        kind="global"       population alignment (the original event)
        kind="first_block"  some community has aligned: a local herd exists
        kind="spread"       a second community has aligned: herding has crossed
                            between communities, i.e. contagion has happened
        The two local kinds need `block_order` and fall back to -1 without it.
        """
        if kind == "global":
            series = np.asarray(self.order_parameter) > theta
        else:
            if self.block_order is None:
                return -1
            n_above = (np.asarray(self.block_order) > theta).sum(axis=1)
            series = n_above >= (1 if kind == "first_block" else 2)
        idx = np.flatnonzero(series)
        return int(idx[0]) if idx.size else -1

    def as_dict(self) -> dict:
        return {
            "actions": self.actions,
            "order_parameter": self.order_parameter,
            "prices": self.prices,
            "returns": self.returns,
            "trades": self.trades,
            "meta": self.meta,
        }



