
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

    def event_time(self, theta: float = 0.5) -> int:
        """First crossing of the order parameter; -1 when it never crosses."""
        idx = np.flatnonzero(np.asarray(self.order_parameter) > theta)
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



