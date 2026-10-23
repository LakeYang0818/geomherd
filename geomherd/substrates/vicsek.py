
"""Vicsek self-propelled particles -- the out-of-domain substrate.

There are no prices here at all, which is the point: the price-graph
comparators cannot be run on this substrate, so transfer is a *capability*
claim rather than an accuracy claim.

The alignment/disorder transition in 2D at density ~1 sits near eta ~ 2.9 rad,
so ``eta_ratio = eta / (2 pi)`` spans it over roughly [0.15, 0.75].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from geomherd.substrates.base import SubstrateOutput


@dataclass
class VicsekParams:
    n_agents: int = 600
    horizon: int = 1200
    eta_ratio: float = 0.15
    speed: float = 0.15
    radius: float = 1.0
    density: float = 1.0
    n_heading_bins: int = 8
    eta_critical_ratio: float = 0.38
    seed: int = 0

    @property
    def eta(self) -> float:
        return float(self.eta_ratio * 2.0 * np.pi)

    @property
    def box(self) -> float:
        return float(np.sqrt(self.n_agents / self.density))


class VicsekSimulator:
    def __init__(self, params: VicsekParams):
        self.p = params

    def simulate(self) -> SubstrateOutput:
        p = self.p
        rng = np.random.default_rng(p.seed)
        N, T, L = p.n_agents, p.horizon, p.box
        pos = rng.uniform(0, L, size=(N, 2))
        theta = rng.uniform(-np.pi, np.pi, size=N)

        actions = np.zeros((T, N), dtype=np.int16)
        order = np.zeros(T)
        prev_bin = ((theta + np.pi) / (2 * np.pi) * p.n_heading_bins).astype(np.int16)

        for t in range(T):
            tree = cKDTree(pos, boxsize=L)
            pairs = tree.query_pairs(p.radius, output_type="ndarray")
            sx, sy = np.cos(theta), np.sin(theta)
            ax, ay = sx.copy(), sy.copy()
            if pairs.size:
                i, j = pairs[:, 0], pairs[:, 1]
                np.add.at(ax, i, sx[j]); np.add.at(ay, i, sy[j])
                np.add.at(ax, j, sx[i]); np.add.at(ay, j, sy[i])
            theta = np.arctan2(ay, ax) + p.eta * (rng.random(N) - 0.5)
            pos = (pos + p.speed * np.column_stack([np.cos(theta), np.sin(theta)])) % L

            b = (((theta + np.pi) / (2 * np.pi) * p.n_heading_bins).astype(int)
                 % p.n_heading_bins).astype(np.int16)
            # An action is a *change* of heading sector, so a static flock emits
            # no actions and cannot manufacture agreement by standing still.
            actions[t] = np.where(b != prev_bin, b + 1, 0)
            prev_bin = b
            order[t] = float(np.hypot(np.cos(theta).mean(), np.sin(theta).mean()))

        return SubstrateOutput(
            actions=actions,
            order_parameter=order,
            prices=None,
            returns=None,
            trades=None,
            meta={"substrate": "vicsek", "eta_ratio": p.eta_ratio, "eta": p.eta,
                  "seed": p.seed,
                  "supercritical": bool(p.eta_ratio < p.eta_critical_ratio)},
        )



