"""Cividino-Westphal-Sornette continuous-spin multi-asset market.

Noise traders hold opinion vectors on the unit sphere S^{n-1} (their allocation
across n assets) and update them by Metropolis moves under

    H = -(kappa/N) sum_{i<j} sigma_i . sigma_j - sum_i h_i . sigma_i

In the mean-field limit with beta = 1 the transition sits at kappa_c = n_assets,
so ``kappa_ratio`` is literally kappa/kappa_c and ratio > 1 is supercritical.

The contagion channel is the *cautious* agent: fundamentalists rebalancing away
from an asset the noise traders have bid up push the other assets up, which
recruits noise traders there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geomherd.substrates.base import SubstrateOutput


@dataclass
class CwsParams:
    n_noise: int = 66
    n_fund: int = 6
    n_assets: int = 4
    horizon: int = 1200
    kappa_ratio: float = 1.8
    beta: float = 1.0
    proposal_scale: float = 0.08
    update_fraction: float = 0.5
    trade_threshold: float = 0.003
    field_momentum: float = 0.15
    field_fundamental: float = 0.05
    idiosyncratic: float = 0.08
    market_depth: float = 12.0
    fund_gamma: float = 0.6
    rebalance_band: float = 0.05
    action_mode: str = "position"
    seed: int = 0

    @property
    def kappa(self) -> float:
        return float(self.kappa_ratio * self.n_assets)


def _normalise(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


class CwsSimulator:
    def __init__(self, params: CwsParams):
        self.p = params

    def simulate(self) -> SubstrateOutput:
        p = self.p
        rng = np.random.default_rng(p.seed)
        N, n_a, T = p.n_noise, p.n_assets, p.horizon

        sigma = _normalise(rng.normal(size=(N, n_a)))
        prices = np.ones(n_a) * 100.0
        fundamental = prices.copy()
        target_w = np.ones(n_a) / n_a
        fund_hold = np.ones((p.n_fund, n_a)) * 100.0 / n_a

        actions = np.zeros((T, N), dtype=np.int16)
        trades = np.zeros((T, N, n_a), dtype=np.float32)
        price_path = np.zeros((T, n_a))
        returns = np.zeros((T, n_a))
        order = np.zeros(T)
        prev_ret = np.zeros(n_a)

        kappa = p.kappa
        for t in range(T):
            mbar = sigma.mean(axis=0)
            h = (p.field_momentum * prev_ret
                 + p.field_fundamental * (fundamental - prices) / prices)
            m = kappa * mbar[None, :] + h[None, :]
            m = m + p.idiosyncratic * rng.normal(size=(N, n_a))

            upd = rng.random(N) < p.update_fraction
            prop = _normalise(sigma + p.proposal_scale * rng.normal(size=(N, n_a)))
            dH = -np.einsum("ij,ij->i", m, prop - sigma)
            accept = upd & (rng.random(N) < np.exp(np.clip(-p.beta * dH, -50, 0)))

            delta = np.where(accept[:, None], prop - sigma, 0.0)
            sigma = np.where(accept[:, None], prop, sigma)

            trades[t] = delta
            if p.action_mode == "trade":
                # Direction of the largest position change.
                big = np.abs(delta).max(axis=1)
                k = np.abs(delta).argmax(axis=1)
                act = np.where(big > p.trade_threshold,
                               np.sign(delta[np.arange(N), k]) * (k + 1), 0)
            else:
                # The agent's *position decision*: which asset it is dominantly
                # long or short. Trade-derived actions go silent exactly when the
                # population orders -- an aligned agent has nothing left to trade
                # -- so the herding signal would vanish at the moment of interest.
                # A holdings-style encoding is also what disclosure data reveals.
                k = np.abs(sigma).argmax(axis=1)
                act = np.sign(sigma[np.arange(N), k]) * (k + 1)
            actions[t] = act.astype(np.int16)

            demand = delta.sum(axis=0)

            # Fundamentalists: value tilt plus band rebalancing, the channel that
            # turns one asset's bubble into pressure on the others.
            if p.n_fund > 0:
                mis = (fundamental - prices) / prices
                fq = p.fund_gamma * mis
                wealth = fund_hold.sum(axis=1, keepdims=True)
                wealth[wealth == 0] = 1.0
                w = fund_hold / wealth
                dev = w - target_w[None, :]
                reb = np.where(np.abs(dev) > p.rebalance_band, -dev, 0.0)
                fq_tot = (fq[None, :] + reb).sum(axis=0)
                fund_hold = np.clip(fund_hold * (1.0 + 0.01 * (fq[None, :] + reb)), 0.0, None)
                demand = demand + fq_tot

            r = demand / (p.market_depth * max(N, 1) / N * N / N + 1e-12) / p.market_depth
            r = np.clip(r, -0.25, 0.25)
            prices = prices * np.exp(r)
            fundamental = fundamental * np.exp(0.0005 * rng.normal(size=n_a))

            price_path[t] = prices
            returns[t] = r
            prev_ret = r
            order[t] = float(np.linalg.norm(sigma.mean(axis=0)))

        return SubstrateOutput(
            actions=actions,
            order_parameter=order,
            prices=price_path,
            returns=returns,
            trades=trades,
            meta={"substrate": "cws", "kappa_ratio": p.kappa_ratio,
                  "kappa": kappa, "kappa_c": float(n_a), "seed": p.seed,
                  "supercritical": bool(p.kappa_ratio > 1.0)},
        )

