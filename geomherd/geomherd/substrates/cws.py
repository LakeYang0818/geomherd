
"""Cividino-Westphal-Sornette continuous-spin multi-asset market.

Noise traders hold opinion vectors on the unit sphere S^{n-1} (their allocation
across n assets) and update them by Metropolis moves under

    H = -(kappa/N) sum_{i<j} sigma_i . sigma_j - sum_i h_i . sigma_i

In the mean-field limit with beta = 1 the transition sits at kappa_c = n_assets,
so ``kappa_ratio`` is literally kappa/kappa_c and ratio > 1 is supercritical.

The contagion channel is the *cautious* agent: fundamentalists rebalancing away
from an asset the noise traders have bid up push the other assets up, which
recruits noise traders there.

**`topology`, added in WO-8, and why it is the load-bearing parameter.**
The original model couples every noise trader to the population mean and to
nothing else, so the agents are *exchangeable*: conditional on the common field
path their action processes are i.i.d. across agents. The action-agreement graph
built on top is then conditionally Erdos-Renyi, every graph functional is a
monotone reparametrisation of edge density, and Ollivier-Ricci curvature cannot
carry information that density does not -- which is exactly what WO-4 through
WO-7 measured and could not explain.

`topology` gives the population a coupling network, so the field an agent sees
is its neighbours' mean rather than everyone's. That breaks exchangeability and
is the only way the geometry question becomes answerable on this substrate.

    meanfield  the original model, bit-for-bit. The DEFAULT, so no existing
               config changes behaviour and no cache key moves.
    block      stochastic block model, `n_blocks` groups, `p_in` within and
               `p_out` between. Modularity is (p_in - p_out) / (p_in + p_out).
    ring       ring lattice, each agent coupled to its `ring_k` nearest.
    ws         Watts-Strogatz: the ring with `ws_rewire` of edges rewired.

Two things to hold on to when sweeping it. The coupling network is drawn from
its OWN generator (`topology_seed`), never from the simulation stream, so a
mean-field run is unchanged down to the last bit -- `tests/unit/test_cws_topology.py`
asserts that. And the order parameter stays GLOBAL alignment, so "the event"
means the same thing at every topology; push `p_out` too low and the blocks
decouple, global alignment stops happening and the eligible set collapses. Watch
`n_eligible` in the runway grid, not just modularity.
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
    #: "meanfield" (default, unchanged) | "block" | "ring" | "ws"
    topology: str = "meanfield"
    n_blocks: int = 4
    p_in: float = 0.25
    p_out: float = 0.02
    ring_k: int = 8
    ws_rewire: float = 0.10
    #: Drawn from its own generator so the simulation stream is untouched.
    topology_seed: int | None = None
    #: [rb2] Heterogeneous, seeded modular market. All off by default, and none
    #: of them consumes the simulation stream, so every existing run is unchanged.
    #: block_kappa   per-block multiplier on kappa (susceptibility differs by community)
    #: seed_block    the community that receives private information
    #: seed_asset / seed_strength / seed_time
    #:               that information: a constant field toward one asset, from seed_time on
    block_kappa: tuple | None = None
    #: [rb2] Direct imitation: each step an agent copies a random neighbour's
    #: position with this probability (moving `imitation_weight` of the way).
    #: CWS's Metropolis dynamics make individual moves almost pure thermal noise,
    #: so who-copies-whom is nearly invisible in behaviour; this is the channel
    #: the clique/bridge reading of herding assumes. 0 = off, stream untouched.
    imitation_rate: float = 0.0
    imitation_weight: float = 1.0
    seed_block: int | None = None
    seed_asset: int = 0
    seed_strength: float = 0.0
    seed_time: int = 0

    @property
    def kappa(self) -> float:
        return float(self.kappa_ratio * self.n_assets)

    @property
    def planted_modularity(self) -> float:
        """(p_in - p_out) / (p_in + p_out); 0.0 for any non-block topology."""
        if self.topology != "block":
            return 0.0
        tot = float(self.p_in + self.p_out)
        return float((self.p_in - self.p_out) / tot) if tot > 0 else 0.0


def _normalise(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def block_labels(p: CwsParams) -> np.ndarray:
    """Community of each noise trader (interleaved; all zeros off the block topology)."""
    if p.topology != "block":
        return np.zeros(int(p.n_noise), dtype=int)
    return np.arange(int(p.n_noise)) % max(1, int(p.n_blocks))


def coupling_matrix(p: CwsParams) -> np.ndarray | None:
    """Row-stochastic coupling, or None for mean field.

    None rather than a matrix of 1/N on purpose: the mean-field branch keeps
    using `sigma.mean(axis=0)`, so the default path is not merely equivalent to
    the original but identical, summation order included.

    Isolated agents are given a self-loop rather than a zero row, so a sparse
    draw degrades to "this agent hears only itself" instead of silently
    dropping the herding term.
    """
    if p.topology == "meanfield":
        return None
    N = int(p.n_noise)
    rng = np.random.default_rng(p.topology_seed if p.topology_seed is not None
                                else p.seed + 10_007)
    A = np.zeros((N, N), dtype=np.float64)
    if p.topology == "block":
        blocks = np.arange(N) % max(1, int(p.n_blocks))
        same = blocks[:, None] == blocks[None, :]
        draw = rng.random((N, N))
        draw = np.triu(draw, 1)
        draw = draw + draw.T
        A = ((same & (draw < p.p_in)) | (~same & (draw < p.p_out))).astype(float)
    elif p.topology in ("ring", "ws"):
        k = max(1, int(p.ring_k) // 2)
        for d in range(1, k + 1):
            i = np.arange(N)
            A[i, (i + d) % N] = 1.0
            A[(i + d) % N, i] = 1.0
        if p.topology == "ws" and p.ws_rewire > 0:
            iu = np.triu_indices(N, 1)
            edges = [(int(a), int(b)) for a, b in zip(*iu) if A[a, b] > 0]
            for a, b in edges:
                if rng.random() < p.ws_rewire:
                    c = int(rng.integers(N))
                    if c != a and A[a, c] == 0:
                        A[a, b] = A[b, a] = 0.0
                        A[a, c] = A[c, a] = 1.0
    else:
        raise ValueError(f"unknown topology {p.topology!r}")
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    iso = deg == 0
    if iso.any():
        A[iso, np.flatnonzero(iso)] = 1.0
        deg = A.sum(axis=1)
    return A / deg[:, None]


class CwsSimulator:
    def __init__(self, params: CwsParams):
        self.p = params

    def simulate(self) -> SubstrateOutput:
        p = self.p
        rng = np.random.default_rng(p.seed)
        N, n_a, T = p.n_noise, p.n_assets, p.horizon

        # Built from its own generator before the simulation stream opens, so
        # the mean-field default consumes exactly the draws it always did.
        A_soc = coupling_matrix(p)
        blocks = block_labels(p)
        n_b = int(blocks.max()) + 1
        kvec = None
        if A_soc is not None and p.block_kappa is not None:
            mult = np.asarray(p.block_kappa, dtype=float)
            if mult.size != n_b:
                raise ValueError(f"block_kappa has {mult.size} entries for {n_b} blocks")
            kvec = (p.kappa * mult[blocks])[:, None]
        seeded = (blocks == p.seed_block) if p.seed_block is not None else None
        block_order = np.zeros((T, n_b))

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
            if A_soc is None:
                m = kappa * mbar[None, :] + h[None, :]
            else:
                # Each agent sees its neighbours' mean, not everyone's. This is
                # the single line that makes the population non-exchangeable and
                # therefore the only line that gives the agreement graph any
                # structure for curvature to measure.
                m = (kappa if kvec is None else kvec) * (A_soc @ sigma) + h[None, :]
            if seeded is not None and t >= p.seed_time and p.seed_strength != 0.0:
                # Private information reaches one community only: the origin of
                # an information cascade, which must cross bridges to spread.
                m[seeded, p.seed_asset] += p.seed_strength
            m = m + p.idiosyncratic * rng.normal(size=(N, n_a))

            upd = rng.random(N) < p.update_fraction
            prop = _normalise(sigma + p.proposal_scale * rng.normal(size=(N, n_a)))
            dH = -np.einsum("ij,ij->i", m, prop - sigma)
            accept = upd & (rng.random(N) < np.exp(np.clip(-p.beta * dH, -50, 0)))

            new_sigma = np.where(accept[:, None], prop, sigma)
            if p.imitation_rate > 0.0:
                # Copy a specific other agent: a neighbour on the coupling
                # network, or anyone in mean field (a voter-model move).
                copy = rng.random(N) < p.imitation_rate
                if copy.any():
                    idx = np.flatnonzero(copy)
                    if A_soc is None:
                        src = (idx + rng.integers(1, N, size=idx.size)) % N
                    else:
                        cum = np.cumsum(A_soc[idx], axis=1)
                        u = rng.random(idx.size)[:, None]
                        src = (cum < u).sum(axis=1)
                    new_sigma[idx] = _normalise(new_sigma[idx] + p.imitation_weight
                                                * (sigma[src] - new_sigma[idx]))
            delta = new_sigma - sigma
            sigma = new_sigma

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
            for b in range(n_b):
                block_order[t, b] = float(np.linalg.norm(sigma[blocks == b].mean(axis=0)))

        return SubstrateOutput(
            actions=actions,
            order_parameter=order,
            prices=price_path,
            returns=returns,
            trades=trades,
            block_order=block_order if A_soc is not None else None,
            agent_block=blocks if A_soc is not None else None,
            coupling=((A_soc > 0) & ~np.eye(N, dtype=bool)).astype(np.int8)
                     if A_soc is not None else None,
            meta={"substrate": "cws", "kappa_ratio": p.kappa_ratio,
                  "kappa": kappa, "kappa_c": float(n_a), "seed": p.seed,
                  "supercritical": bool(p.kappa_ratio > 1.0),
                  "topology": p.topology,
                  "planted_modularity": p.planted_modularity,
                  "mean_coupling_degree": (float((A_soc > 0).sum(axis=1).mean())
                                           if A_soc is not None else float(N - 1))},
        )


