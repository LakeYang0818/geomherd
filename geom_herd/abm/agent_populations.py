"""
agent_populations.py
====================

Heterogeneous agent populations for the agent-saturated-market framing.

The existing ABM modules (`chen_abm.py`, `on_vector_abm.py`, `cont_bouchaud.py`)
are each homogeneous — every participant in a simulation obeys the same
update rule. The thesis of the new framing ("what happens when the secondary
market fills up with AI trading agents?") lives at the boundary: mixtures of

    - HUMAN-LIKE traders (Chen-style leverage effect, idiosyncratic noise),
    - ALGO agents (mean-reverting / momentum, low behavioral entropy),
    - LLM-STYLE agents (broadly similar prompts + tools => strong shared
      substrate => strong coupling),

at controlled saturation fractions. This module is a thin orchestration
layer: it does NOT reinvent the per-agent dynamics — it composes the
existing ABMs and exposes a single knob, `agent_fraction`, alongside
the existing `coupling`/`kappa` knob.

It is designed to be the data source of `experiments/03_agent_saturation_sweep.py`
once B0 goes deeper than "just vary kappa".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


# ---------------------------------------------------------------------------
# Population specification
# ---------------------------------------------------------------------------


@dataclass
class AgentType:
    """A single homogeneous sub-population in the market.

    Attributes
    ----------
    name            : string tag (e.g. 'human', 'algo', 'llm').
    count           : number of agents of this type.
    coupling_scale  : multiplier applied to the global coupling kappa for
                      this sub-population. LLM-style agents typically use
                      coupling_scale > 1 (shared substrate => stronger
                      coupling); human traders typically 1.0; noise traders
                      < 1.0.
    noise_scale     : multiplier on idiosyncratic noise. High for humans,
                      low for algo / LLM agents (tighter distribution of
                      actions).
    """

    name: str
    count: int
    coupling_scale: float = 1.0
    noise_scale: float = 1.0


@dataclass
class MarketPopulation:
    """A mixture of agent types with explicit saturation bookkeeping.

    `saturation_level` s = kappa / kappa_c is the headline knob of the
    paper. `agent_fraction` is the alternative/complementary knob: the
    share of the population made up of algo + llm agents (ie. non-human
    agents).
    """

    agent_types: List[AgentType]
    kappa: float
    kappa_c: float
    seed: int = 0

    # filled in automatically
    n_total: int = field(init=False)
    agent_fraction: float = field(init=False)
    saturation_level: float = field(init=False)

    def __post_init__(self) -> None:
        self.n_total = int(sum(a.count for a in self.agent_types))
        non_human = sum(a.count for a in self.agent_types if a.name != "human")
        self.agent_fraction = non_human / max(self.n_total, 1)
        self.saturation_level = self.kappa / max(self.kappa_c, 1e-12)

    # ------------------------------------------------------------------
    # constructors for the two knobs most-used in experiments
    # ------------------------------------------------------------------
    @classmethod
    def from_saturation(
        cls,
        *,
        n_assets: int,
        saturation_level: float,
        human_frac: float = 0.5,
        algo_frac: float = 0.25,
        llm_frac: float = 0.25,
        seed: int = 0,
    ) -> "MarketPopulation":
        """Build a population at a specified saturation level `s = kappa/kappa_c`.

        Composition is a convex combination of (human, algo, llm). Here
        ``n_assets`` is both the O(n) spin dimension / critical ``kappa_c``
        (mean-field) and the total number of noise traders partitioned
        across types — the small-market setting used in headline sweeps.
        """
        assert abs(human_frac + algo_frac + llm_frac - 1.0) < 1e-6, "fractions must sum to 1"
        assert saturation_level > 0

        kappa_c = float(n_assets)
        kappa = saturation_level * kappa_c

        counts = _split_integer(n_assets, [human_frac, algo_frac, llm_frac])
        types = [
            AgentType("human", counts[0], coupling_scale=1.00, noise_scale=1.00),
            AgentType("algo", counts[1], coupling_scale=0.85, noise_scale=0.50),
            AgentType("llm", counts[2], coupling_scale=1.30, noise_scale=0.30),
        ]
        return cls(agent_types=types, kappa=kappa, kappa_c=kappa_c, seed=seed)

    @classmethod
    def from_agent_fraction(
        cls,
        *,
        n_assets: int,
        agent_fraction: float,
        saturation_level: float = 1.0,
        algo_llm_split: float = 0.5,
        seed: int = 0,
    ) -> "MarketPopulation":
        """Build a population with a specified *non-human* fraction.

        As agent_fraction -> 1.0 the market becomes fully agent-saturated.
        """
        assert 0.0 <= agent_fraction <= 1.0
        human = 1.0 - agent_fraction
        algo = agent_fraction * algo_llm_split
        llm = agent_fraction * (1.0 - algo_llm_split)
        return cls.from_saturation(
            n_assets=n_assets,
            saturation_level=saturation_level,
            human_frac=human,
            algo_frac=algo,
            llm_frac=llm,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # summary for logging
    # ------------------------------------------------------------------
    def describe(self) -> Dict[str, float]:
        return {
            "n_total": self.n_total,
            "kappa": self.kappa,
            "kappa_c": self.kappa_c,
            "saturation_level": self.saturation_level,
            "agent_fraction": self.agent_fraction,
            **{f"count_{a.name}": a.count for a in self.agent_types},
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _split_integer(n: int, fracs: List[float]) -> List[int]:
    """Split integer n across buckets according to fractions that sum to 1.

    Uses largest-remainder so the result sums to exactly n.
    """
    raw = [n * f for f in fracs]
    floors = [int(np.floor(r)) for r in raw]
    remainder = n - sum(floors)
    rema_rank = np.argsort([-(r - int(np.floor(r))) for r in raw])
    for i in range(remainder):
        floors[rema_rank[i]] += 1
    return floors


# ---------------------------------------------------------------------------
# dispatcher — plugs into existing ABMs
# ---------------------------------------------------------------------------


class HeterogeneousABM:
    """Thin dispatcher: simulates a MarketPopulation on the existing O(n)
    vector ABM by weighting per-trader coupling and noise.

    The heavy lifting stays in `on_vector_abm.py`. If future work wants
    type-specific update rules (e.g. LLM agents choosing actions via an
    actual language-model policy), subclass or swap here.
    """

    def __init__(self, population: MarketPopulation) -> None:
        self.population = population

    def simulate(self, n_steps: int) -> np.ndarray:
        from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams

        pop = self.population
        coupling_scales = np.concatenate(
            [np.full(a.count, a.coupling_scale, dtype=float) for a in pop.agent_types]
        )
        noise_scales = np.concatenate(
            [np.full(a.count, a.noise_scale, dtype=float) for a in pop.agent_types]
        )
        n_spin = int(round(pop.kappa_c))
        params = OnVectorABMParams(
            N_noise=pop.n_total,
            N_fund=max(1, pop.n_total // 10),
            n_assets=n_spin,
            T=n_steps,
            kappa=pop.kappa,
            kappa_dynamic=False,
            seed=pop.seed,
            coupling_scales=coupling_scales,
            noise_scales=noise_scales,
            n_metropolis_steps=3,
        )
        abm = OnVectorABM(params)
        out = abm.simulate()
        return np.asarray(out["returns"], dtype=float)


