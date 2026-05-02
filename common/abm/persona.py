"""
common/abm/persona.py — Behavioral-finance persona taxonomy for LLM agents.

Paper 1 §2.1 LLM-agent substrate. Each persona is a behavioral profile
that gets injected as a system prompt into the LLM so that it produces
heterogeneous, behaviorally-rich trader actions. The taxonomy is drawn
from established behavioral-finance literature.

The personas here are NOT the contribution — they're substrate parameters,
analogous to the ABM's `kappa` or `max_group_size`. The contribution is
that the same Ricci-flow geometry on the agent graph works on this
substrate just as on calibrated ABMs.

Persona dimensions
------------------
Each persona is an n-tuple along these axes:

  loss_aversion        : float in [0, 1]
      How strongly the agent weights losses vs equivalent gains.
      0 = risk-neutral; 1 = strongly loss-averse (Tversky-Kahneman).
  herding_tendency     : float in [0, 1]
      How much the agent's decision is driven by what others are doing.
      0 = ignores others; 1 = pure copy-trader.
  contrarian_streak    : float in [0, 1]
      How much the agent does the opposite of recent trends.
      0 = trend-follower; 1 = pure contrarian.
  momentum_horizon     : int (steps)
      Lookback window for the agent's notion of "recent trend".
  fundamental_anchor   : float in [0, 1]
      Weight given to perceived "fundamental value" vs price momentum.
      0 = pure technical trader; 1 = pure fundamentalist.
  time_horizon         : int (steps)
      How far ahead the agent thinks (affects risk tolerance).
  risk_appetite        : float in [0, 1]
      Maximum position size willing to take.

References
----------
Tversky & Kahneman (1992) — Loss aversion in prospect theory.
Banerjee (1992) — Herding model.
De Bondt & Thaler (1985) — Contrarian strategy in markets.
Frankel & Froot (1990) — Fundamentalists vs chartists.
LeBaron (2006) — Heterogeneous-agent ABM survey.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


# =============================================================================
# Persona dataclass
# =============================================================================


@dataclass
class Persona:
    """A single LLM agent's behavioral profile.

    Each persona renders to a system-prompt fragment that biases the LLM
    toward specific decision patterns. See `to_system_prompt`.
    """

    persona_id: str
    archetype: str  # one of ARCHETYPES (loss_averse, herder, contrarian, ...)

    loss_aversion: float = 0.5
    herding_tendency: float = 0.5
    contrarian_streak: float = 0.0
    momentum_horizon: int = 20
    fundamental_anchor: float = 0.5
    time_horizon: int = 50
    risk_appetite: float = 0.5

    # Free-form tag for taxonomy clustering
    tags: List[str] = field(default_factory=list)

    def __post_init__(self):
        # Clip floats to [0, 1] for safety (LLM prompts assume in-range)
        for fld in ("loss_aversion", "herding_tendency", "contrarian_streak",
                    "fundamental_anchor", "risk_appetite"):
            v = float(getattr(self, fld))
            setattr(self, fld, max(0.0, min(1.0, v)))
        self.momentum_horizon = max(1, int(self.momentum_horizon))
        self.time_horizon = max(1, int(self.time_horizon))

    def to_system_prompt(self) -> str:
        """Render the persona to a system-prompt fragment.

        Designed to be injected at the START of a per-step user prompt.
        Keeps language plain so any LLM (Claude, GPT, etc.) can act on it.
        """
        bits: List[str] = []
        bits.append(f"You are a financial trader with persona ID '{self.persona_id}' "
                    f"of archetype '{self.archetype}'.")

        # Loss aversion
        if self.loss_aversion > 0.7:
            bits.append("You are highly loss-averse: avoid losses much more than "
                        "you seek equivalent gains. You will sell quickly when prices drop.")
        elif self.loss_aversion < 0.3:
            bits.append("You are risk-neutral: gains and losses weigh equally; you do "
                        "not flinch at drawdowns.")

        # Herding
        if self.herding_tendency > 0.7:
            bits.append("You strongly follow the crowd: when other traders are buying, "
                        "you buy; when they sell, you sell. The crowd is rarely wrong.")
        elif self.herding_tendency < 0.3:
            bits.append("You ignore what other traders do; you make decisions independently.")

        # Contrarian
        if self.contrarian_streak > 0.6:
            bits.append("You are a contrarian: when prices have run up sharply, you "
                        "lean toward selling; when they have fallen, you lean toward buying.")
        elif self.contrarian_streak < 0.2:
            bits.append("You ride trends: rising prices make you more bullish; "
                        "falling prices make you more bearish.")

        # Fundamental anchor
        if self.fundamental_anchor > 0.7:
            bits.append("You weigh perceived fundamental value heavily. Price and "
                        "value should match in the long run.")
        elif self.fundamental_anchor < 0.3:
            bits.append("You trade on price action alone; fundamental value does not "
                        "guide your decisions.")

        # Risk appetite
        if self.risk_appetite > 0.7:
            bits.append("You take large positions when conviction is high.")
        elif self.risk_appetite < 0.3:
            bits.append("You take only small positions, even when convinced.")

        # Time horizon framing
        bits.append(f"Your decision horizon is roughly {self.time_horizon} steps; "
                    f"you focus on price patterns over the last {self.momentum_horizon} steps.")

        bits.append("Always respond with exactly one of: BUY, SELL, HOLD. "
                    "Append a one-sentence rationale after a colon.")
        return " ".join(bits)

    def to_dict(self) -> Dict:
        return asdict(self)


# =============================================================================
# Taxonomy: 8 archetypes
# =============================================================================

ARCHETYPES: List[str] = [
    "loss_averse",       # Tversky-Kahneman; sells fast on drops
    "herder",            # follows the crowd
    "contrarian",        # buys on dips, sells on peaks
    "momentum",          # trend-following
    "fundamentalist",    # mean-reverts to fundamental value
    "noise_trader",      # quasi-random near-zero-information
    "informed",          # acts on hidden signal (use with caution — too smart)
    "risk_neutral",      # neutral, calm position-taker
]


_ARCHETYPE_DEFAULTS: Dict[str, Dict] = {
    "loss_averse": dict(
        loss_aversion=0.85, herding_tendency=0.4, contrarian_streak=0.1,
        momentum_horizon=10, fundamental_anchor=0.3,
        time_horizon=20, risk_appetite=0.3,
        tags=["loss_averse", "fearful"],
    ),
    "herder": dict(
        loss_aversion=0.5, herding_tendency=0.9, contrarian_streak=0.0,
        momentum_horizon=15, fundamental_anchor=0.1,
        time_horizon=30, risk_appetite=0.5,
        tags=["herder", "trend-follower"],
    ),
    "contrarian": dict(
        loss_aversion=0.4, herding_tendency=0.1, contrarian_streak=0.85,
        momentum_horizon=30, fundamental_anchor=0.5,
        time_horizon=60, risk_appetite=0.6,
        tags=["contrarian", "mean-reversion"],
    ),
    "momentum": dict(
        loss_aversion=0.4, herding_tendency=0.5, contrarian_streak=0.05,
        momentum_horizon=40, fundamental_anchor=0.1,
        time_horizon=50, risk_appetite=0.7,
        tags=["momentum", "trend-follower"],
    ),
    "fundamentalist": dict(
        loss_aversion=0.4, herding_tendency=0.1, contrarian_streak=0.5,
        momentum_horizon=10, fundamental_anchor=0.9,
        time_horizon=200, risk_appetite=0.5,
        tags=["fundamentalist", "mean-reversion"],
    ),
    "noise_trader": dict(
        loss_aversion=0.5, herding_tendency=0.3, contrarian_streak=0.3,
        momentum_horizon=5, fundamental_anchor=0.2,
        time_horizon=10, risk_appetite=0.4,
        tags=["noise"],
    ),
    "informed": dict(
        loss_aversion=0.4, herding_tendency=0.0, contrarian_streak=0.4,
        momentum_horizon=20, fundamental_anchor=0.7,
        time_horizon=100, risk_appetite=0.7,
        tags=["informed"],
    ),
    "risk_neutral": dict(
        loss_aversion=0.5, herding_tendency=0.5, contrarian_streak=0.2,
        momentum_horizon=20, fundamental_anchor=0.5,
        time_horizon=40, risk_appetite=0.5,
        tags=["risk_neutral", "balanced"],
    ),
}


def make_persona(archetype: str, persona_id: str,
                  jitter: float = 0.1,
                  rng: Optional[np.random.Generator] = None) -> Persona:
    """Construct one persona of the given archetype with light jitter.

    Jitter ensures no two personas in a run are identical (otherwise the
    LLM responds identically to identical prompts and herding becomes a
    floor not a phenomenon).
    """
    if archetype not in _ARCHETYPE_DEFAULTS:
        raise ValueError(f"Unknown archetype: {archetype}; expected one of {ARCHETYPES}")
    rng = rng or np.random.default_rng()
    defaults = dict(_ARCHETYPE_DEFAULTS[archetype])
    # Jitter the float fields ±jitter
    for fld in ("loss_aversion", "herding_tendency", "contrarian_streak",
                "fundamental_anchor", "risk_appetite"):
        defaults[fld] = float(np.clip(
            defaults[fld] + rng.normal(0, jitter), 0.0, 1.0))
    return Persona(persona_id=persona_id, archetype=archetype, **defaults)


# =============================================================================
# Population builder — one of the §4.1 sweep knobs
# =============================================================================


def build_population(
    N: int,
    archetype_weights: Optional[Dict[str, float]] = None,
    jitter: float = 0.1,
    seed: Optional[int] = None,
) -> List[Persona]:
    """Build a heterogeneous population of N personas.

    Parameters
    ----------
    N : int
        Number of agents.
    archetype_weights : dict, optional
        Mapping `archetype -> probability`. If None, uniform over the 8
        ARCHETYPES (excluding 'informed' which is too sharp for default
        uses; pass explicit weights to include it).
    jitter : float
        Per-trait Gaussian jitter for individuation.
    seed : int, optional

    Returns
    -------
    personas : list[Persona] of length N
    """
    rng = np.random.default_rng(seed)

    if archetype_weights is None:
        # Default mix excludes 'informed' (too sharp, knows hidden signal)
        archetype_weights = {
            "loss_averse": 0.20,
            "herder": 0.25,
            "contrarian": 0.15,
            "momentum": 0.15,
            "fundamentalist": 0.10,
            "noise_trader": 0.10,
            "risk_neutral": 0.05,
        }
    # Normalize weights
    total = sum(archetype_weights.values())
    weights = {k: v / total for k, v in archetype_weights.items()}
    archetypes_list = list(weights.keys())
    probs = np.array([weights[a] for a in archetypes_list], dtype=float)

    personas: List[Persona] = []
    for i in range(N):
        archetype = str(rng.choice(archetypes_list, p=probs))
        personas.append(make_persona(
            archetype=archetype,
            persona_id=f"agent_{i:04d}",
            jitter=jitter,
            rng=rng,
        ))
    return personas


# =============================================================================
# Behavioral-uniformity index — controls the §4.1 sweep
# =============================================================================


def behavioral_uniformity_to_weights(uniformity: float,
                                      dominant_archetype: str = "herder",
                                      ) -> Dict[str, float]:
    """Map a scalar `uniformity` ∈ [0, 1] to archetype weights.

    Used as the §4.1 sweep knob for the LLM-agent substrate (parallel to
    `kappa/kappa_c` for CWS and `max_group_size_multiplier` for CTZ).

      uniformity = 0   ⇒ uniform mix over all 7 archetypes (most diverse)
      uniformity = 0.5 ⇒ moderate skew toward dominant_archetype
      uniformity = 1   ⇒ entirely dominant_archetype (most uniform / most
                          herding-prone in the default 'herder' case)

    Parameters
    ----------
    uniformity : float in [0, 1]
    dominant_archetype : str
        The archetype whose proportion grows with `uniformity`. Default
        'herder' makes the sweep monotonically more herding-prone.

    Returns
    -------
    weights : dict
    """
    if dominant_archetype not in ARCHETYPES:
        raise ValueError(f"Unknown archetype: {dominant_archetype}")
    others = [a for a in ARCHETYPES if a != dominant_archetype and a != "informed"]
    base = 1.0 / len(others)
    u = float(np.clip(uniformity, 0.0, 1.0))

    # Linear interpolation: at u=0, all archetypes equal weight; at u=1,
    # 100% dominant_archetype.
    dominant_w = u + (1 - u) * (1.0 / (len(others) + 1))
    other_total = 1 - dominant_w
    other_w = other_total / len(others) if others else 0.0

    weights: Dict[str, float] = {dominant_archetype: dominant_w}
    for a in others:
        weights[a] = other_w
    return weights


# =============================================================================
# Persistence — round-trip personas to JSON for reproducibility
# =============================================================================


def save_personas(personas: Sequence[Persona], path: Path) -> None:
    """Serialize a population to JSON for replay / reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([p.to_dict() for p in personas], f, indent=2)


def load_personas(path: Path) -> List[Persona]:
    """Inverse of `save_personas`."""
    with open(path) as f:
        records = json.load(f)
    return [Persona(**r) for r in records]


# =============================================================================
# Smoke test
# =============================================================================


if __name__ == "__main__":
    print("[persona] smoke test")

    # Build a 50-agent population at uniformity=0.4
    weights = behavioral_uniformity_to_weights(0.4, dominant_archetype="herder")
    print(f"   weights at uniformity=0.4:")
    for a, w in weights.items():
        print(f"     {a:>15s}: {w:.3f}")

    population = build_population(N=50, archetype_weights=weights, seed=42)
    archetype_counts: Dict[str, int] = {}
    for p in population:
        archetype_counts[p.archetype] = archetype_counts.get(p.archetype, 0) + 1
    print(f"\n   realized N=50 archetype counts:")
    for a, c in sorted(archetype_counts.items(), key=lambda x: -x[1]):
        print(f"     {a:>15s}: {c}")

    # Print a sample system prompt
    p0 = population[0]
    print(f"\n   sample persona (#0, {p0.archetype}):")
    print(f"     loss_aversion={p0.loss_aversion:.2f}  "
          f"herding={p0.herding_tendency:.2f}  "
          f"contrarian={p0.contrarian_streak:.2f}")
    print(f"   system prompt fragment:")
    print(f"   '{p0.to_system_prompt()[:200]}...'")

    # Round-trip
    tmp = Path("/tmp/_persona_test.json")
    save_personas(population, tmp)
    reloaded = load_personas(tmp)
    assert len(reloaded) == 50
    assert reloaded[0].archetype == population[0].archetype
    print(f"\n   round-trip JSON OK ({tmp}, {len(reloaded)} personas)")

    # Sweep demo
    print("\n   uniformity sweep (dominant=herder):")
    for u in [0.0, 0.25, 0.5, 0.75, 1.0]:
        w = behavioral_uniformity_to_weights(u, "herder")
        print(f"     u={u:.2f}  herder_weight={w['herder']:.3f}")

    print("\n[persona] smoke test PASSED")
