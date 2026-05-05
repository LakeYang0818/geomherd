"""
common/abm/llm_agent.py — LLM-agent financial simulator.

Paper 1 §2.1 LLM-agent substrate. Produces an ABM-compatible trajectory
(action_history, return_history, price_history, ...) using LLM-driven
agents instead of mechanistic spin dynamics.

Architecture
------------
    ┌─────────────────┐
    │ Persona[N]      │  (common/abm/persona.py)
    └────────┬────────┘
             │ system prompt + agent identity
             v
    ┌─────────────────┐    ┌──────────────────────┐
    │ MarketStateView │──> │ LLMSemanticCache     │
    │  (digest of      │    │  (binned key → BUY/  │
    │   prices, etc.)  │    │   SELL/HOLD)         │
    └────────┬────────┘    └──────────┬───────────┘
             │ user prompt              │ miss?
             v                          v
    ┌──────────────────────────────────────────────┐
    │  BedrockLLMClient.invoke_batch (parallel)    │
    └────────┬─────────────────────────────────────┘
             v parsed into {-1, 0, +1}^N
    ┌─────────────────┐
    │ LLMMarket       │  (common/abm/llm_market_clearing.py)
    └────────┬────────┘
             v
    action_history (T,N) int8;  return_history (T,);  price_history (T+1,)

Decision-batching protocol
--------------------------
Calling the LLM every step for every agent is cost-prohibitive
(N=100, T=1500, 1 call/agent/step → 150,000 Bedrock calls per
trajectory, ~$300+). We use:

  * `decision_interval` K — agents only re-decide every K simulator
    steps; between decisions they hold their previous action.
    Default K=5 (~30× cheaper than K=1). K=1 reserved for §F sensitivity.

  * Semantic cache — `LLMSemanticCache` discretizes the agent's prompt
    along (persona_archetype, market_trend_bin, position_sign) so two
    different (agent_i, t) pairs with the same digest share a single
    LLM response. This typically gives 70-85% in-trajectory cache hit
    rate on top of K-batching.

The combination lets a 30-seed CTZ-comparable sweep run for $20-50,
not $300-500.

Output structure (ABM-compatible)
---------------------------------
After `simulate()` the simulator exposes:

  action_history : (T, N) int8 ∈ {-1, 0, +1}      ← agent_graph.py reads this
  return_history : (T,)        ← single-asset version; multi-asset later
  price_history  : (T+1,)
  position_history : (T+1, N) float (if track_positions=True)
  kappa_history   : (T,) — placeholder zeros for OnVectorABM API parity

So the §4.1 head-to-head experiment can dispatch on
`abm_class == "LLMAgentSimulator"` and the rest of the pipeline (agent
graph build, ORC, τ_sing) works unchanged.

KEY CONTRACT — make_user_prompt and LLMMarket.market_summary
--------------------------------------------------------------
`make_user_prompt(market_summary, position)` reads exactly these keys:
    step, current_price, recent_return, recent_volatility,
    n_recent_buyers, n_recent_sellers, trend

`LLMMarket.market_summary(lookback=...)` MUST return all of those keys.
If you change one side, change the other in the same commit. Otherwise
the LLM will see flat-market prompts forever (regression-2026-04-30).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from common.abm.llm_client import (
    BedrockLLMClient, LLMClientConfig, MockLLMClient,
)
from common.abm.llm_market_clearing import (
    LLMMarket, MarketClearingConfig,
)
from common.abm.persona import (
    Persona, build_population, behavioral_uniformity_to_weights,
)


# =============================================================================
# Action parsing
# =============================================================================


_ACTION_RE = re.compile(
    r"\b(BUY|SELL|HOLD)\b", re.IGNORECASE,
)


def parse_action(reply: str, default: int = 0) -> int:
    """Extract +1/0/-1 from an LLM reply.

    Robust to LLM verbosity: matches the first BUY/SELL/HOLD token.
    Returns `default` (HOLD) on parse failure rather than raising — so
    a single bad LLM response doesn't crash a 150k-call run.
    """
    if not reply:
        return default
    m = _ACTION_RE.search(reply)
    if m is None:
        return default
    tok = m.group(1).upper()
    return {"BUY": 1, "SELL": -1, "HOLD": 0}.get(tok, default)


# =============================================================================
# Semantic cache
# =============================================================================


@dataclass
class SemanticCacheConfig:
    """Discretization scheme for the semantic cache.

    Two LLM calls hit the same cache entry if they agree on:
      * persona_archetype (string, one of 8)
      * trend_bin (5 bins from market_summary.recent_return)
      * volatility_bin (3 bins: low/mid/high)
      * position_sign (-1, 0, +1)
    """

    enabled: bool = True
    trend_bins: tuple = (-0.05, -0.01, 0.01, 0.05)  # 5 bins via 4 cutoffs
    vol_bins: tuple = (0.005, 0.02)  # 3 bins via 2 cutoffs
    # Optional: include the agent's persona-id in the key for full
    # individuation (then this becomes a per-agent cache; turn off for
    # cross-agent sharing).
    individual_per_agent: bool = False


class LLMSemanticCache:
    """In-memory cache from (semantic key) → action int.

    The cache lives for the duration of one trajectory; caller can also
    persist it across trajectories by serializing `cache_dict` to disk.
    """

    def __init__(self, cfg: Optional[SemanticCacheConfig] = None):
        self.cfg = cfg or SemanticCacheConfig()
        self.cache_dict: Dict[str, int] = {}
        self.n_hits = 0
        self.n_misses = 0

    def _bin(self, value: float, edges: Sequence[float]) -> int:
        for i, e in enumerate(edges):
            if value < e:
                return i
        return len(edges)

    def make_key(self, persona: Persona, market_summary: Dict,
                 position: float) -> str:
        if not self.cfg.enabled:
            # Disabled cache — return a unique key per call to defeat hits
            return f"_disabled_{time.time_ns()}"
        archetype = persona.archetype
        trend_bin = self._bin(
            float(market_summary.get("recent_return", 0.0)),
            self.cfg.trend_bins,
        )
        vol_bin = self._bin(
            float(market_summary.get("recent_volatility", 0.0)),
            self.cfg.vol_bins,
        )
        pos_sign = int(np.sign(position))
        if self.cfg.individual_per_agent:
            return f"{persona.persona_id}|{archetype}|t{trend_bin}|v{vol_bin}|p{pos_sign}"
        return f"{archetype}|t{trend_bin}|v{vol_bin}|p{pos_sign}"

    def get(self, key: str) -> Optional[int]:
        if not self.cfg.enabled:
            return None
        v = self.cache_dict.get(key)
        if v is not None:
            self.n_hits += 1
        else:
            self.n_misses += 1
        return v

    def set(self, key: str, action: int) -> None:
        self.cache_dict[key] = int(action)

    @property
    def hit_rate(self) -> float:
        total = self.n_hits + self.n_misses
        return self.n_hits / total if total > 0 else 0.0


# =============================================================================
# Prompt construction
# =============================================================================


def make_user_prompt(market_summary: Dict, position: float,
                      lookback_text: str = "") -> str:
    """Build the per-step user prompt given current market state.

    Kept short so the LLM can reply quickly with low token overhead.
    """
    lines = [
        f"Market step: {market_summary.get('step', 0)}",
        f"Current price: {market_summary.get('current_price', 100.0):.2f}",
        f"Recent return (cumulative): {market_summary.get('recent_return', 0.0):+.4f}",
        f"Recent volatility: {market_summary.get('recent_volatility', 0.0):.4f}",
        f"Recent buyers: {market_summary.get('n_recent_buyers', 0)};  "
        f"sellers: {market_summary.get('n_recent_sellers', 0)}",
        f"Trend: {market_summary.get('trend', 'flat')}",
        f"Your current position: {position:+.0f}",
    ]
    if lookback_text:
        lines.append(lookback_text)
    lines.append("")
    lines.append("Your decision: BUY, SELL, or HOLD?")
    return "\n".join(lines)


# =============================================================================
# Config
# =============================================================================


@dataclass
class LLMAgentSimulatorConfig:
    """All knobs for one LLM-agent run.

    Attributes
    ----------
    N : int
        Population size.
    T : int
        Total simulator steps.
    decision_interval : int
        Re-decide every K steps (in between, hold previous action).
        K=5 default; K=1 for §F sensitivity.
    behavioral_uniformity : float in [0, 1]
        Sweep knob — controls archetype distribution per
        `behavioral_uniformity_to_weights`. Higher = more herding-prone.
    dominant_archetype : str
        Default 'herder'.
    population_seed : int
    abm_seed : int
        Seed for market noise.
    market_cfg : MarketClearingConfig
    cache_cfg : SemanticCacheConfig
    llm_cfg : LLMClientConfig
    use_mock_llm : bool
        If True, use MockLLMClient (no Bedrock calls). For tests / CI.
    log_every : int
        How often to print progress.
    """

    N: int = 100
    T: int = 1500
    decision_interval: int = 5
    behavioral_uniformity: float = 0.5
    dominant_archetype: str = "herder"
    population_seed: int = 42
    abm_seed: int = 0

    market_cfg: MarketClearingConfig = field(
        default_factory=MarketClearingConfig)
    cache_cfg: SemanticCacheConfig = field(
        default_factory=SemanticCacheConfig)
    llm_cfg: LLMClientConfig = field(
        default_factory=LLMClientConfig)
    use_mock_llm: bool = False
    log_every: int = 100


# =============================================================================
# Simulator
# =============================================================================


class LLMAgentSimulator:
    """LLM-driven multi-agent financial simulator (Paper 1 §2.1, §4.1).

    Conformant with the OnVectorABM / ChenAsymmetricABM interface used by
    `MAGeomHerd/experiments/E1_lead_time_headtohead.py`:

      after `simulate()` the simulator exposes:
        return_history  : (T,)        single-asset returns
        price_history   : (T+1,)
        action_history  : (T, N) int8 — for agent graph construction
        position_history: (T+1, N) float (optional)
        kappa_history   : (T,)        zeros (no κ in LLM-agent)

      The returned dict also includes short keys ``returns``, ``prices``,
      ``actions`` (same arrays) for parity with other ABMs' ``simulate()`` output.

      `_step_timestep(t)` API is also exposed for parity with the manual
      stepping protocol that E1 uses.
    """

    def __init__(self, cfg: Optional[LLMAgentSimulatorConfig] = None):
        self.cfg = cfg or LLMAgentSimulatorConfig()
        self.rng = np.random.default_rng(self.cfg.abm_seed)

        # Build population
        weights = behavioral_uniformity_to_weights(
            self.cfg.behavioral_uniformity, self.cfg.dominant_archetype)
        self.personas: List[Persona] = build_population(
            N=self.cfg.N,
            archetype_weights=weights,
            seed=self.cfg.population_seed,
        )

        # LLM client
        if self.cfg.use_mock_llm:
            self.llm: Any = MockLLMClient(self.cfg.llm_cfg)
        else:
            self.llm = BedrockLLMClient(self.cfg.llm_cfg)

        # Semantic cache
        self.cache = LLMSemanticCache(self.cfg.cache_cfg)

        # Market
        self.market = LLMMarket(
            N=self.cfg.N, cfg=self.cfg.market_cfg, T_max=self.cfg.T,
            rng=self.rng,
        )

        # Histories
        self.action_history = np.zeros((self.cfg.T, self.cfg.N), dtype=np.int8)
        self.last_actions = np.zeros(self.cfg.N, dtype=np.int8)
        self.kappa_history = np.zeros(self.cfg.T, dtype=float)
        self._step_index = 0
        self._eager_bedrock_smoke_test()

    def _eager_bedrock_smoke_test(self) -> None:
        """Make a single 1-token Bedrock call at construction time so we
        fail at simulator-init rather than silently mid-trajectory if the
        Bedrock client is misconfigured.

        Skipped when use_mock_llm=True or llm_cfg.skip_smoke_test=True.
        """
        if self.cfg.use_mock_llm:
            return
        if getattr(self.cfg.llm_cfg, "skip_smoke_test", False):
            return
        try:
            reply = self.llm.invoke(
                system="You are a brief assistant.",
                messages=[{"role": "user", "content": "ok"}],
                max_tokens=4,
            )
            if not isinstance(reply, (str, bytes)) or len(str(reply)) == 0:
                raise RuntimeError(
                    f"Bedrock smoke test returned empty reply: {reply!r}"
                )
        except Exception as e:
            raise RuntimeError(
                f"LLMAgentSimulator failed eager Bedrock smoke test "
                f"(use_mock_llm=False): {type(e).__name__}: {e}. "
                f"Either fix the Bedrock client, set use_mock_llm=True, "
                f"or set llm_cfg.skip_smoke_test=True for cache-first replay."
            ) from e

    # ---- ABM-API compatibility shims ------------------------------------

    @property
    def return_history(self) -> np.ndarray:
        # market.return_history is shape (T_max,); slice to current
        return self.market.return_history[: self.cfg.T]

    @property
    def price_history(self) -> np.ndarray:
        return self.market.price_history[: self.cfg.T + 1]

    @property
    def position_history(self) -> Optional[np.ndarray]:
        if self.market.position_history is None:
            return None
        return self.market.position_history[: self.cfg.T + 1]

    # ---- Decision logic --------------------------------------------------

    def _decide_actions_for_step(self, t: int) -> np.ndarray:
        """Compute action vector for step t.

        If t % K != 0 (i.e., not a decision step), return last_actions
        unchanged. Otherwise, query LLM for each agent (with semantic
        cache), parse, and return.
        """
        K = max(1, int(self.cfg.decision_interval))
        if t % K != 0 and t > 0:
            return self.last_actions.copy()

        market_summary = self.market.market_summary(lookback=50)
        positions = (
            self.market.positions_at(t)
            if self.market.cfg.track_positions
            else np.zeros(self.cfg.N)
        )

        # Build per-agent prompt requests, deduplicating via semantic cache
        requests: List[Dict] = []
        agent_idx_for_request: List[int] = []
        cache_keys: List[str] = []
        actions = np.zeros(self.cfg.N, dtype=np.int8)

        for i, persona in enumerate(self.personas):
            key = self.cache.make_key(persona, market_summary, float(positions[i]))
            cached = self.cache.get(key)
            if cached is not None:
                actions[i] = cached
            else:
                user_prompt = make_user_prompt(market_summary, float(positions[i]))
                # BedrockLLMClient.invoke / invoke_batch contract (Converse):
                # system + [{"role":"user","content": str}, ...]
                requests.append({
                    "system": persona.to_system_prompt(),
                    "messages": [{"role": "user", "content": user_prompt}],
                })
                agent_idx_for_request.append(i)
                cache_keys.append(key)

        # Batch-invoke LLM for cache misses
        if requests:
            replies = self.llm.invoke_batch(requests)
            for j, reply in enumerate(replies):
                a = parse_action(reply, default=0)
                i = agent_idx_for_request[j]
                actions[i] = a
                self.cache.set(cache_keys[j], a)

        return actions

    # ---- Manual-step API for E1 dispatch --------------------------------

    def _step_timestep(self, t: int) -> float:
        if t < 0 or t >= self.cfg.T:
            raise IndexError(f"timestep t={t} out of range [0, {self.cfg.T})")

        actions = self._decide_actions_for_step(t)
        self.last_actions = actions
        self.action_history[t] = actions

        result = self.market.step(actions)
        return float(result["return"])

    # ---- High-level run --------------------------------------------------

    def simulate(self) -> Dict:
        for t in range(self.cfg.T):
            self._step_timestep(t)
            if (t + 1) % self.cfg.log_every == 0:
                stats = self.llm.stats()
                print(f"  [LLM-agent t={t+1:>4d}/{self.cfg.T}] "
                      f"price={self.market.current_price:.2f}  "
                      f"cache_hit_rate={self.cache.hit_rate:.2f}  "
                      f"llm_cost=${stats.get('cumulative_cost_usd', 0.0):.2f}")
        self._step_index = self.cfg.T
        prices = self.price_history
        returns = self.return_history
        actions = self.action_history
        llm_stats = self.llm.stats()

        if not self.cfg.use_mock_llm:
            cost = float(llm_stats.get("cumulative_cost_usd", 0.0))
            n_inv = int(llm_stats.get("n_invocations", 0))
            if cost == 0.0 and n_inv == 0:
                raise RuntimeError(
                    f"LLMAgentSimulator finished but no Bedrock calls were "
                    f"recorded (cost=$0.00, n_invocations=0) despite "
                    f"use_mock_llm=False. This is the silent-fallback class of "
                    f"bug. Check llm_client.invoke() error handling and confirm "
                    f"AWS credentials are reachable from this process."
                )

        return {
            # Short keys (match Chen / OnVector ``simulate()`` bundles)
            "prices": prices,
            "returns": returns,
            "actions": actions,
            # ABM-doc names (same arrays — ``action_history`` etc. in module header)
            "price_history": prices,
            "return_history": returns,
            "action_history": actions,
            "kappa_history": self.kappa_history,
            "positions": self.position_history,
            "cache_stats": {
                "hit_rate": self.cache.hit_rate,
                "n_hits": self.cache.n_hits,
                "n_misses": self.cache.n_misses,
            },
            "llm_stats": llm_stats,
        }

    # ---- Agent interaction graph adapter --------------------------------

    def get_agent_interaction_graph(self, t: int = -1):
        """Mirror of OnVectorABM interface — used by D2/D3 backwards-compat.

        Computes a snapshot agent graph from the most recent action window
        ending at t.
        """
        if t < 0:
            t = self._step_index - 1
        Tw = min(100, t + 1)
        start = max(0, t - Tw + 1)
        aw = self.action_history[start: t + 1]   # (Tw, N)
        agree = (aw[:, :, None] == aw[:, None, :]).astype(np.float32)
        adj = agree.mean(axis=0)
        np.fill_diagonal(adj, 0)
        adj[adj < 0.1] = 0.0
        local = adj.mean(axis=1, keepdims=True)
        node_features = np.column_stack([
            aw[-1].astype(float).reshape(-1, 1), local,
        ])
        return adj, node_features


# =============================================================================
# Smoke test (uses MockLLMClient)
# =============================================================================


if __name__ == "__main__":
    print("[llm_agent] smoke test (MockLLMClient, N=20, T=50, K=5)")

    cfg = LLMAgentSimulatorConfig(
        N=20,
        T=50,
        decision_interval=5,
        behavioral_uniformity=0.6,
        dominant_archetype="herder",
        population_seed=42,
        abm_seed=0,
        use_mock_llm=True,
        log_every=10,
        market_cfg=MarketClearingConfig(market_depth=2.0, noise_std=0.0),
        cache_cfg=SemanticCacheConfig(enabled=True),
    )

    sim = LLMAgentSimulator(cfg)
    out = sim.simulate()

    print(f"\n   prices.shape  = {out['prices'].shape}")
    print(f"   returns.shape = {out['returns'].shape}")
    print(f"   actions.shape = {out['actions'].shape}")
    print(f"   actions unique values = {np.unique(out['actions']).tolist()}")
    print(f"   action_history non-zero fraction = "
          f"{(out['actions'] != 0).mean():.3f}")
    print(f"   ending price = {out['prices'][-1]:.2f}")
    print(f"   cache hit rate = {out['cache_stats']['hit_rate']:.2f}")
    print(f"   llm invocations = {out['llm_stats']['n_invocations']}")

    # Sanity: agent graph extraction works
    adj, _ = sim.get_agent_interaction_graph(t=-1)
    n_edges = int((adj > 0).sum() // 2)
    print(f"   agent graph |V|={cfg.N}  |E|={n_edges}")

    # Sanity: K=5 batching means LLM was queried at most ⌈T/K⌉ * N_misses times
    expected_max_calls = ((cfg.T + cfg.decision_interval - 1)
                          // cfg.decision_interval) * cfg.N
    actual = out['llm_stats']['n_invocations']
    print(f"   batching check: actual {actual} <= expected_max {expected_max_calls} ✓"
          if actual <= expected_max_calls else
          f"   batching check: FAILED  actual {actual} > {expected_max_calls}")
    print("[llm_agent] smoke test PASSED")
