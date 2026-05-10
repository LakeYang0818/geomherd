"""GeomHerd/common/abm/llm_market_clearing.py — Market clearing for the LLM-agent simulator (Paper 1 §2.1 LLM-agent substrate)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class MarketClearingConfig:
    """Parameters for the LLM-agent market clearing.

    Attributes
    ----------
    mechanism : str
        One of 'linear_impact', 'square_root_impact', 'proportional_share'.
    market_depth : float
        Liquidity scale; higher = more liquid = smaller price impact per
        unit signed order flow.
    risk_premium : float
        Constant added to returns to model risk-free trade in the
        aggregate (default 0).
    initial_price : float
        Asset starting price.
    track_positions : bool
        Whether to maintain per-agent positions for downstream use.
    position_size : float
        How much each BUY/SELL action moves the agent's position
        (positions are unbounded by default; set bounds in caller code
        if needed).
    noise_std : float
        Optional Gaussian noise added to the per-step return — useful
        for keeping price discovery non-degenerate when LLM produces
        very uniform actions early in a run.
    execution_cost : float
        Per-step additive penalty on the log-return (YAML alias for microstructure
        friction). Applied after the clearing mechanism, before noise.
    """

    mechanism: str = "linear_impact"
    market_depth: float = 10.0
    risk_premium: float = 0.0
    initial_price: float = 100.0
    track_positions: bool = True
    position_size: float = 1.0
    noise_std: float = 0.001
    execution_cost: float = 0.0


def aggregate_orders(actions: np.ndarray) -> Tuple[int, int, int, int]:
    """Count buys, sells, holds, and signed total demand from an action
    vector $a \\in \\{-1, 0, +1\\}^N$.

    Parameters
    ----------
    actions : (N,) int

    Returns
    -------
    n_buy : int
    n_sell : int
    n_hold : int
    signed_demand : int  — n_buy - n_sell
    """
    a = np.asarray(actions, dtype=np.int64)
    n_buy = int((a == 1).sum())
    n_sell = int((a == -1).sum())
    n_hold = int((a == 0).sum())
    signed_demand = n_buy - n_sell
    return n_buy, n_sell, n_hold, signed_demand


def clear_market_step(
    actions: np.ndarray,
    cfg: MarketClearingConfig,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Clear one step of trading on a single asset.

    Parameters
    ----------
    actions : (N,) int  — BUY=+1, HOLD=0, SELL=-1
    cfg : MarketClearingConfig
    rng : optional generator for the additive noise term

    Returns
    -------
    out : dict with keys
      'return'        — scalar log-return for the asset this step
      'signed_demand' — buy minus sell counts
      'n_buy', 'n_sell', 'n_hold' — counts
      'mechanism'     — echo of cfg.mechanism
    """
    rng = rng or np.random.default_rng()
    n_buy, n_sell, n_hold, signed = aggregate_orders(actions)
    N = n_buy + n_sell + n_hold
    if N == 0:
        return {
            "return": 0.0, "signed_demand": 0,
            "n_buy": 0, "n_sell": 0, "n_hold": 0,
            "mechanism": cfg.mechanism,
        }

    if cfg.mechanism == "linear_impact":
        ret = signed / (cfg.market_depth * N)
    elif cfg.mechanism == "square_root_impact":
        ret = math.copysign(math.sqrt(abs(signed)), signed) / (
            cfg.market_depth * math.sqrt(N))
    elif cfg.mechanism == "proportional_share":
        share_buy = n_buy / N
        share_sell = n_sell / N
        ret = (share_buy - share_sell) / cfg.market_depth
    else:
        raise ValueError(f"Unknown mechanism: {cfg.mechanism}")

    ret -= float(cfg.execution_cost)
    ret += cfg.risk_premium
    if cfg.noise_std > 0:
        ret += float(rng.normal(0, cfg.noise_std))

    return {
        "return": float(ret),
        "signed_demand": int(signed),
        "n_buy": n_buy, "n_sell": n_sell, "n_hold": n_hold,
        "mechanism": cfg.mechanism,
    }


class LLMMarket:
    """Holds price/return/position state for one LLM-agent run on a single
    asset.

    Multi-asset extension: instantiate one `LLMMarket` per asset and
    coordinate at the simulator level.

    Per-step usage:
        market = LLMMarket(N=100, cfg=MarketClearingConfig())
        for t in range(T):
            actions = ...   # (N,) int from LLM agents
            result = market.step(actions)   # dict with 'return', 'price', ...
        prices = market.price_history   # (T+1,)
        returns = market.return_history # (T,)
        positions = market.position_history  # (T+1, N) if track_positions
    """

    def __init__(self, N: int, cfg: Optional[MarketClearingConfig] = None,
                 T_max: int = 5000,
                 rng: Optional[np.random.Generator] = None):
        self.N = int(N)
        self.cfg = cfg or MarketClearingConfig()
        self.T_max = int(T_max)
        self.rng = rng or np.random.default_rng()
        self._t = 0

        self.price_history = np.zeros(T_max + 1, dtype=float)
        self.price_history[0] = self.cfg.initial_price
        self.return_history = np.zeros(T_max, dtype=float)
        self.demand_history = np.zeros(T_max, dtype=int)

        if self.cfg.track_positions:
            self.position_history = np.zeros((T_max + 1, self.N), dtype=float)
        else:
            self.position_history = None

    @property
    def current_price(self) -> float:
        return float(self.price_history[self._t])

    def positions_at(self, t: Optional[int] = None) -> np.ndarray:
        """Per-agent positions at step t (default = current)."""
        if self.position_history is None:
            raise RuntimeError("Positions not tracked (cfg.track_positions=False)")
        if t is None:
            t = self._t
        return self.position_history[t]

    def step(self, actions: np.ndarray) -> dict:
        """Clear one step.

        Parameters
        ----------
        actions : (N,) int  — BUY=+1, HOLD=0, SELL=-1

        Returns
        -------
        dict with 'return', 'price', 'signed_demand', 'n_buy/sell/hold'
        """
        if self._t >= self.T_max:
            raise RuntimeError(
                f"step called past T_max={self.T_max}; reset() to start over.")

        a = np.asarray(actions, dtype=np.int64)
        if a.shape != (self.N,):
            raise ValueError(f"actions shape {a.shape} != ({self.N},)")

        result = clear_market_step(a, self.cfg, self.rng)
        ret = result["return"]
        new_price = self.price_history[self._t] * math.exp(ret)
        self.price_history[self._t + 1] = new_price
        self.return_history[self._t] = ret
        self.demand_history[self._t] = result["signed_demand"]

        if self.cfg.track_positions:
            new_positions = self.position_history[self._t].copy()
            new_positions += a.astype(float) * self.cfg.position_size
            self.position_history[self._t + 1] = new_positions

        self._t += 1
        result["price"] = float(new_price)
        result["t"] = self._t
        return result

    def reset(self) -> None:
        self._t = 0
        self.price_history[:] = 0.0
        self.price_history[0] = self.cfg.initial_price
        self.return_history[:] = 0.0
        self.demand_history[:] = 0
        if self.position_history is not None:
            self.position_history[:] = 0.0

    def market_summary(self, lookback: int = 50) -> dict:
        """Build a summary state for the next LLM prompt (so LLMs can
        condition on recent market dynamics without re-deriving them)."""
        t = self._t
        if t == 0:
            return {
                "current_price": float(self.cfg.initial_price),
                "recent_return": 0.0,
                "recent_volatility": 0.0,
                "n_recent_buyers": 0,
                "n_recent_sellers": 0,
                "trend": "flat",
            }
        lo = max(0, t - lookback)
        recent_ret = self.return_history[lo:t]
        recent_dem = self.demand_history[lo:t]
        cum_ret = float(recent_ret.sum())
        if abs(cum_ret) < 1e-4:
            trend = "flat"
        elif cum_ret > 0:
            trend = "rising" if cum_ret > 0.02 else "slightly_up"
        else:
            trend = "falling" if cum_ret < -0.02 else "slightly_down"
        return {
            "current_price": float(self.price_history[t]),
            "recent_return": cum_ret,
            "recent_volatility": float(np.std(recent_ret)) if len(recent_ret) > 1 else 0.0,
            "n_recent_buyers": int(np.sum(recent_dem > 0)),
            "n_recent_sellers": int(np.sum(recent_dem < 0)),
            "trend": trend,
            "step": int(t),
        }


if __name__ == "__main__":
    print("[llm_market_clearing] smoke test")

    rng = np.random.default_rng(0)
    N = 100
    T = 200

    cfg = MarketClearingConfig(mechanism="linear_impact", noise_std=0.001)
    market = LLMMarket(N=N, cfg=cfg, T_max=T, rng=rng)
    for t in range(T):
        if t < 100:
            actions = rng.choice([-1, 0, 1], size=N)
        else:
            actions = rng.choice([-1, 0, 1], size=N, p=[0.1, 0.3, 0.6])
        market.step(actions)
    print(f"   linear: end price = {market.current_price:.2f}")
    print(f"           pre-shift return std  = {market.return_history[:100].std():.4f}")
    print(f"           post-shift return std = {market.return_history[100:].std():.4f}")
    print(f"           pre-shift mean return = {market.return_history[:100].mean():+.4f}")
    print(f"           post-shift mean return = {market.return_history[100:].mean():+.4f}")
    assert market.return_history[100:].mean() > market.return_history[:100].mean(), \
        "post-shift returns should be more positive"

    summary = market.market_summary(lookback=50)
    print("\n   market_summary at end:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"     {k:>20s}: {v:+.4f}")
        else:
            print(f"     {k:>20s}: {v}")

    if market.cfg.track_positions:
        avg_pos = market.position_history[-1].mean()
        print(f"\n   final avg position = {avg_pos:+.2f} (post-shift was buy-biased, expect > 0)")

    cfg_sqrt = MarketClearingConfig(mechanism="square_root_impact", noise_std=0.0)
    market2 = LLMMarket(N=N, cfg=cfg_sqrt, T_max=T, rng=np.random.default_rng(0))
    for t in range(T):
        if t < 100:
            actions = rng.choice([-1, 0, 1], size=N)
        else:
            actions = rng.choice([-1, 0, 1], size=N, p=[0.1, 0.3, 0.6])
        market2.step(actions)
    print(f"\n   square_root: end price = {market2.current_price:.2f}")

    print("\n[llm_market_clearing] smoke test PASSED")
