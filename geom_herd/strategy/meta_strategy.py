"""
Herding-Exploiting Meta-Strategy & Backtesting (C6)
====================================================
Curvature-aware regime-switching strategy.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class StrategyConfig:
    kappa_critical: float = 0.18
    fragility_exit: float = 0.6
    stop_loss: float = 0.05
    trailing_stop: float = 0.03
    position_scale: float = 0.5
    cost_bps: float = 10.0


class CurvatureMetaStrategy:
    def __init__(self, config=None):
        self.config = config or StrategyConfig()
        self.capital = 1.0
        self.position = 0.0  # +1 long, -1 short, 0 flat
        self.entry_price = 0
        self.high_water = 0
        self.trades = 0
        self.history = {"capital": [], "position": [], "regime": [], "returns": []}

    def step(self, t, price, returns_recent, kappa_mean=0, fragility=0):
        c = self.config
        # Regime detection
        if fragility > c.fragility_exit:
            regime = "CASCADE"
        elif kappa_mean > c.kappa_critical:
            regime = "CRITICAL"
        else:
            regime = "NORMAL"

        # Strategy logic
        if regime == "CASCADE" and self.position != 0:
            self._close(price)
        elif regime == "CRITICAL" and self.position == 0 and len(returns_recent) >= 5:
            mom = np.mean(returns_recent[-5:])
            if abs(mom) > 0.003:
                self._open(1 if mom > 0 else -1, c.position_scale, price)
        elif regime == "NORMAL" and self.position == 0 and len(returns_recent) >= 10:
            z = (returns_recent[-1] - np.mean(returns_recent[-10:])) / max(
                np.std(returns_recent[-10:]), 1e-6
            )
            if abs(z) > 2:
                self._open(-1 if z > 0 else 1, 0.3, price)

        # Risk management
        if self.position != 0:
            pnl = self.position * (price - self.entry_price) / max(self.entry_price, 1e-6)
            if pnl < -c.stop_loss:
                self._close(price)
            elif self.position > 0 and price < self.high_water * (1 - c.trailing_stop):
                self._close(price)

        # Record
        pos_val = (
            self.position * (price - self.entry_price) / max(self.entry_price, 1e-6)
            if self.position != 0
            else 0
        )
        total = self.capital + pos_val
        ret = total / self.history["capital"][-1] - 1 if self.history["capital"] else 0
        self.history["capital"].append(total)
        self.history["position"].append(self.position)
        self.history["regime"].append(regime)
        self.history["returns"].append(ret)

    def _open(self, direction, size, price):
        self.position = direction * size
        self.entry_price = price
        self.high_water = price
        self.capital -= size * self.config.cost_bps / 10000
        self.trades += 1

    def _close(self, price):
        pnl = self.position * (price - self.entry_price) / max(self.entry_price, 1e-6)
        self.capital += pnl
        self.capital -= abs(self.position) * self.config.cost_bps / 10000
        self.position = 0
        self.trades += 1

    def metrics(self):
        cap = np.array(self.history["capital"])
        rets = np.array(self.history["returns"])
        if len(cap) < 2:
            return {}
        running_max = np.maximum.accumulate(cap)
        dd = (cap - running_max) / np.maximum(running_max, 1e-10)
        sharpe = np.mean(rets) / max(np.std(rets), 1e-10) * np.sqrt(252) if len(rets) > 1 else 0
        return {
            "total_return": cap[-1] / cap[0] - 1,
            "sharpe": sharpe,
            "max_drawdown": abs(dd.min()),
            "trades": self.trades,
            "final_capital": cap[-1],
        }


def run_backtest(prices, returns, kappa_ts=None, fragility_ts=None, config=None):
    T = len(returns)
    s = CurvatureMetaStrategy(config)
    kappa_ts = kappa_ts if kappa_ts is not None else np.zeros(T)
    fragility_ts = fragility_ts if fragility_ts is not None else np.zeros(T)
    for t in range(T):
        s.step(
            t,
            prices[min(t, len(prices) - 1)],
            returns[max(0, t - 20) : t + 1],
            kappa_ts[min(t, len(kappa_ts) - 1)],
            fragility_ts[min(t, len(fragility_ts) - 1)],
        )
    return {"metrics": s.metrics(), "history": s.history, "strategy": s}


