"""Cividino, Westphal & Sornette (2023) O(n) vector ABM with phase transitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CwsParams:

    N_noise: int = 500
    N_fund: int = 50
    n_assets: int = 4
    T: int = 5000
    kappa: float = 3.92
    beta: float = 1.0
    kappa_dynamic: bool = True
    kappa_mu: float = 3.92
    kappa_eta: float = 0.11
    kappa_sigma: float = 0.19
    theta: float = 0.95
    alpha_mom: float = 1.0
    alpha_fund: float = 0.1
    gamma: float = 2.0
    dividend_growth: float = 1.6e-4
    dividend_vol: float = 1.6e-5
    initial_price: float = 100.0
    market_depth: float = 1.0
    p_to_riskfree: float = 0.199375
    p_to_risky: float = 0.200625
    n_metropolis_steps: int = 20
    seed: int | None = None
    coupling_scales: np.ndarray | None = None
    noise_scales: np.ndarray | None = None
    snapshot_every: int = 100

    @property
    def kappa_c(self) -> float:
        return float(self.n_assets)


class CwsSimulator:

    def __init__(self, params: CwsParams | None = None):
        self.params = params or CwsParams()
        self.rng = np.random.default_rng(self.params.seed)
        self.n = self.params.n_assets
        self._initialize()

    def _init_scales(self) -> None:
        p = self.params
        n = p.N_noise
        if p.coupling_scales is None:
            self.coupling_scales = np.ones(n, dtype=float)
        else:
            c = np.asarray(p.coupling_scales, dtype=float).reshape(-1)
            if c.shape[0] != n:
                raise ValueError(f"coupling_scales must have length N_noise={n}, got {c.shape[0]}")
            self.coupling_scales = c
        if p.noise_scales is None:
            self.noise_scales = np.ones(n, dtype=float)
        else:
            s = np.asarray(p.noise_scales, dtype=float).reshape(-1)
            if s.shape[0] != n:
                raise ValueError(f"noise_scales must have length N_noise={n}, got {s.shape[0]}")
            self.noise_scales = s

    def _initialize(self) -> None:
        p = self.params
        v = self.rng.standard_normal((p.N_noise, self.n))
        self.spins = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-10)
        self.active = np.ones(p.N_noise, dtype=bool)
        self.prices = np.full(self.n, p.initial_price)
        self.fundamentals = np.full(self.n, p.initial_price)
        self.momentum = np.zeros(self.n)
        self.kappa_t = p.kappa

        self.price_history = np.zeros((p.T + 1, self.n))
        self.price_history[0] = self.prices.copy()
        self.return_history = np.zeros((p.T, self.n))
        self.kappa_history = np.zeros(p.T)
        self.demand_history = np.zeros((p.T, self.n))
        self.action_history = np.zeros((p.T, p.N_noise), dtype=np.int8)
        self._init_scales()

    def _update_kappa(self) -> None:
        if not self.params.kappa_dynamic:
            return
        p = self.params
        v = self.rng.standard_normal()
        self.kappa_t = max(
            0.01, self.kappa_t + p.kappa_eta * (p.kappa_mu - self.kappa_t) + p.kappa_sigma * v,
        )

    def _metropolis_sweep(self, h: np.ndarray) -> None:
        p = self.params
        N = p.N_noise

        active_mask = self.active
        active_spins = self.spins[active_mask]
        n_active = active_spins.shape[0]
        if n_active < 2:
            return

        mean_spin = np.mean(active_spins, axis=0)
        for i in range(N):
            if not self.active[i]:
                continue
            m_i = self.kappa_t * self.coupling_scales[i] * mean_spin + h
            perturbation = self.rng.standard_normal(self.n) * 0.15 * self.noise_scales[i]
            sigma_new = self.spins[i] + perturbation
            norm = np.linalg.norm(sigma_new)
            if norm < 1e-10:
                continue
            sigma_new /= norm

            delta_spin = sigma_new - self.spins[i]
            delta_E = -float(np.dot(m_i, delta_spin))
            if delta_E < 0 or self.rng.random() < np.exp(-delta_E):
                self.spins[i] = sigma_new

    def _switch_activity(self) -> None:
        p = self.params
        for i in range(p.N_noise):
            if self.active[i]:
                if self.rng.random() < p.p_to_riskfree:
                    self.active[i] = False
            else:
                if self.rng.random() < p.p_to_risky:
                    self.active[i] = True
                    v = self.rng.standard_normal(self.n)
                    self.spins[i] = v / max(np.linalg.norm(v), 1e-10)

    def _fundamentalist_demand(self) -> np.ndarray:
        p = self.params
        total_demand = np.zeros(self.n)
        expected_excess = (self.fundamentals - self.prices) / np.maximum(self.prices, 1e-6)
        for _ in range(p.N_fund):
            demand = expected_excess / (p.gamma * 0.02 ** 2)
            demand = np.clip(demand, -10, 10)
            total_demand += demand * 0.01
        return total_demand

    def _step_timestep(self, t: int) -> np.ndarray:
        p = self.params
        if t < 0 or t >= p.T:
            raise IndexError(f"timestep t={t} out of range [0, {p.T})")
        self._update_kappa()
        self.kappa_history[t] = self.kappa_t

        misalignment = (self.fundamentals - self.prices) / np.maximum(self.prices, 1e-6)
        h = p.alpha_mom * self.momentum + p.alpha_fund * misalignment

        for _ in range(p.n_metropolis_steps):
            self._metropolis_sweep(h)
        self._switch_activity()

        self.action_history[t] = (
            np.sign(self.spins[:, 0]).astype(np.int8) * self.active.astype(np.int8)
        )

        active_spins = self.spins[self.active]
        noise_demand = np.sum(active_spins, axis=0) if len(active_spins) > 0 else np.zeros(self.n)
        fund_demand = self._fundamentalist_demand()
        total_demand = noise_demand + fund_demand
        n_total = p.N_noise + p.N_fund
        returns = total_demand / (p.market_depth * n_total)

        self.return_history[t] = returns
        self.demand_history[t] = total_demand
        self.prices *= np.exp(returns)
        self.price_history[t + 1] = self.prices.copy()

        self.fundamentals *= np.exp(
            p.dividend_growth + self.rng.standard_normal(self.n) * p.dividend_vol,
        )
        self.momentum = p.theta * self.momentum + (1 - p.theta) * returns
        return returns

    def simulate(self) -> dict[str, Any]:
        for t in range(self.params.T):
            self._step_timestep(t)
        return {
            "actions": self.action_history,
            "prices": self.price_history,
            "returns": self.return_history,
            "kappa_history": self.kappa_history,
            "demand_history": self.demand_history,
        }
