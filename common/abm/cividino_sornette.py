"""
Cividino, Westphal & Sornette (Phys. Rev. Research, 2023)
O(n) Vector ABM for Multi-Asset Bubbles with Phase Transitions

In this codebase the O(n) model is used as a mean-field proxy for the
behavioral coupling of an agent-saturated secondary market. The coupling
parameter ``kappa`` is the headline knob; ``kappa_c = n_assets`` in the
mean-field limit we operate in. The ratio ``s = kappa / kappa_c`` is the
*agent-saturation level* used throughout the paper:

    s < 1   — sub-saturated   (loosely-coupled agents)
    s ≈ 1   — near-critical   (edge of population coordination)
    s > 1   — super-saturated (AI/algo-saturated, synchronized)

Each noise trader has spin σ_i ∈ S^{n-1}. The O(n) Hamiltonian
H = -κ Σ σ_i·σ_j - Σ h_i·σ_i creates herding via coupling κ.

Three regimes: subcritical (κ<κ_c), near-critical (κ≈κ_c), supercritical (κ>κ_c).
Critical herding: κ_c = n (mean-field, fully connected).
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class OnVectorABMParams:
    N_noise: int = 500
    N_fund: int = 50
    n_assets: int = 4
    T: int = 5000
    kappa: float = 3.92  # Near-critical default (0.98 * κ_c for n=4)
    beta: float = 1.0  # Inverse temperature
    kappa_dynamic: bool = True
    kappa_mu: float = 3.92
    kappa_eta: float = 0.11  # OU reversion rate
    kappa_sigma: float = 0.19  # OU noise
    theta: float = 0.95  # Momentum memory
    alpha_mom: float = 1.0
    alpha_fund: float = 0.1
    gamma: float = 2.0  # CRRA risk aversion
    rebalance_threshold: float = 0.05
    risk_free_rate: float = 4e-5
    dividend_growth: float = 1.6e-4
    dividend_vol: float = 1.6e-5
    initial_price: float = 100.0
    market_depth: float = 1.0
    p_to_riskfree: float = 0.199375
    p_to_risky: float = 0.200625
    n_metropolis_steps: int = 20
    seed: Optional[int] = None
    # Optional per-noise-trader modulation (length N_noise); None = homogeneous.
    coupling_scales: Optional[np.ndarray] = None
    noise_scales: Optional[np.ndarray] = None
    # Stride for spin_history snapshots used by D4/D5 κ̄(t) trajectories.
    # Default 100 matches the original Cividino-Sornette (2023) reporting cadence;
    # short --quick runs need a smaller stride to get enough samples for CC.
    snapshot_every: int = 100

    @property
    def kappa_c(self) -> float:
        return float(self.n_assets)


class OnVectorABM:
    def __init__(self, params: Optional[OnVectorABMParams] = None):
        self.params = params or OnVectorABMParams()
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

    def _initialize(self):
        p = self.params
        # Random initial spins on S^{n-1}
        v = self.rng.standard_normal((p.N_noise, self.n))
        self.spins = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-10)
        self.active = np.ones(p.N_noise, dtype=bool)
        self.fund_weights = np.ones((p.N_fund, self.n)) / self.n
        self.prices = np.full(self.n, p.initial_price)
        self.fundamentals = np.full(self.n, p.initial_price)
        self.momentum = np.zeros(self.n)
        self.kappa_t = p.kappa

        # Storage
        self.price_history = np.zeros((p.T + 1, self.n))
        self.price_history[0] = self.prices.copy()
        self.return_history = np.zeros((p.T, self.n))
        self.kappa_history = np.zeros(p.T)
        self.spin_history = []
        self.demand_history = np.zeros((p.T, self.n))
        # Per-step discrete agent action stream, used by Paper 1 §4.1
        # to build the agent interaction graph. Action is the sign of the
        # leading spin component (buy=+1, sell=-1) gated by active flag
        # (inactive agent's action is 0 = "hold/cash").
        self.action_history = np.zeros((p.T, p.N_noise), dtype=np.int8)
        self._init_scales()
        self._step_index = 0

    def _step_timestep(self, t: int) -> np.ndarray:
        """Single clock tick ``t`` (0 .. T-1): update state and return ``returns`` (n_assets,)."""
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

        # Record per-agent discrete action for this step. Use the sign of
        # the leading spin component as the buy/sell decision; gate by
        # `active` so inactive agents (parked in risk-free) record 0.
        self.action_history[t] = (
            np.sign(self.spins[:, 0]).astype(np.int8)
            * self.active.astype(np.int8)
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
            p.dividend_growth + self.rng.standard_normal(self.n) * p.dividend_vol
        )
        self.momentum = p.theta * self.momentum + (1 - p.theta) * returns

        if t % p.snapshot_every == 0:
            self.spin_history.append(
                {
                    "time": t,
                    "spins": self.spins.copy(),
                    "active": self.active.copy(),
                    "kappa": self.kappa_t,
                }
            )
        return returns

    def step(self) -> np.ndarray:
        """Advance one timestep and return per-asset returns (n_assets,).

        Horizon ``T`` comes from :class:`OnVectorABMParams`. After ``T`` calls,
        raises ``RuntimeError`` until :meth:`reset` is used (or construct a
        fresh model). :meth:`simulate` resets state and fills all ``T`` rows
        internally without using this counter.
        """
        p = self.params
        if self._step_index >= p.T:
            raise RuntimeError(
                f"step() called after horizon T={p.T}; use reset() or a new OnVectorABM."
            )
        ret = self._step_timestep(self._step_index)
        self._step_index += 1
        return ret

    def reset(self) -> None:
        """Re-sample initial conditions and clear the step counter."""
        self._initialize()

    def _update_kappa(self):
        if not self.params.kappa_dynamic:
            return
        p = self.params
        v = self.rng.standard_normal()
        self.kappa_t = max(
            0.01, self.kappa_t + p.kappa_eta * (p.kappa_mu - self.kappa_t) + p.kappa_sigma * v
        )

    def _metropolis_sweep(self, h: np.ndarray):
        """One Metropolis sweep. h = external field (n,)."""
        p = self.params
        N = p.N_noise

        # Compute mean field for all agents at once (mean-field approximation)
        active_mask = self.active
        active_spins = self.spins[active_mask]
        n_active = active_spins.shape[0]

        if n_active < 2:
            return

        # Mean spin of active agents (order parameter)
        mean_spin = np.mean(active_spins, axis=0)

        # For each active agent, local field = κ * mean_spin + h
        # Note: κ already encodes coupling strength (κ_c = n_assets)
        for i in range(N):
            if not self.active[i]:
                continue

            m_i = self.kappa_t * self.coupling_scales[i] * mean_spin + h

            # Propose new spin: SMALL perturbation on S^{n-1}
            # Smaller perturbation = more local moves = better equilibration
            perturbation = self.rng.standard_normal(self.n) * 0.15 * self.noise_scales[i]
            sigma_new = self.spins[i] + perturbation
            norm = np.linalg.norm(sigma_new)
            if norm < 1e-10:
                continue
            sigma_new /= norm

            # Energy change: ΔE = -m_i · (σ' - σ)
            delta_spin = sigma_new - self.spins[i]
            delta_E = -np.dot(m_i, delta_spin)

            # Metropolis: accept if ΔE < 0, else with prob exp(-ΔE)
            # No separate β — κ already controls coupling strength
            if delta_E < 0 or self.rng.random() < np.exp(-delta_E):
                self.spins[i] = sigma_new

    def _switch_activity(self):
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
        """CRRA rebalancing demand — the cascade mechanism."""
        p = self.params
        total_demand = np.zeros(self.n)
        expected_excess = (self.fundamentals - self.prices) / np.maximum(self.prices, 1e-6)

        for f in range(p.N_fund):
            demand = expected_excess / (p.gamma * 0.02**2)  # Simplified
            demand = np.clip(demand, -10, 10)
            total_demand += demand * 0.01  # Scale down

        return total_demand

    def simulate(self) -> Dict:
        """Run ``T`` timesteps from the current state (typically fresh from ``__init__``).

        Call :meth:`reset` first if you need a new trajectory on the same parameter object.
        """
        p = self.params
        for t in range(p.T):
            self._step_timestep(t)
        self._step_index = p.T

        return {
            "prices": self.price_history,
            "returns": self.return_history,
            "kappa_history": self.kappa_history,
            "demand_history": self.demand_history,
            "spin_snapshots": self.spin_history,
        }

    def get_stylized_facts(self, asset: int = 0) -> Dict:
        from common.utils.stylized_facts import compute_all_stylized_facts

        return compute_all_stylized_facts(
            self.return_history[:, asset], self.price_history[:, asset]
        )

    def get_cross_sectional_facts(self) -> Dict:
        from common.utils.stylized_facts import csad_measure

        return csad_measure(self.return_history)

    def get_magnetization(self) -> list:
        mags = []
        for snap in self.spin_history:
            active_spins = snap["spins"][snap["active"]]
            m = np.linalg.norm(np.mean(active_spins, axis=0)) if len(active_spins) > 0 else 0.0
            mags.append({"time": snap["time"], "kappa": snap["kappa"], "m": m})
        return mags

    def get_agent_interaction_graph(self, t: int = -1) -> Tuple[np.ndarray, np.ndarray]:
        """Construct weighted agent graph: w(i,j) = max(0, σ_i·σ_j)."""
        snap = (
            self.spin_history[-1]
            if self.spin_history
            else {"spins": self.spins, "active": self.active}
        )
        spins = snap["spins"]
        active = snap["active"]

        dot_products = spins @ spins.T
        active_mask = np.outer(active, active)
        adj = np.maximum(dot_products, 0) * active_mask
        np.fill_diagonal(adj, 0)
        adj[adj < 0.1] = 0

        local_alignment = np.mean(adj, axis=1)
        node_features = np.column_stack(
            [spins, active.astype(float).reshape(-1, 1), local_alignment.reshape(-1, 1)]
        )
        return adj, node_features


def run_phase_transition_sweep(
    kappa_values=None, n_trials=5, T=2000, N_noise=200, n_assets=4, verbose=True
):
    if kappa_values is None:
        kappa_c = float(n_assets)
        kappa_values = np.linspace(0.3 * kappa_c, 1.5 * kappa_c, 15)

    results = {
        "kappa": kappa_values,
        "alpha": [],
        "beta": [],
        "kurtosis": [],
        "magnetization": [],
        "csad_gamma2": [],
    }

    for ki, kappa in enumerate(kappa_values):
        if verbose:
            print(f"  κ={kappa:.2f} ({ki + 1}/{len(kappa_values)})", end="")

        trial_data = {"a": [], "b": [], "k": [], "m": [], "g": []}

        for trial in range(n_trials):
            params = OnVectorABMParams(
                N_noise=N_noise,
                N_fund=N_noise // 10,
                n_assets=n_assets,
                T=T,
                kappa=kappa,
                kappa_dynamic=False,
                seed=trial * 100 + ki,
            )
            model = OnVectorABM(params)
            model.simulate()

            facts = model.get_stylized_facts(asset=0)
            trial_data["a"].append(facts["fat_tails"]["alpha_pos"])
            trial_data["b"].append(facts["vol_clustering_abs"]["beta"])
            trial_data["k"].append(facts["basic"]["kurtosis"])

            mags = model.get_magnetization()
            trial_data["m"].append(np.mean([x["m"] for x in mags[-3:]]) if mags else 0)

            csad = model.get_cross_sectional_facts()
            trial_data["g"].append(csad["gamma2"])

        for key, dst in [
            ("a", "alpha"),
            ("b", "beta"),
            ("k", "kurtosis"),
            ("m", "magnetization"),
            ("g", "csad_gamma2"),
        ]:
            arr = np.array(trial_data[key])
            arr = arr[np.isfinite(arr)]
            results[dst].append(np.mean(arr) if len(arr) else np.nan)

        if verbose:
            print(f"  α={results['alpha'][-1]:.2f} m={results['magnetization'][-1]:.3f}")

    for key in ["alpha", "beta", "kurtosis", "magnetization", "csad_gamma2"]:
        results[key] = np.array(results[key])
    return results


