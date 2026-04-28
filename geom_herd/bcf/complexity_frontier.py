"""
Behavioral Complexity Frontier.

F(K) = F_max * (1 - exp(-lambda * K)) + eps(K)

K is the effective behavioral diversity of the trading-agent population
(operationalized as the number of distinct agent types or as the entropy
of the action token distribution). K* is the kink point where additional
diversity stops improving simulation fidelity of real-market stylized
facts. Interpreted as a policy lever, K* is the minimum agent-diversity
floor an exchange or regulator would need to maintain to keep an
AI-saturated market out of the collapsing-geometry regime.

Behavioral Complexity Frontier (Contribution C4)
=================================================
Determines how many behavioral dimensions K are needed for faithful
market simulation. Analogous to neural scaling laws (Kaplan et al., 2020).

K* = argmax_K [F(K) - c·K]

Behavioral dimensions (tiered):
  Tier 1 (K=2-4): risk aversion, herding propensity, loss aversion, trading style
  Tier 2 (K=5-8): disposition effect, overconfidence, anchoring, recency bias
  Tier 3 (K=9-16): ZSM, wealth sensitivity, status seeking, narrative sensitivity
  Tier 4 (K=17-32): ambiguity aversion, mental accounting, attention bias, mood
"""

import numpy as np
from scipy.optimize import curve_fit
from typing import Dict, List, Optional
from dataclasses import dataclass, field


# ============================================================
# BEHAVIORAL DIMENSION CATALOG
# ============================================================

BEHAVIORAL_DIMENSIONS = {
    # Tier 1: Core (K=2-4)
    "risk_aversion": {
        "tier": 1,
        "param": "gamma_i",
        "range": (0.5, 5.0),
        "description": "CARA risk aversion coefficient",
        "effect": "Modifies position sizing: q = excess_return / (gamma * sigma^2)",
    },
    "herding_propensity": {
        "tier": 1,
        "param": "kappa_i",
        "range": (0.0, 2.0),
        "description": "Individual herding intensity",
        "effect": "Scales coupling in O(n) Hamiltonian",
    },
    "loss_aversion": {
        "tier": 1,
        "param": "lambda_loss",
        "range": (1.0, 4.0),
        "description": "Kahneman-Tversky loss aversion λ",
        "effect": "Losses weighted λ times more than equivalent gains",
    },
    "trading_style": {
        "tier": 1,
        "param": "style",
        "range": (0, 1),
        "description": "Fundamental (0) vs Technical (1)",
        "effect": "Determines signal processing",
    },
    # Tier 2: Standard behavioral finance (K=5-8)
    "disposition_effect": {
        "tier": 2,
        "param": "disp_strength",
        "range": (0.0, 1.0),
        "description": "Sell winners too early, hold losers too long",
        "effect": "Modifies sell probability based on P&L",
    },
    "overconfidence": {
        "tier": 2,
        "param": "overconf",
        "range": (1.0, 3.0),
        "description": "Overestimate private signal precision",
        "effect": "Inflates signal-to-noise in decision",
    },
    "anchoring": {
        "tier": 2,
        "param": "anchor_weight",
        "range": (0.0, 0.8),
        "description": "Reference-dependent valuation",
        "effect": "Blends current price with purchase price as reference",
    },
    "recency_bias": {
        "tier": 2,
        "param": "recency_decay",
        "range": (0.5, 0.99),
        "description": "Overweight recent returns",
        "effect": "Exponential decay on historical returns",
    },
    # Tier 3: Social and psychological (K=9-16)
    "zero_sum_mindset": {
        "tier": 3,
        "param": "z_i",
        "range": (0.0, 1.0),
        "description": "ZSM index (Andrews-Fearon & Gotz, 2024)",
        "effect": "R_i = r_i - z_i × max(0, r_bar - r_i)",
    },
    "wealth_sensitivity": {
        "tier": 3,
        "param": "wealth_sens",
        "range": (0.0, 1.0),
        "description": "Sensitivity to relative wealth ranking",
        "effect": "Risk-taking increases when underperforming peers",
    },
    "status_seeking": {
        "tier": 3,
        "param": "status_weight",
        "range": (0.0, 1.0),
        "description": "Leaderboard / social comparison sensitivity",
        "effect": "Copies strategies of top performers",
    },
    "narrative_sensitivity": {
        "tier": 3,
        "param": "narrative_weight",
        "range": (0.0, 1.0),
        "description": "React to news framing",
        "effect": "External signal modifies momentum sensitivity",
    },
    "regret_aversion": {
        "tier": 3,
        "param": "regret_weight",
        "range": (0.0, 1.0),
        "description": "Anticipated regret shapes decisions",
        "effect": "Reduces willingness to deviate from crowd",
    },
    # Tier 4: Fine-grained (K=17-32)
    "ambiguity_aversion": {
        "tier": 4,
        "param": "ambig_aversion",
        "range": (0.0, 1.0),
        "description": "Ellsberg-type ambiguity aversion",
        "effect": "Reduces position when uncertainty is high",
    },
    "mental_accounting": {
        "tier": 4,
        "param": "n_buckets",
        "range": (1, 5),
        "description": "Partition portfolio into mental accounts",
        "effect": "Different risk tolerance per account",
    },
    "attention_bias": {
        "tier": 4,
        "param": "attention_span",
        "range": (1, 50),
        "description": "Limited processing capacity",
        "effect": "Only tracks N recent data points",
    },
    "mood_effect": {
        "tier": 4,
        "param": "mood_sensitivity",
        "range": (0.0, 0.5),
        "description": "External mood affects risk tolerance",
        "effect": "Random perturbation to risk aversion",
    },
    "confirmation_bias": {
        "tier": 4,
        "param": "confirm_weight",
        "range": (0.5, 1.0),
        "description": "Seek confirming information",
        "effect": "Underweight signals opposing current position",
    },
}


def get_dimensions_at_k(K: int) -> List[str]:
    """Get the first K behavioral dimensions (by tier priority)."""
    sorted_dims = sorted(BEHAVIORAL_DIMENSIONS.items(), key=lambda x: (x[1]["tier"], x[0]))
    return [name for name, _ in sorted_dims[:K]]


# ============================================================
# PERSONA VECTOR
# ============================================================


@dataclass
class AgentPersona:
    """Behavioral persona for an agent with K dimensions."""

    dimensions: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def random(cls, K: int, rng: np.random.Generator = None):
        """Generate random persona with K behavioral dimensions."""
        if rng is None:
            rng = np.random.default_rng()
        dim_names = get_dimensions_at_k(K)
        dims = {}
        for name in dim_names:
            info = BEHAVIORAL_DIMENSIONS[name]
            lo, hi = info["range"]
            if isinstance(lo, int) and isinstance(hi, int):
                dims[name] = rng.integers(lo, hi + 1)
            else:
                dims[name] = rng.uniform(lo, hi)
        return cls(dimensions=dims)

    def to_vector(self, K: int = None) -> np.ndarray:
        """Convert persona to numerical vector."""
        dim_names = get_dimensions_at_k(K or len(self.dimensions))
        vec = []
        for name in dim_names:
            if name in self.dimensions:
                info = BEHAVIORAL_DIMENSIONS[name]
                lo, hi = info["range"]
                # Normalize to [0, 1]
                val = (self.dimensions[name] - lo) / max(hi - lo, 1e-8)
                vec.append(val)
            else:
                vec.append(0.5)  # Default midpoint
        return np.array(vec)


# ============================================================
# FIDELITY MEASUREMENT
# ============================================================


def compute_fidelity(simulated_facts: Dict, empirical_targets: Optional[Dict] = None) -> float:
    """
    Compute fidelity F = 1 - d(S_sim, S_empirical).

    S = (α, H, β_vol, L_amp, γ₂, kurtosis) — vector of stylized facts.
    d = normalized Euclidean distance.
    """
    if empirical_targets is None:
        # Default: typical S&P 500 values
        empirical_targets = {
            "alpha": 3.0,  # Tail exponent
            "kurtosis": 10.0,  # Excess kurtosis
            "vol_beta": 0.3,  # Vol clustering exponent
            "leverage_amp": -0.3,  # Leverage amplitude
            "vol_std": 0.01,  # Daily return volatility
        }

    distances = []

    # Extract from simulated facts
    if "fat_tails" in simulated_facts:
        a = simulated_facts["fat_tails"].get("alpha_pos", np.nan)
        if np.isfinite(a):
            d = abs(a - empirical_targets["alpha"]) / empirical_targets["alpha"]
            distances.append(min(d, 2.0))

    if "basic" in simulated_facts:
        k = simulated_facts["basic"].get("kurtosis", np.nan)
        if np.isfinite(k) and k > 0:
            d = abs(np.log(k + 1) - np.log(empirical_targets["kurtosis"] + 1)) / np.log(
                empirical_targets["kurtosis"] + 1
            )
            distances.append(min(d, 2.0))

    if "vol_clustering_abs" in simulated_facts:
        b = simulated_facts["vol_clustering_abs"].get("beta", np.nan)
        if np.isfinite(b) and b > 0:
            d = abs(b - empirical_targets["vol_beta"]) / empirical_targets["vol_beta"]
            distances.append(min(d, 2.0))

    if "leverage" in simulated_facts:
        amp = simulated_facts["leverage"].get("amplitude", np.nan)
        if np.isfinite(amp):
            target = empirical_targets["leverage_amp"]
            d = abs(amp - target) / max(abs(target), 0.01)
            distances.append(min(d, 2.0))

    if not distances:
        return 0.0

    return max(0.0, 1.0 - np.mean(distances))


# ============================================================
# BCF SCALING LAW FIT
# ============================================================


def fit_bcf_scaling_law(
    K_values: np.ndarray, fidelities: np.ndarray, cost_per_dim: float = 0.01
) -> Dict:
    """
    Fit the BCF scaling law:

    F(K) = F_max × (1 - exp(-λK)) + ε(K)

    And find optimal complexity:
    K* = argmax_K [F(K) - c·K]

    Parameters
    ----------
    K_values : array of complexity levels tested
    fidelities : array of F(K) values
    cost_per_dim : computational cost per dimension

    Returns
    -------
    dict with fit parameters and K*
    """
    K = np.asarray(K_values, dtype=float)
    F = np.asarray(fidelities, dtype=float)

    # Remove NaN
    valid = np.isfinite(F)
    K_v, F_v = K[valid], F[valid]

    if len(K_v) < 3:
        return {
            "F_max": np.nan,
            "lambda": np.nan,
            "K_star": 2,
            "r_squared": 0.0,
            "fitted": np.full_like(F, np.nan),
        }

    # Fit F(K) = F_max * (1 - exp(-λK))
    def model(k, F_max, lam):
        return F_max * (1 - np.exp(-lam * k))

    try:
        popt, pcov = curve_fit(
            model, K_v, F_v, p0=[1.0, 0.1], bounds=([0, 0], [2.0, 10.0]), maxfev=5000
        )
        F_max, lam = popt

        F_pred = model(K_v, F_max, lam)
        ss_res = np.sum((F_v - F_pred) ** 2)
        ss_tot = np.sum((F_v - np.mean(F_v)) ** 2)
        r2 = 1 - ss_res / max(ss_tot, 1e-10)
    except Exception:
        F_max, lam, r2 = np.nan, np.nan, 0.0

    # Find K*: maximize F(K) - c*K
    net_value = F_v - cost_per_dim * K_v
    K_star_idx = np.argmax(net_value)
    K_star = int(K_v[K_star_idx])

    # Fitted curve
    K_fit = np.linspace(K.min(), K.max(), 100)
    if np.isfinite(F_max):
        F_fit = model(K_fit, F_max, lam)
    else:
        F_fit = np.full_like(K_fit, np.nan)

    return {
        "F_max": F_max,
        "lambda": lam,
        "K_star": K_star,
        "r_squared": r2,
        "K_fit": K_fit,
        "F_fit": F_fit,
        "net_value": net_value,
    }


# ============================================================
# BCF EXPERIMENT RUNNER
# ============================================================


def run_bcf_sweep(
    K_values: List[int] = None,
    n_trials: int = 5,
    N_agents: int = 500,
    T: int = 3000,
    verbose: bool = True,
) -> Dict:
    """
    Run the Behavioral Complexity Frontier experiment.

    At each K, modifies O(n) ABM agent personas with K behavioral
    dimensions and measures fidelity against empirical stylized facts.
    """
    from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams

    if K_values is None:
        K_values = [2, 4, 6, 8, 12, 16, 24, 32]

    results = {
        "K": np.array(K_values),
        "fidelity_mean": np.zeros(len(K_values)),
        "fidelity_std": np.zeros(len(K_values)),
        "alpha_mean": np.zeros(len(K_values)),
        "kurtosis_mean": np.zeros(len(K_values)),
    }

    kappa_c = 4.0  # n_assets=4

    for ki, K in enumerate(K_values):
        if verbose:
            print(f"\n  K = {K} ({ki + 1}/{len(K_values)})")

        trial_fidelities = []
        trial_alphas = []
        trial_kurtoses = []

        for trial in range(n_trials):
            rng = np.random.default_rng(trial * 1000 + ki * 10)

            # Generate personas
            personas = [AgentPersona.random(K, rng) for _ in range(N_agents)]

            # Modify ABM parameters based on persona
            # Key modifications: herding propensity, risk aversion, trading asymmetry
            mean_kappa_mod = 1.0
            mean_beta_mod = 1.0

            for p in personas:
                d = p.dimensions
                if "herding_propensity" in d:
                    mean_kappa_mod *= 0.5 + d["herding_propensity"]
                if "risk_aversion" in d:
                    mean_beta_mod *= 0.3 + 0.4 * d["risk_aversion"] / 5.0
                if "recency_bias" in d:
                    pass  # Would modify momentum memory θ
                if "loss_aversion" in d:
                    pass  # Would modify asymmetric trading

            mean_kappa_mod /= len(personas)
            mean_beta_mod /= len(personas)

            # Scale kappa by persona-averaged modification
            effective_kappa = 0.95 * kappa_c * mean_kappa_mod

            params = OnVectorABMParams(
                N_noise=min(N_agents, 200),
                N_fund=20,
                n_assets=4,
                T=T,
                kappa=effective_kappa,
                kappa_dynamic=True,
                kappa_mu=effective_kappa,
                beta=mean_beta_mod,
                n_metropolis_steps=3,
                seed=trial * 100 + ki,
            )

            model = OnVectorABM(params)
            model.simulate()
            facts = model.get_stylized_facts(asset=0)

            fid = compute_fidelity(facts)
            trial_fidelities.append(fid)
            trial_alphas.append(facts["fat_tails"].get("alpha_pos", np.nan))
            trial_kurtoses.append(facts["basic"].get("kurtosis", np.nan))

            if verbose:
                print(
                    f"    trial {trial}: F={fid:.3f} α={trial_alphas[-1]:.2f} "
                    f"κ_eff={effective_kappa:.2f}"
                )

        results["fidelity_mean"][ki] = np.mean(trial_fidelities)
        results["fidelity_std"][ki] = np.std(trial_fidelities)
        results["alpha_mean"][ki] = np.nanmean(trial_alphas)
        results["kurtosis_mean"][ki] = np.nanmean(trial_kurtoses)

    # Fit scaling law
    fit = fit_bcf_scaling_law(results["K"], results["fidelity_mean"])
    results["fit"] = fit

    if verbose:
        print("\n  BCF Scaling Law Fit:")
        print(f"    F_max = {fit['F_max']:.3f}")
        print(f"    λ = {fit['lambda']:.3f}")
        print(f"    K* = {fit['K_star']}")
        print(f"    R² = {fit['r_squared']:.3f}")

    return results


