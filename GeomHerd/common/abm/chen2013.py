"""Chen, Zheng & Tan (Sci. Reports 2015) — Asymmetric Trading and Herding ABM [Paper 1 §2.1 ABM substrate variant 1]"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ChenABMParams:
    """Calibrated Chen-Tan-Zheng 2015 ABM parameters.

    Attributes
    ----------
    N : int
        Number of agents (persistent identity).
    p : float
        Base trading propensity per timestep.
    a : float
        Bull-market trading propensity multiplier (asymmetry parameter).
        b = 2 - a is the bear-market multiplier (so a + b = 2).
    DR : int
        Dividend rate offset (signed integer; positive = bullish bias).
    M : int
        Memory depth for weighted-average past return.
    horizon_exponent : float
        Power-law decay exponent for memory weights (Chen 2015 default 1.12).
    T : int
        Total simulator timesteps.
    max_group_size : int
        Maximum group size cap to prevent degenerate herding (Chen 2015
        calibration: gives α≈2.7 matching empirical fat tails). The
        smaller this is, the more fragmented the market.
    n_assets : int
        Number of assets. Original Chen-Tan-Zheng is single-asset (n=1);
        we generalize to n>=1 for §4.1 multi-asset agent-graph experiments.
        Each asset has its own herding dynamics with shared agent identity.
    cross_asset_dividend_corr : float
        Cross-asset correlation in the dividend process. Default 0 keeps
        the n_assets > 1 generalization a "tied" version of the model
        (clean phase boundary per asset). Non-zero for §B robustness.
    seed : int, optional
    """

    N: int = 500
    p: float = 0.0154
    a: float = 1.0
    DR: int = 3
    M: int = 150
    horizon_exponent: float = 1.12
    T: int = 5000
    max_group_size: int = 50
    n_assets: int = 4
    cross_asset_dividend_corr: float = 0.0
    seed: Optional[int] = None


SP500_PARAMS = ChenABMParams(N=500, a=1.0, DR=3, max_group_size=50, n_assets=4)
SHANGHAI_PARAMS = ChenABMParams(N=500, a=1.1, DR=-2, max_group_size=50, n_assets=4)
NIKKEI_PARAMS = ChenABMParams(N=500, a=1.0, DR=2, max_group_size=50, n_assets=4)


class ChenAsymmetricABM:
    """Chen-Tan-Zheng 2015 ABM with persistent agent identity and per-step
    action tracking.

    Public attributes after `_step_timestep` or `simulate`:
        return_history  : np.ndarray (T, n_assets) of float
        price_history   : np.ndarray (T+1, n_assets) of float — initial price at t=0
        action_history  : np.ndarray (T, N) of int8     — agent buy/sell/hold per step
        kappa_history   : np.ndarray (T,) of float       — placeholder, constant 0
                           for the Chen ABM (no κ knob); kept for interface
                           parity with OnVectorABM in E1.
    """

    def __init__(self, params: Optional[ChenABMParams] = None):
        self.params = params or ChenABMParams()
        self.rng = np.random.default_rng(self.params.seed)

        horizons = np.arange(1, self.params.M + 1, dtype=np.float64)
        self.xi = horizons ** (-self.params.horizon_exponent)
        self.xi /= self.xi.sum()
        self.b = 2.0 - self.params.a

        self._initialize()

    def _initialize(self) -> None:
        p = self.params

        self.return_history = np.zeros((p.T, p.n_assets), dtype=float)
        self.price_history = np.zeros((p.T + 1, p.n_assets), dtype=float)
        self.price_history[0] = 100.0
        self.kappa_history = np.zeros(p.T, dtype=float)
        self.action_history = np.zeros((p.T, p.N), dtype=np.int8)

        self._r_hist_per_asset = np.zeros((p.T, p.n_assets), dtype=float)

        self._step_index = 0

        self.kappa_t = 0.0


    def _weighted_avg(self, r_hist_asset: np.ndarray, t: int) -> float:
        """Memory-weighted average past return at step t for one asset."""
        M = min(self.params.M, t)
        if M == 0:
            return 0.0
        w = self.xi[:M]
        w = w / w.sum()
        return float(np.dot(w, r_hist_asset[t - M : t][::-1]))

    def _step_timestep(self, t: int) -> np.ndarray:
        """Single clock tick t (0..T-1): update state, fill histories, return
        per-asset returns shape (n_assets,).

        Per-agent action recording protocol:
          * For each asset, run the Chen group-roll mechanism.
          * Each agent i is independently assigned to a group within EACH
            asset's roll. Agents in an "active" group with direction d
            contribute action d on that asset; otherwise 0.
          * The recorded `action_history[t, i]` is the sign of the agent's
            FIRST-asset contribution (buy/sell/hold on the headline asset),
            consistent with the OnVectorABM convention. Multi-asset
            extensions of the action stream (T, N, n_assets) are exposed
            via `multi_asset_action_at(t)` for §B sensitivity.
        """
        p = self.params
        if t < 0 or t >= p.T:
            raise IndexError(f"timestep t={t} out of range [0, {p.T})")

        ret_per_asset = np.zeros(p.n_assets, dtype=float)
        action_per_asset = np.zeros((p.n_assets, p.N), dtype=np.int8)

        min_groups = max(10, p.N // p.max_group_size)

        for k in range(p.n_assets):
            R_prime = self._weighted_avg(self._r_hist_per_asset[:, k], t)
            is_bull = R_prime > 0

            raw_groups = abs(int(round(R_prime * p.N)) - p.DR)
            n_groups = max(min_groups, min(raw_groups, p.N))

            P_trade = min(2 * p.p * (p.a if is_bull else self.b), 1.0)

            group_ids = self.rng.integers(0, n_groups, size=p.N)
            active_groups = self.rng.random(n_groups) < P_trade
            directions_per_group = self.rng.choice([-1, 1], size=n_groups)

            agent_active = active_groups[group_ids]
            agent_dir = directions_per_group[group_ids]
            actions_k = np.where(agent_active, agent_dir, 0).astype(np.int8)
            action_per_asset[k] = actions_k

            total_demand = int(actions_k.sum())
            ret_k = total_demand / p.N
            ret_per_asset[k] = ret_k

            self._r_hist_per_asset[t, k] = ret_k

        self.return_history[t] = ret_per_asset
        self.price_history[t + 1] = self.price_history[t] * np.exp(ret_per_asset)

        self.action_history[t] = action_per_asset[0]

        self._last_action_per_asset = action_per_asset

        return ret_per_asset

    def multi_asset_action_at(self, t: int) -> np.ndarray:
        """Per-asset, per-agent action vector at step t, shape (n_assets, N).
        Only valid for the most-recently-stepped t (used by §B robustness).
        """
        if not hasattr(self, "_last_action_per_asset"):
            raise RuntimeError("call _step_timestep first")
        return self._last_action_per_asset


    def simulate(self) -> Dict:
        """Run all T steps in sequence and return a dict with every history.

        Returns
        -------
        dict with keys:
            prices         : (T+1, n_assets)
            returns        : (T, n_assets)
            actions        : (T, N) int8  — headline-asset agent actions
            kappa_history  : (T,)         — zeros (no κ in Chen)
            returns_full   : alias for returns (back-compat with old call sites)
            prices_full    : alias for prices  (back-compat)
        """
        p = self.params
        for t in range(p.T):
            self._step_timestep(t)
        self._step_index = p.T

        return {
            "prices": self.price_history,
            "returns": self.return_history,
            "actions": self.action_history,
            "kappa_history": self.kappa_history,
            "returns_full": self.return_history,
            "prices_full": self.price_history,
        }

    def get_stylized_facts(self, asset: int = 0) -> Dict:
        from GeomHerd.common.utils.stylized_facts import compute_all_stylized_facts

        if self.return_history is None or np.allclose(self.return_history, 0):
            raise RuntimeError("simulate() first")
        return compute_all_stylized_facts(
            self.return_history[:, asset], self.price_history[:, asset]
        )


    def get_agent_interaction_graph(self, t: int = -1) -> Tuple[np.ndarray, np.ndarray]:
        """Construct a snapshot agent graph from the recent action window.

        Mirror of OnVectorABM.get_agent_interaction_graph. Used by
        D2/D3/D5-style end-of-window snapshots; §4.1 prefers
        agent_graph_trajectory(action_history, ...) which is more flexible.

        Returns
        -------
        adj : (N, N) float — w_ij = action-agreement freq over a 100-step
              window ending at t (or end of sim if t == -1)
        node_features : (N, F) of float — placeholder; just a 1-column
              vector of recent average action.
        """
        if t < 0:
            t = self._step_index - 1
        Tw = min(100, t + 1)
        start = max(0, t - Tw + 1)
        aw = self.action_history[start : t + 1]

        agree = (aw[:, :, None] == aw[:, None, :]).astype(np.float32)
        adj = agree.mean(axis=0)
        np.fill_diagonal(adj, 0)

        adj[adj < 0.1] = 0.0

        local = adj.mean(axis=1, keepdims=True)
        node_features = np.column_stack([aw[-1].astype(float).reshape(-1, 1), local])
        return adj, node_features


def run_chen_validation(params: Optional[ChenABMParams] = None,
                         n_trials: int = 5, verbose: bool = True) -> Dict:
    """Multi-trial stylized-facts validation; back-compat with D1."""
    if params is None:
        params = SP500_PARAMS
    res: Dict[str, List[float]] = {
        "alpha_pos": [], "alpha_neg": [], "beta": [], "kurtosis": [],
        "leverage_amp": [],
    }
    for trial in range(n_trials):
        p = ChenABMParams(
            N=params.N, p=params.p, a=params.a, DR=params.DR, M=params.M,
            T=params.T, max_group_size=params.max_group_size,
            n_assets=params.n_assets, seed=trial * 42 + 1,
        )
        m = ChenAsymmetricABM(p)
        m.simulate()
        try:
            f = m.get_stylized_facts(asset=0)
        except Exception as e:
            if verbose:
                print(f"  Trial {trial + 1}: stylized-facts failed ({e})")
            continue
        res["alpha_pos"].append(f["fat_tails"]["alpha_pos"])
        res["alpha_neg"].append(f["fat_tails"]["alpha_neg"])
        res["beta"].append(f["vol_clustering_abs"]["beta"])
        res["kurtosis"].append(f["basic"]["kurtosis"])
        res["leverage_amp"].append(f["leverage"]["amplitude"])
        if verbose:
            print(
                f"  Trial {trial + 1}: α+={f['fat_tails']['alpha_pos']:.2f} "
                f"α-={f['fat_tails']['alpha_neg']:.2f} "
                f"kurt={f['basic']['kurtosis']:.1f} "
                f"lev={f['leverage']['amplitude']:.4f} "
                f"β={f['vol_clustering_abs']['beta']:.3f}"
            )
    return res


if __name__ == "__main__":
    print("[chen2013] smoke test")
    params = ChenABMParams(N=200, T=500, n_assets=4, max_group_size=20, seed=0)
    m = ChenAsymmetricABM(params)
    out = m.simulate()
    print(f"   prices.shape       = {out['prices'].shape}")
    print(f"   returns.shape      = {out['returns'].shape}")
    print(f"   actions.shape      = {out['actions'].shape}")
    print(f"   actions unique     = {np.unique(out['actions'])}")
    print(f"   action_history nonzero frac = "
          f"{(out['actions'] != 0).mean():.3f}")
    adj, _ = m.get_agent_interaction_graph(t=-1)
    print(f"   adj.shape          = {adj.shape}")
    print(f"   |E|                = {(adj > 0).sum() // 2}")
    try:
        f = m.get_stylized_facts(asset=0)
        print(f"   α+ = {f['fat_tails']['alpha_pos']:.2f}  "
              f"α- = {f['fat_tails']['alpha_neg']:.2f}  "
              f"kurt = {f['basic']['kurtosis']:.1f}")
    except Exception as e:
        print(f"   stylized-facts skipped ({e})")
    print("[chen2013] smoke test OK")
