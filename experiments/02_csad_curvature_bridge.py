"""
Experiment 02: CSAD-Curvature Bridge Validation
================================================
Validates the novel contribution C2:

  CSAD_t ≈ σ_ε × √(1 − κ̄_OR(t))

And the augmented regression:

  CSAD_t = α + γ₁|R_m,t| + γ₂R²_m,t + γ₃κ̄_OR(t) + ε_t

Protocol:
  1. Run O(n) ABM at multiple κ values
  2. At each setting, compute both CSAD and mean curvature κ̄
  3. Fit CSAD = a(1 - κ̄)^b + c → test R² > 0.8
  4. Granger causality: curvature leads CSAD by 5-20 steps
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams
from geom_herd.geometry.curvature import (
    OllivierRicciCurvature, agent_graph_to_networkx, compute_geometric_metrics
)
from geom_herd.geometry.csad_bridge import (
    augmented_csad_regression, granger_causality_test,
    validate_csad_curvature_bridge, csad_curvature_theoretical,
    print_bridge_report
)
from geom_herd.utils.stylized_facts import csad_measure


def run_bridge_experiment(n_kappa_values: int = 10, n_trials: int = 3,
                          T: int = 1000, N_noise: int = 100,
                          verbose: bool = True):
    """
    Main bridge validation experiment.

    Sweeps κ from subcritical to supercritical, computing
    both CSAD and mean curvature at each setting.
    """
    n_assets = 4
    kappa_c = float(n_assets)
    kappa_values = np.linspace(0.5 * kappa_c, 1.3 * kappa_c, n_kappa_values)

    orc = OllivierRicciCurvature(alpha=0.5, method='sinkhorn')

    # Collect mean CSAD and mean curvature at each κ
    all_csad_means = []
    all_kappa_means = []
    all_csad_timeseries = []
    all_curvature_timeseries = []

    for ki, kappa in enumerate(kappa_values):
        if verbose:
            print(f"\n  κ = {kappa:.2f} (κ/κ_c = {kappa/kappa_c:.2f})  "
                  f"[{ki+1}/{n_kappa_values}]")

        trial_csads = []
        trial_curvatures = []

        for trial in range(n_trials):
            params = OnVectorABMParams(
                N_noise=N_noise, N_fund=N_noise // 10,
                n_assets=n_assets, T=T,
                kappa=kappa, kappa_dynamic=False,
                n_metropolis_steps=3,
                seed=trial * 1000 + ki * 10
            )

            model = OnVectorABM(params)
            sim = model.simulate()

            # Compute CSAD
            csad_result = csad_measure(sim['returns'])
            mean_csad = np.mean(csad_result['csad'])
            trial_csads.append(mean_csad)

            # Compute curvature on agent graph at final snapshot
            adj, _ = model.get_agent_interaction_graph()
            G = agent_graph_to_networkx(adj, threshold=0.1)

            if G.number_of_edges() > 5:
                metrics = compute_geometric_metrics(G, orc)
                mean_kappa = metrics['kappa_mean']
            else:
                mean_kappa = 0.0

            trial_curvatures.append(mean_kappa)

            if verbose:
                print(f"    Trial {trial+1}: CSAD={mean_csad:.4f}, κ̄={mean_kappa:.4f}")

        all_csad_means.append(np.mean(trial_csads))
        all_kappa_means.append(np.mean(trial_curvatures))

    csad_means = np.array(all_csad_means)
    curvature_means = np.array(all_kappa_means)

    return {
        'kappa_sweep': kappa_values,
        'kappa_c': kappa_c,
        'csad_means': csad_means,
        'curvature_means': curvature_means,
    }


def run_temporal_bridge(T: int = 2000, N_noise: int = 150,
                        verbose: bool = True):
    """
    Run a single long simulation with dynamic κ to test
    temporal Granger causality and augmented regression.
    """
    n_assets = 4
    kappa_c = float(n_assets)

    params = OnVectorABMParams(
        N_noise=N_noise, N_fund=N_noise // 10,
        n_assets=n_assets, T=T,
        kappa=0.98 * kappa_c, kappa_dynamic=True,
        kappa_mu=0.98 * kappa_c, kappa_eta=0.11,
        kappa_sigma=0.19,
        n_metropolis_steps=3,
        seed=42
    )

    model = OnVectorABM(params)
    sim = model.simulate()

    if verbose:
        print("\n  Computing CSAD time series...")

    # CSAD at each timestep
    csad_ts = np.mean(np.abs(sim['returns'] -
                              np.mean(sim['returns'], axis=1, keepdims=True)),
                       axis=1)
    r_market = np.mean(sim['returns'], axis=1)

    # For curvature time series, compute at snapshots and interpolate
    # (computing for every timestep is too expensive)
    orc = OllivierRicciCurvature(alpha=0.5, method='sinkhorn')
    snapshot_interval = 50
    snapshot_times = list(range(0, T, snapshot_interval))
    snapshot_curvatures = []

    if verbose:
        print(f"  Computing curvature at {len(snapshot_times)} snapshots...")

    for t in snapshot_times:
        # Get spin state at this time (approximate from stored snapshots)
        snap_idx = t // 100
        if snap_idx < len(sim['spin_snapshots']):
            snap = sim['spin_snapshots'][snap_idx]
            spins = snap['spins']
            active = snap['active']

            # Build adjacency
            active_spins = spins[active]
            if len(active_spins) > 5:
                dot_products = active_spins @ active_spins.T
                adj = np.maximum(dot_products, 0)
                np.fill_diagonal(adj, 0)
                adj[adj < 0.1] = 0

                G = agent_graph_to_networkx(adj, threshold=0.1)
                if G.number_of_edges() > 3:
                    metrics = compute_geometric_metrics(G, orc)
                    snapshot_curvatures.append(metrics['kappa_mean'])
                else:
                    snapshot_curvatures.append(0.0)
            else:
                snapshot_curvatures.append(0.0)
        else:
            snapshot_curvatures.append(0.0)

    # Interpolate curvature to full time series
    curvature_ts = np.interp(np.arange(T), snapshot_times[:len(snapshot_curvatures)],
                              snapshot_curvatures)

    if verbose:
        print("  Running augmented regression...")

    # Augmented regression
    regression = augmented_csad_regression(csad_ts, r_market, curvature_ts)

    if verbose:
        print("  Running Granger causality test...")

    # Granger causality
    granger = granger_causality_test(curvature_ts, csad_ts, max_lag=20)

    return {
        'csad_ts': csad_ts,
        'curvature_ts': curvature_ts,
        'r_market': r_market,
        'kappa_history': sim['kappa_history'],
        'regression': regression,
        'granger': granger
    }


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    print("\n" + "=" * 70)
    print("  GEOMHERD — EXPERIMENT 02: CSAD-CURVATURE BRIDGE")
    print("=" * 70)

    # Part A: Cross-sectional validation (sweep κ)
    print("\n  PART A: Cross-sectional CSAD vs. curvature...")
    cross_results = run_bridge_experiment(
        n_kappa_values=8, n_trials=2, T=800, N_noise=80, verbose=True
    )

    # Validate theoretical relationship
    fit = validate_csad_curvature_bridge(
        cross_results['csad_means'],
        cross_results['curvature_means']
    )

    print(f"\n  Theoretical fit: CSAD = {fit['a']:.4f} × (1-κ̄)^{fit['b']:.3f} + {fit['c']:.4f}")
    print(f"  R² = {fit['r_squared']:.4f}")
    print(f"  Bridge validated: {fit['bridge_validated']}")

    # Plot cross-sectional results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(cross_results['kappa_sweep'] / cross_results['kappa_c'],
                  cross_results['csad_means'], 'o-', color='steelblue', label='CSAD')
    axes[0].set_xlabel("κ / κ_c")
    axes[0].set_ylabel("Mean CSAD")
    axes[0].set_title("CSAD vs. Herding Propensity")
    axes[0].legend()

    axes[1].plot(cross_results['curvature_means'], cross_results['csad_means'],
                  'o', color='steelblue', markersize=8)
    # Overlay fit
    if np.isfinite(fit['a']):
        kappa_fit = np.linspace(min(cross_results['curvature_means']),
                                 max(cross_results['curvature_means']), 50)
        csad_fit = fit['a'] * np.power(np.maximum(1 - kappa_fit, 1e-10), fit['b']) + fit['c']
        axes[1].plot(kappa_fit, csad_fit, 'r-', linewidth=2,
                      label=f"Fit: a(1-κ̄)^{fit['b']:.2f}")
    axes[1].set_xlabel("Mean Curvature κ̄")
    axes[1].set_ylabel("Mean CSAD")
    axes[1].set_title(f"CSAD-Curvature Bridge (R²={fit['r_squared']:.3f})")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig("results/02a_csad_curvature_cross_section.png")
    plt.close(fig)

    # Part B: Temporal analysis
    print("\n  PART B: Temporal regression and Granger causality...")
    temporal = run_temporal_bridge(T=1500, N_noise=100, verbose=True)

    print_bridge_report(temporal['regression'], temporal['granger'], fit)

    # Plot temporal series
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(temporal['kappa_history'], color='orange', linewidth=0.5)
    axes[0].set_ylabel("κ(t)")
    axes[0].set_title("Dynamic Herding Propensity")

    axes[1].plot(temporal['curvature_ts'], color='steelblue', linewidth=0.5)
    axes[1].set_ylabel("κ̄_OR(t)")
    axes[1].set_title("Mean Ollivier-Ricci Curvature")

    axes[2].plot(temporal['csad_ts'], color='green', linewidth=0.5)
    axes[2].set_ylabel("CSAD(t)")
    axes[2].set_title("Cross-Sectional Absolute Deviation")
    axes[2].set_xlabel("Time")

    plt.tight_layout()
    fig.savefig("results/02b_temporal_bridge.png")
    plt.close(fig)

    print("\n  All plots saved to results/ directory")
    print("=" * 70)


