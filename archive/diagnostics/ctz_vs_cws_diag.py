#!/usr/bin/env python3
"""
ctz_vs_cws_diag.py — Fix E

Diagnose why CTZ shows zero signal in all ORC-based diagnostics
(τ_sing 0/9, κ_bar 0/9, tessera 0/9) while CWS shows τ_sing 7/9.

Two possible explanations:
  (A) CTZ ABM's per-step group-shuffle mechanism makes windowed action
      correlation behave like noise (no temporal structure → no herding
      signature in agent graph)
  (B) Quick mode N=80 is too small for CTZ to enter herding regime

This script runs ONE trajectory of each substrate at sweep=2.5 (the most
super-critical condition) and compares:
  - Action stream temporal correlation structure
  - Windowed action-correlation matrix W at t=200, t=600, t=900
  - Agent graph |E| at those times
  - kappa_bar(t), kappa_p(t) trajectories

Output: stdout summary + saved plot to ctz_vs_cws_diag.png

Decision rule:
  - If CTZ's W matrix at t=900 looks like random noise (off-diag near 0,
    no block structure) while CWS's W shows clear block structure
    → root cause is (A), CTZ is fundamentally unsuitable for our framework
  - If CTZ's W shows structure but kappa_bar doesn't change much
    → root cause is something else (likely sparsification or quick-N)

Usage:
    python ctz_vs_cws_diag.py
"""

from __future__ import annotations
import sys
import time
from pathlib import Path

# Locate repo root
HERE = Path(__file__).resolve().parent
for cand in [HERE, HERE.parent, HERE.parent.parent, Path.cwd()]:
    if (cand / "common" / "geometry" / "agent_graph.py").exists():
        sys.path.insert(0, str(cand))
        break
else:
    print("[ERROR] could not locate repo. Run from inside geom-herd-traders-1.")
    sys.exit(3)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.geometry.agent_graph import (
    AgentGraphConfig,
    agent_graph_trajectory,
)
from common.geometry.ollivier_ricci import OllivierRicciCurvature
from common.geometry.pinch_points import PinchConfig


# ============================================================================
# Build one trajectory of each substrate under sweep=2.5
# ============================================================================

T = 1000
N_CWS = 60
N_CTZ = 80
SWEEP = 2.5
SEED = 42


def build_cws_trajectory():
    """Run OnVectorABM with kappa ramped to 2.5 * kappa_c."""
    from common.abm.cividino_sornette import OnVectorABM, OnVectorABMParams
    n_assets = 4
    p = OnVectorABMParams(
        N_noise=N_CWS, N_fund=6, n_assets=n_assets, T=T,
        kappa_dynamic=False, snapshot_every=10, seed=SEED,
    )
    model = OnVectorABM(p)
    kappa_c = float(n_assets)
    s_base, s_post, baseline_T = 0.6, 1.3 * SWEEP / 1.3, 250
    for t in range(T):
        if t < baseline_T:
            model.kappa_t = s_base * kappa_c
        else:
            frac = min(1.0, (t - baseline_T) / max(T - baseline_T, 1))
            model.kappa_t = (s_base + (s_post - s_base) * frac) * kappa_c
        model._step_timestep(t)
    actions = np.asarray(model.action_history)
    return {"actions": actions, "N": N_CWS, "kind": "cws"}


def build_ctz_trajectory():
    """Run ChenAsymmetricABM with max_group_size scaled by 2.5."""
    from common.abm.chen2013 import ChenAsymmetricABM, ChenABMParams
    base_cap = 50
    new_cap = max(5, int(round(base_cap * SWEEP)))
    p = ChenABMParams(
        N=N_CTZ, p=0.0154, a=1.0, DR=3, M=150, horizon_exponent=1.12,
        max_group_size=new_cap, n_assets=4, T=T, seed=SEED,
    )
    model = ChenAsymmetricABM(p)
    for t in range(T):
        model._step_timestep(t)
    actions = np.asarray(model.action_history)
    return {"actions": actions, "N": N_CTZ, "kind": "ctz"}


# ============================================================================
# Diagnostics
# ============================================================================

def action_temporal_corr(actions, agent_id, max_lag=30):
    """Auto-correlation of one agent's action stream at lags 0..max_lag.
    Independent agents → close to 0 for lag >= 1.
    Persistent agents → decays slowly."""
    a = actions[:, agent_id].astype(float)
    a = a - a.mean()
    var = a.var()
    if var < 1e-12:
        return np.zeros(max_lag + 1)
    out = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        if k == 0:
            out[k] = 1.0
        else:
            out[k] = (a[:-k] * a[k:]).mean() / var
    return out


def windowed_action_corr_matrix(actions, t, window=100):
    """Pairwise windowed action-agreement matrix at time t.
    Shape (N, N). Diagonal = 1.0 by construction."""
    start = max(0, t - window + 1)
    aw = actions[start:t + 1]   # (window, N)
    Tw, N = aw.shape
    # Normalized [-1,0,+1] match → fraction agreement
    W = np.zeros((N, N), dtype=float)
    for i in range(N):
        for j in range(i, N):
            agree = float(np.mean(aw[:, i] == aw[:, j]))
            W[i, j] = W[j, i] = agree
    return W


def summarize_W(W):
    """Print a summary of the windowed action-corr matrix."""
    N = W.shape[0]
    off = W[np.triu_indices(N, k=1)]
    return {
        "off_diag_mean": float(off.mean()),
        "off_diag_std":  float(off.std()),
        "off_diag_max":  float(off.max()),
        "off_diag_p99":  float(np.percentile(off, 99)),
        "frac_above_05": float((off > 0.5).mean()),
        "frac_above_07": float((off > 0.7).mean()),
    }


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 72)
    print("CTZ vs CWS — agent-graph signal diagnostic")
    print("=" * 72)
    print(f"  T = {T}, sweep = {SWEEP}, seed = {SEED}")
    print(f"  CWS N_noise = {N_CWS}, CTZ N = {N_CTZ}")
    print()

    # Build both trajectories
    print("Simulating CWS ...")
    t0 = time.perf_counter()
    cws = build_cws_trajectory()
    print(f"  done in {time.perf_counter() - t0:.1f} s")

    print("Simulating CTZ ...")
    t0 = time.perf_counter()
    ctz = build_ctz_trajectory()
    print(f"  done in {time.perf_counter() - t0:.1f} s")
    print()

    # Sanity: action distribution
    print("─" * 72)
    print("Action distribution (over all (t, agent) pairs)")
    print("─" * 72)
    for label, d in [("CWS", cws), ("CTZ", ctz)]:
        a = d["actions"]
        unique, counts = np.unique(a, return_counts=True)
        total = a.size
        dist = {int(u): float(c / total) for u, c in zip(unique, counts)}
        print(f"  {label}: shape={a.shape}  dist={dist}")
    print()

    # Per-agent action persistence (auto-correlation lag 1 + 5 + 10)
    print("─" * 72)
    print("Per-agent action auto-correlation (mean over agents)")
    print("─" * 72)
    print(f"  {'lag':>6} {'CWS':>10} {'CTZ':>10}")
    for lag in [1, 2, 5, 10, 20]:
        cws_avg = np.mean([
            action_temporal_corr(cws["actions"], i, max_lag=lag)[lag]
            for i in range(min(20, cws["N"]))
        ])
        ctz_avg = np.mean([
            action_temporal_corr(ctz["actions"], i, max_lag=lag)[lag]
            for i in range(min(20, ctz["N"]))
        ])
        print(f"  {lag:>6d} {cws_avg:>+10.4f} {ctz_avg:>+10.4f}")
    print()
    print("  Interpretation: lag-1 auto-corr near 0 means each agent's")
    print("  next action is independent of prev — windowed correlation")
    print("  with neighbors will then be ~baseline frequency. If CTZ's")
    print("  lag-1 is ~0, root cause (A) is confirmed.")
    print()

    # Windowed action-corr matrix at 3 timepoints
    print("─" * 72)
    print("Windowed action-corr matrix W (window=100) — off-diagonal stats")
    print("─" * 72)
    print(f"  {'time':>6} {'substrate':>10} {'mean':>8} {'std':>8} {'max':>8} "
          f"{'p99':>8} {'>0.5':>8} {'>0.7':>8}")
    for t in [200, 500, 900]:
        for label, d in [("CWS", cws), ("CTZ", ctz)]:
            W = windowed_action_corr_matrix(d["actions"], t, window=100)
            s = summarize_W(W)
            print(f"  {t:>6d} {label:>10s} "
                  f"{s['off_diag_mean']:>8.3f} {s['off_diag_std']:>8.3f} "
                  f"{s['off_diag_max']:>8.3f} {s['off_diag_p99']:>8.3f} "
                  f"{s['frac_above_05']:>8.3f} {s['frac_above_07']:>8.3f}")
    print()
    print("  Interpretation:")
    print("    - With 3 actions {-1,0,+1}, baseline expected agreement ≈ 1/3")
    print("    - CWS at t=900 super-critical: expect off_diag_mean > 0.5")
    print("    - CTZ at t=900: if off_diag_mean stays near 0.33, no agent-pair")
    print("      structure is forming → confirms root cause (A)")
    print()

    # Agent graph + kappa_bar trajectory
    print("─" * 72)
    print("Agent graph trajectory — kappa_bar(t), |E|(t)")
    print("─" * 72)
    cfg = AgentGraphConfig(
        edge_semantic="action_corr", edge_weight="binary", window=100,
        sparsification="knn", knn_k=10,
    )
    orc = OllivierRicciCurvature()
    pcfg = PinchConfig()

    print("  CWS trajectory ...")
    cws_traj = agent_graph_trajectory(cws["actions"], snap_every=100,
                                       cfg=cfg, orc=orc, pinch_cfg=pcfg)
    print("  CTZ trajectory ...")
    ctz_traj = agent_graph_trajectory(ctz["actions"], snap_every=100,
                                       cfg=cfg, orc=orc, pinch_cfg=pcfg)

    print()
    print(f"  {'time':>6} {'CWS κ̄':>12} {'CWS |E|':>10} "
          f"{'CTZ κ̄':>12} {'CTZ |E|':>10}")
    for i, t_snap in enumerate(cws_traj["snap_times"]):
        cws_k = cws_traj["kappa_bar"][i]
        cws_e = cws_traj["n_edges"][i]
        ctz_k = ctz_traj["kappa_bar"][i] if i < len(ctz_traj["snap_times"]) else np.nan
        ctz_e = ctz_traj["n_edges"][i] if i < len(ctz_traj["snap_times"]) else 0
        print(f"  {int(t_snap):>6d} {cws_k:>+12.4f} {int(cws_e):>10d} "
              f"{ctz_k:>+12.4f} {int(ctz_e):>10d}")
    print()

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.plot(cws_traj["snap_times"], cws_traj["kappa_bar"], "o-", label="CWS")
    ax.plot(ctz_traj["snap_times"], ctz_traj["kappa_bar"], "s-", label="CTZ")
    ax.axvline(250, color="grey", linestyle="--", label="baseline_T")
    ax.set_xlabel("simulation step t")
    ax.set_ylabel("κ̄_OR (mean Ollivier-Ricci curvature)")
    ax.set_title("Agent-graph mean curvature trajectory")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(cws_traj["snap_times"], cws_traj["kappa_p"], "o-", label="CWS")
    ax.plot(ctz_traj["snap_times"], ctz_traj["kappa_p"], "s-", label="CTZ")
    ax.axvline(250, color="grey", linestyle="--")
    ax.set_xlabel("simulation step t")
    ax.set_ylabel("κ_p (pinch-point min curvature)")
    ax.set_title("Pinch-point κ_p trajectory")
    ax.set_ylim(-0.6, 0.6)
    ax.legend()
    ax.grid(alpha=0.3)

    # W matrix heatmap at t=900
    ax = axes[1, 0]
    W_cws = windowed_action_corr_matrix(cws["actions"], 900, window=100)
    im = ax.imshow(W_cws, cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_title(f"CWS windowed action-corr W at t=900\n"
                 f"off-diag mean={W_cws[np.triu_indices(W_cws.shape[0], k=1)].mean():.3f}")
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 1]
    W_ctz = windowed_action_corr_matrix(ctz["actions"], 900, window=100)
    im = ax.imshow(W_ctz, cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_title(f"CTZ windowed action-corr W at t=900\n"
                 f"off-diag mean={W_ctz[np.triu_indices(W_ctz.shape[0], k=1)].mean():.3f}")
    plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    out_png = "ctz_vs_cws_diag.png"
    plt.savefig(out_png, dpi=120)
    print(f"  Plot saved to {out_png}")
    print()

    # Final verdict
    print("=" * 72)
    print("VERDICT")
    print("=" * 72)
    cws_W900 = W_cws[np.triu_indices(W_cws.shape[0], k=1)]
    ctz_W900 = W_ctz[np.triu_indices(W_ctz.shape[0], k=1)]
    cws_off_mean = cws_W900.mean()
    ctz_off_mean = ctz_W900.mean()
    cws_kappa_drift = (cws_traj["kappa_bar"][-1] - cws_traj["kappa_bar"][:3].mean()
                        if len(cws_traj["kappa_bar"]) > 3 else 0.0)
    ctz_kappa_drift = (ctz_traj["kappa_bar"][-1] - ctz_traj["kappa_bar"][:3].mean()
                        if len(ctz_traj["kappa_bar"]) > 3 else 0.0)

    print(f"  CWS off-diag W mean at t=900 = {cws_off_mean:.3f}")
    print(f"  CTZ off-diag W mean at t=900 = {ctz_off_mean:.3f}")
    print(f"  baseline (independent agents) = ~0.33")
    print()
    print(f"  CWS κ̄ drift (final − initial) = {cws_kappa_drift:+.4f}")
    print(f"  CTZ κ̄ drift (final − initial) = {ctz_kappa_drift:+.4f}")
    print()

    if ctz_off_mean < 0.40 and abs(ctz_kappa_drift) < 0.05:
        print("  ✗ ROOT CAUSE (A) CONFIRMED:")
        print("    CTZ action stream lacks pairwise temporal structure even in")
        print("    super-critical regime. Chen 2015's per-step group-shuffle is")
        print("    incompatible with our windowed agent-graph framework.")
        print()
        print("  RECOMMENDATION:")
        print("    Drop CTZ from §4.1 dual-substrate. Replace with either:")
        print("    (1) Cont-Bouchaud (already in your codebase: common/abm/cont_bouchaud.py)")
        print("    (2) A modified Chen variant with persistent group memory")
        print("    (3) Keep CTZ only as appendix sensitivity, reframe §4.1 as")
        print("        single-substrate (CWS) with cross-substrate Vicsek for")
        print("        robustness.")
    elif ctz_off_mean < 0.40 and abs(ctz_kappa_drift) >= 0.05:
        print("  ⚠ MIXED SIGNAL: CTZ W-matrix lacks block structure but κ̄ does drift.")
        print("    Could be an artifact of small-N (80) sparse graph noise.")
        print("    Try N=200 to disambiguate.")
    elif ctz_off_mean >= 0.40 and abs(ctz_kappa_drift) < 0.05:
        print("  ⚠ CTZ has W-matrix structure but κ̄ doesn't move.")
        print("    Likely sparsification artifact (knn=10 too aggressive).")
        print("    Try knn_k=20 or threshold=0.7 sparsification.")
    else:
        print("  ✓ CTZ shows both W structure AND κ̄ drift in super-critical regime.")
        print("    Then why are τ_sing/κ_bar diagnostics firing 0/9?")
        print("    Suspect: detector threshold or quick-mode N. Try repeat with N=200.")


if __name__ == "__main__":
    main()
