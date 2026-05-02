"""
Vicsek out-of-domain lead-time experiment.

Sprint 2 Priority C / paper §4.4 / app:vicsek.

Probes whether the GeomHerd agent-graph framework is overfit to financial-
herding semantics by re-running the lead-time experiment on a 2-D Vicsek
flocking substrate. Vicsek has a noise-driven order-disorder phase
transition controlled by η; below the critical noise η_c the system
spontaneously polarizes (flocking; high V_a), above η_c it remains
disordered (low V_a).

Pipeline
--------
For each (η, seed):

  1. Run a Vicsek trajectory of length T with periodic boundary, density
     ρ ≈ 1, headings updated by averaging within radius r and adding
     noise of amplitude η.
  2. At each `snap_every` step:
       - construct G_t with edges weighted by the rolling-window cosine of
         heading vectors (orientation-agreement frequency, the natural
         Vicsek analogue of action-agreement);
       - compute κ̄_OR(t) and τ_sing(t).
  3. Define the ground-truth event time τ* as the first crossing of the
     polarization order parameter V_a(t) = ‖N⁻¹ Σ_i ŵ_i(t)‖ above
     `polarization_threshold`.
  4. Compute the κ̄_OR alarm time t* using the same FPR-controlled
     k_sigma calibration used in the ABM headline.
  5. Compute the AUROC for κ̄_OR predicting τ* across the η sweep, and
     the lead-time CI relative to τ*.

Output
------
    MAGeomHerd/results/sprint_2/v35_vicsek/
        per_trajectory.json          per-(η, seed) row
        eta_sweep_summary.json       per-η aggregates (V_a, κ̄_OR, lead, AUROC)
        auroc_vs_abm.json            AUROC + 95% CI vs ABM headline 0.91
        summary.json                 gate verdict
        plots/
            order_parameter_traces.png
            kappa_bar_traces.png
            roc_at_horizon.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.abm.vicsek import VicsekModel, VicsekParams                 # noqa: E402
from common.geometry.agent_graph import (                                # noqa: E402
    AgentGraphConfig,
    agent_graph_trajectory,
)
from common.geometry.pinch_points import PinchConfig                    # noqa: E402
from common.utils.statistics import (                                    # noqa: E402
    auroc_ews,
    bca_ci,
    cluster_bootstrap_lead,
)


# =============================================================================
# Vicsek heading recorder — produces the (T, N, 2) heading-unit-vector tensor
# that Path-A-style cosine kernels can consume.
# =============================================================================


def _run_vicsek_with_history(
    params: VicsekParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step a Vicsek trajectory and capture (theta_history, position_history,
    polarization_history) at every step.

    Returns
    -------
    theta_history : (T, N) of float — agent heading at each step
    pos_history   : (T, N, 2)
    polarization  : (T,)
    """
    model = VicsekModel(params)
    T, N = params.T, params.N
    theta_h = np.zeros((T, N), dtype=np.float32)
    pos_h = np.zeros((T, N, 2), dtype=np.float32)
    pol_h = np.zeros(T, dtype=np.float32)
    for t in range(T):
        out = model.step()
        theta_h[t] = model.theta
        pos_h[t] = model.positions
        pol_h[t] = float(out["polarization"])
    return theta_h, pos_h, pol_h


def _heading_to_unit(theta: np.ndarray) -> np.ndarray:
    """Convert (T, N) headings to (T, N, 2) unit vectors."""
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1).astype(np.float32)


# =============================================================================
# Agent-graph adapter for Vicsek
# =============================================================================


def vicsek_agent_action_stream(
    theta_history: np.ndarray,
    n_bins: int = 8,
) -> np.ndarray:
    """Discretize headings into integer 'action' codes for Eq. (1) on G_t.

    Each agent's heading θ ∈ [-π, π) is mapped to one of `n_bins` bins;
    the resulting (T, N) integer stream feeds into agent_graph_trajectory
    via edge_semantic="action_corr"+edge_weight="binary", which then
    computes w_ij(t) = (1/T_w) Σ_s 1[bin(θ_i) = bin(θ_j)].

    The discretization preserves the rotational invariance of Vicsek (a
    global rotation merely shifts every bin label by the same offset, so
    pairwise agreement is invariant).
    """
    T, N = theta_history.shape
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    binned = np.digitize(theta_history, edges) - 1
    binned = np.clip(binned, 0, n_bins - 1).astype(np.int8)
    return binned


# =============================================================================
# τ* and alarm time
# =============================================================================


def vicsek_tau_star(
    polarization: np.ndarray,
    threshold: float,
    skip_initial: int = 50,
    baseline_window: int = 100,
) -> int:
    """First t > skip_initial+baseline_window at which polarization
    exceeds `threshold` and stays above for at least 5 consecutive steps."""
    T = len(polarization)
    if T <= skip_initial + baseline_window:
        return -1
    run = 0
    persist = 5
    for t in range(skip_initial + baseline_window, T):
        if polarization[t] > threshold:
            run += 1
            if run >= persist:
                return int(t - persist + 1)
        else:
            run = 0
    return -1


def kappa_bar_alarm(
    snap_times: np.ndarray,
    kappa_bar: np.ndarray,
    baseline_T: int,
    k_sigma: float,
) -> int:
    """First snapshot at which κ̄_OR exceeds μ_baseline + k_sigma·σ_baseline."""
    baseline_mask = snap_times < baseline_T
    base = kappa_bar[baseline_mask]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return -1
    mu = float(base.mean())
    sd = float(base.std() + 1e-9)
    thr = mu + k_sigma * sd
    for i in range(len(snap_times)):
        if snap_times[i] < baseline_T:
            continue
        if np.isfinite(kappa_bar[i]) and kappa_bar[i] > thr:
            return int(snap_times[i])
    return -1


# =============================================================================
# Single-trajectory worker
# =============================================================================


def _run_one_vicsek(args: dict) -> dict:
    eta = float(args["eta"])
    seed = int(args["seed"])
    params = VicsekParams(
        N=int(args["N"]),
        L=float(args["L"]),
        v0=float(args["v0"]),
        r=float(args["r"]),
        eta=eta,
        T=int(args["T"]),
        seed=seed,
    )
    theta_h, pos_h, pol_h = _run_vicsek_with_history(params)

    # Agent-graph trajectory on heading-bin actions
    actions = vicsek_agent_action_stream(theta_h, n_bins=int(args["n_bins"]))
    cfg = AgentGraphConfig(
        edge_semantic="action_corr",
        edge_weight="binary",
        window=int(args["window"]),
        sparsification="knn",
        knn_k=int(args["knn_k"]),
    )
    pinch_cfg = PinchConfig()
    traj = agent_graph_trajectory(
        actions, snap_every=int(args["snap_every"]),
        cfg=cfg, pinch_cfg=pinch_cfg,
    )

    snap_t = np.asarray(traj["snap_times"], dtype=int)
    kb = np.asarray(traj["kappa_bar"], dtype=float)

    tau_star = vicsek_tau_star(
        pol_h,
        threshold=float(args["polarization_threshold"]),
        skip_initial=int(args["skip_initial"]),
        baseline_window=int(args["baseline_window"]),
    )
    alarm_t = kappa_bar_alarm(
        snap_t, kb,
        baseline_T=int(args["skip_initial"] + args["baseline_window"]),
        k_sigma=float(args["k_sigma"]),
    )

    return {
        "eta": eta,
        "seed": seed,
        "tau_star": tau_star,
        "alarm_t": alarm_t,
        "polarization_final": float(pol_h[-100:].mean()),
        "polarization_max": float(pol_h.max()),
        "kappa_bar_at_event": (
            float(kb[np.searchsorted(snap_t, tau_star)])
            if tau_star >= 0 and tau_star < snap_t.max() else float("nan")
        ),
        "snap_times": snap_t.tolist(),
        "kappa_bar": [None if not np.isfinite(x) else float(x) for x in kb],
        "polarization": pol_h[::10].tolist(),                       # downsample
    }


# =============================================================================
# Aggregation
# =============================================================================


def _aggregate(rows: List[dict], cfg: dict, eta_critical: float) -> dict:
    """Compute per-η statistics + AUROC + lead-time CI."""
    rows = sorted(rows, key=lambda r: (r["eta"], r["seed"]))
    by_eta: Dict[float, List[dict]] = {}
    for r in rows:
        by_eta.setdefault(r["eta"], []).append(r)

    per_eta = {}
    for eta, group in by_eta.items():
        is_super = eta < eta_critical                                # ordered regime is the "cascade"
        leads = []
        for r in group:
            if r["alarm_t"] >= 0 and r["tau_star"] >= 0 and r["alarm_t"] <= r["tau_star"]:
                leads.append(r["tau_star"] - r["alarm_t"])
            else:
                leads.append(np.nan)
        leads = np.asarray(leads, dtype=float)
        cb = cluster_bootstrap_lead(leads, n_boot=int(cfg["report"]["bootstrap"]["n_boot"]))
        per_eta[float(eta)] = {
            "n_seeds": len(group),
            "supercritical": bool(is_super),
            "polarization_mean": float(np.mean([r["polarization_final"] for r in group])),
            "tau_star_det_rate": float(np.mean([r["tau_star"] >= 0 for r in group])),
            "alarm_det_rate": float(np.mean([r["alarm_t"] >= 0 for r in group])),
            "lead_time": cb,
        }

    # AUROC: y = supercritical (η < η_c), score = max(κ̄_OR(t)) over the post-baseline window
    y, scores = [], []
    for r in rows:
        y.append(1 if r["eta"] < eta_critical else 0)
        kb = np.array([x for x in r["kappa_bar"] if x is not None], dtype=float)
        scores.append(float(np.nanmax(kb)) if len(kb) and np.isfinite(np.nanmax(kb)) else 0.0)
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    auroc = auroc_ews(y, scores) if len(y) and y.min() != y.max() else float("nan")

    # AUROC CI via bootstrap
    rng = np.random.default_rng(0)
    boots = []
    n = len(y)
    for _ in range(int(cfg["report"]["bootstrap"]["n_boot"])):
        idx = rng.integers(0, n, size=n)
        yb, sb = y[idx], scores[idx]
        if yb.min() == yb.max():
            continue
        boots.append(auroc_ews(yb, sb))
    boots = np.asarray(boots)
    if len(boots) > 0:
        a_lo, a_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    else:
        a_lo, a_hi = float("nan"), float("nan")

    abm_auroc = float(cfg["report"]["abm_headline_auroc"])
    abm_auroc_lo = float(cfg["report"]["abm_headline_auroc_ci"][0])
    abm_auroc_hi = float(cfg["report"]["abm_headline_auroc_ci"][1])
    degradation = (abm_auroc - auroc) / abm_auroc if np.isfinite(auroc) else float("nan")

    gate_pass = (
        np.isfinite(auroc)
        and auroc > 0.5                                              # better than random
        and a_lo > 0.5                                               # CI excludes random
        and degradation < float(cfg["gate"]["max_degradation"])
    )

    return {
        "per_eta": per_eta,
        "auroc": float(auroc) if np.isfinite(auroc) else None,
        "auroc_ci": [a_lo, a_hi],
        "abm_headline_auroc": abm_auroc,
        "abm_headline_auroc_ci": [abm_auroc_lo, abm_auroc_hi],
        "degradation_vs_abm": float(degradation) if np.isfinite(degradation) else None,
        "gate": {
            "ci_excludes_random": bool(a_lo > 0.5),
            "degradation_under_threshold": bool(degradation < float(cfg["gate"]["max_degradation"])),
            "verdict": "PASS" if gate_pass else "FAIL",
        },
    }


# =============================================================================
# Plots
# =============================================================================


def _plot_traces(rows: List[dict], out_dir: Path) -> None:
    by_eta: Dict[float, List[dict]] = {}
    for r in rows:
        by_eta.setdefault(r["eta"], []).append(r)

    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    cmap = plt.cm.viridis
    etas = sorted(by_eta.keys())
    for i, eta in enumerate(etas):
        group = by_eta[eta]
        for r in group[:5]:                                          # first 5 seeds
            ax.plot(r["polarization"], color=cmap(i / max(len(etas) - 1, 1)),
                    alpha=0.5, lw=0.8)
        ax.plot([], [], color=cmap(i / max(len(etas) - 1, 1)), label=f"η={eta}")
    ax.set_xlabel("step (downsampled by 10)")
    ax.set_ylabel(r"polarization $V_a(t)$")
    ax.set_title("Vicsek polarization across η sweep (5 seeds per η)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "order_parameter_traces.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    for i, eta in enumerate(etas):
        group = by_eta[eta]
        for r in group[:5]:
            kb = [None if x is None else x for x in r["kappa_bar"]]
            ax.plot(r["snap_times"], kb,
                    color=cmap(i / max(len(etas) - 1, 1)),
                    alpha=0.5, lw=0.8)
        ax.plot([], [], color=cmap(i / max(len(etas) - 1, 1)), label=f"η={eta}")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$\bar\kappa_{OR}(t)$")
    ax.set_title("Vicsek κ̄_OR across η sweep")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "kappa_bar_traces.png", dpi=140)
    plt.close(fig)


# =============================================================================
# Entrypoint
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--max-trajectories", type=int, default=None,
                    help="cap trajectories for smoke-testing")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    eta_values = cfg["sweep"]["eta_values"]
    n_seeds = int(cfg["sweep"]["n_seeds_per_eta"])
    n_workers = int(cfg.get("parallel", {}).get("n_workers", 8))

    base_args = {
        "N": cfg["params"]["N"],
        "L": cfg["params"]["L"],
        "v0": cfg["params"]["v0"],
        "r": cfg["params"]["r"],
        "T": cfg["params"]["T"],
        "snap_every": cfg["snap_every"],
        "window": cfg["params"]["window"],
        "knn_k": cfg["params"]["knn_k"],
        "n_bins": cfg["params"]["n_bins"],
        "polarization_threshold": cfg["params"]["polarization_threshold"],
        "skip_initial": cfg["params"]["skip_initial"],
        "baseline_window": cfg["params"]["baseline_window"],
        "k_sigma": cfg["diagnostics"]["geomherd_kappa_bar"]["k_sigma"],
    }

    work: List[dict] = []
    for eta in eta_values:
        for s in range(n_seeds):
            w = dict(base_args)
            w["eta"] = float(eta)
            w["seed"] = int(s) + int(eta * 1000)                     # disjoint per η
            work.append(w)
    if args.max_trajectories is not None:
        work = work[:args.max_trajectories]

    print(f"[Vicsek] running {len(work)} trajectories on {n_workers} workers")
    t0 = time.time()
    rows: List[dict] = []
    if n_workers <= 1:
        for w in work:
            rows.append(_run_one_vicsek(w))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_one_vicsek, w) for w in work]
            for i, f in enumerate(as_completed(futs)):
                rows.append(f.result())
                if (i + 1) % 10 == 0:
                    print(f"  done {i + 1} / {len(work)}")
    elapsed = time.time() - t0
    print(f"[Vicsek] {len(rows)} trajectories in {elapsed:.1f}s")

    # Persist per-trajectory rows
    (out_dir / "per_trajectory.json").write_text(json.dumps(rows, indent=2))

    # Aggregate
    eta_critical = float(cfg["params"]["eta_critical"])
    agg = _aggregate(rows, cfg, eta_critical)
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2, default=str))
    (out_dir / "auroc_vs_abm.json").write_text(json.dumps({
        "auroc_vicsek": agg["auroc"],
        "auroc_vicsek_ci": agg["auroc_ci"],
        "auroc_abm_headline": agg["abm_headline_auroc"],
        "auroc_abm_headline_ci": agg["abm_headline_auroc_ci"],
        "degradation": agg["degradation_vs_abm"],
        "gate": agg["gate"],
    }, indent=2))
    (out_dir / "eta_sweep_summary.json").write_text(json.dumps(agg["per_eta"], indent=2, default=str))

    _plot_traces(rows, plot_dir)

    print("=" * 72)
    print(f"  Vicsek lead-time verdict: {agg['gate']['verdict']}")
    print(f"    AUROC               : {agg['auroc']:.3f}  CI {agg['auroc_ci']}")
    print(f"    ABM headline AUROC  : {agg['abm_headline_auroc']:.3f}  CI {agg['abm_headline_auroc_ci']}")
    print(f"    degradation         : {agg['degradation_vs_abm']:.3f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
