"""
D5 — Pinch-point first-passage as early warning  (Paper 1 §5; Fig 3; Table 2)

THE OPERATIONAL HEADLINE OF PAPER 1.

Purpose
-------
Show that τ_sing — first-passage time of pinch-point curvature past an
adaptive threshold — leads downstream coordination spikes (volatility /
CSAD) by 8-24 simulator steps, with multi-seed BCa CI.

Procedure
---------
1. For each seed (target ≥ 50; quick mode = 5):
     * Run the O(n) ABM with a deliberate kappa ramp:
         baseline_window:        s = 0.6 (well subcritical)
         ramp:                   s linearly → 1.3 (post-stress)
     * Define event_onset = first time |R_m(t)| exceeds 3·σ_baseline
       (volatility spike).
     * Compute κ_p(t) on the agent interaction graph at every snapshot.
     * Feed to TauSingDetector with baseline_window pre-stress steps.
     * Record alarm time and lead = event_onset - alarm.

2. Cluster bootstrap (seed-level) on lead times.
3. AUROC for early-warning detection at horizon k ∈ {8, 16, 24}.
4. Compare against baselines:
     * rolling variance (Carpenter-Brock 2006)
     * lag-1 AR(1) (Dakos 2012)
     * raw CSAD threshold

Headline numbers:
  median lead ∈ [8, 24]
  detection rate > 70%
  AUROC > 0.85 vs IAAFT surrogate null

Outputs
-------
  results/D5/lead_times_per_seed.npy
  results/D5/alarm_event_times.npz
  results/D5/auroc_summary.json
  results/D5/baseline_comparison.json
  results/D5/cluster_bootstrap.json
  results/D5/rliable_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import networkx as nx
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.abm import OnVectorABM, OnVectorABMParams
from common.geometry import (
    OllivierRicciCurvature,
    agent_graph_to_networkx,
    compute_geometric_metrics,
    detect_pinch_points,
    PinchConfig,
    TauSingDetector,
    multi_seed_lead_times,
)
from common.utils import (
    csad_measure,
    cluster_bootstrap_lead,
    auroc_ews,
    vus_roc,
    arl0,
    rolling_kendall_tau,
    paired_bootstrap_test,
    iaaft_surrogate,
)


# =============================================================================
# Single-seed runner
# =============================================================================

def kappa_ramp(t: int, T: int, baseline_T: int, s_base: float = 0.6,
               s_post: float = 1.3, n_assets: int = 4) -> float:
    """Linear ramp in s after baseline window."""
    kappa_c = float(n_assets)
    if t < baseline_T:
        return s_base * kappa_c
    frac = min(1.0, (t - baseline_T) / max(T - baseline_T, 1))
    return (s_base + (s_post - s_base) * frac) * kappa_c


def detect_event_onset(returns: np.ndarray, baseline_T: int, k_sigma: float = 3.0) -> int:
    """Find first time |R_m| exceeds k·σ_baseline after the baseline window."""
    rm = np.mean(returns, axis=1) if returns.ndim > 1 else returns
    base = rm[:baseline_T]
    sigma = float(np.std(base[np.isfinite(base)]) + 1e-12)
    threshold = k_sigma * sigma
    for t in range(baseline_T, len(rm)):
        if abs(rm[t]) > threshold:
            return t
    return -1  # no event


def run_one_seed(seed: int, T: int = 1500, baseline_T: int = 300,
                 N_noise: int = 150, n_assets: int = 4,
                 snap_every: int = 10) -> Dict:
    """One D5 seed.

    Manual stepping so we can inject a kappa ramp.
    """
    kappa_c = float(n_assets)
    params = OnVectorABMParams(
        N_noise=N_noise, N_fund=N_noise // 10, n_assets=n_assets,
        T=T, kappa=0.6 * kappa_c, kappa_dynamic=False, seed=seed,
    )
    model = OnVectorABM(params)
    # Override per-step kappa
    snap_times: List[int] = []
    kappa_p_traj: List[float] = []
    snap_kbar: List[float] = []
    snap_var_kappa: List[float] = []
    for t in range(T):
        model.kappa_t = kappa_ramp(t, T, baseline_T, n_assets=n_assets)
        model._step_timestep(t)
        if t % snap_every == 0:
            adj, _ = model.get_agent_interaction_graph()
            G = agent_graph_to_networkx(adj, threshold=0.05)
            if G.number_of_edges() > 0:
                metrics = compute_geometric_metrics(G)
                _, kp = detect_pinch_points(G, metrics["full_curvatures"])
                kappa_p_traj.append(kp)
                snap_kbar.append(metrics["kappa_mean"])
                snap_var_kappa.append(metrics["kappa_var"])
                snap_times.append(t)
    model._step_index = T

    returns = model.return_history
    event_t = detect_event_onset(returns, baseline_T, k_sigma=3.0)

    return {
        "seed": seed,
        "snap_times": np.asarray(snap_times),
        "kappa_p": np.asarray(kappa_p_traj),
        "kappa_bar": np.asarray(snap_kbar),
        "kappa_var": np.asarray(snap_var_kappa),
        "returns": returns,
        "event_t": event_t,
        "baseline_T": baseline_T,
    }


# =============================================================================
# Baselines (rolling variance, AR(1), CSAD)
# =============================================================================

def baseline_rolling_variance(returns: np.ndarray, baseline_T: int,
                              window: int = 30, k_sigma: float = 3.0) -> int:
    """Rolling-variance EWS (Carpenter-Brock 2006). Alarm when rolling variance
    exceeds baseline mean + k·std_baseline."""
    rm = np.mean(returns, axis=1) if returns.ndim > 1 else returns
    var = np.array([np.var(rm[max(0, t-window):t]) for t in range(len(rm))])
    base = var[:baseline_T]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return -1
    threshold = base.mean() + k_sigma * base.std()
    for t in range(baseline_T, len(var)):
        if var[t] > threshold:
            return t
    return -1


def baseline_ar1(returns: np.ndarray, baseline_T: int, window: int = 50) -> int:
    """AR(1) EWS (Dakos 2012): rolling lag-1 autocorrelation crossing 0.5."""
    rm = np.mean(returns, axis=1) if returns.ndim > 1 else returns
    rho = np.full(len(rm), np.nan)
    for t in range(window, len(rm)):
        seg = rm[t-window:t]
        if np.std(seg) < 1e-9:
            continue
        rho[t] = float(np.corrcoef(seg[:-1], seg[1:])[0, 1])
    base = rho[:baseline_T]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return -1
    threshold = base.mean() + 3.0 * base.std()
    threshold = min(0.7, max(threshold, 0.3))
    for t in range(baseline_T, len(rho)):
        if np.isfinite(rho[t]) and rho[t] > threshold:
            return t
    return -1


def baseline_csad(returns: np.ndarray, baseline_T: int, k_sigma: float = 3.0) -> int:
    """Raw CSAD threshold baseline."""
    csad = csad_measure(returns)["csad"]
    base = csad[:baseline_T]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return -1
    threshold = base.mean() + k_sigma * base.std()
    for t in range(baseline_T, len(csad)):
        if csad[t] > threshold:
            return t
    return -1


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Paper 1 D5 — τ_sing EWS, multi-seed.")
    ap.add_argument("--out-dir", default="archive/results/D_series_legacy/D5", type=str)
    ap.add_argument("--n-seeds", default=30, type=int,
                    help="Number of seeds. Paper target: 50+.")
    ap.add_argument("--N-noise", default=150, type=int)
    ap.add_argument("--T", default=1500, type=int)
    ap.add_argument("--baseline-T", default=300, type=int)
    ap.add_argument("--snap-every", default=10, type=int)
    ap.add_argument("--quick", action="store_true",
                    help="Tiny smoke run (5 seeds, T=400).")
    args = ap.parse_args()

    if args.quick:
        args.n_seeds = 3
        args.N_noise = 50
        args.T = 250
        args.baseline_T = 60
        args.snap_every = 5

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print(f"[D5] running n_seeds={args.n_seeds}, T={args.T}, baseline_T={args.baseline_T}")
    seed_results: List[Dict] = []
    for s in range(args.n_seeds):
        res = run_one_seed(
            seed=s * 7 + 1, T=args.T, baseline_T=args.baseline_T,
            N_noise=args.N_noise, snap_every=args.snap_every,
        )
        seed_results.append(res)
        n_snap = len(res["kappa_p"])
        finite_kp = res["kappa_p"][np.isfinite(res["kappa_p"])]
        kp_min = float(np.min(finite_kp)) if len(finite_kp) else float("nan")
        print(f"   seed={s:>2}  snaps={n_snap}  "
              f"min(κ_p)={kp_min:+.3f}  event_t={res['event_t']}")

    # ── Build (S, T_snap) trajectories aligned by snapshot time ─────────────
    # Snapshot grids may differ slightly; use the most common grid.
    Ts = [r["kappa_p"].shape[0] for r in seed_results]
    T_snaps = int(np.median(Ts))
    kappa_p_arr = np.full((args.n_seeds, T_snaps), np.nan)
    snap_event_t = np.full(args.n_seeds, np.nan)
    for i, r in enumerate(seed_results):
        L = min(T_snaps, len(r["kappa_p"]))
        kappa_p_arr[i, :L] = r["kappa_p"][:L]
        # Map raw event_t to nearest snapshot index
        if r["event_t"] >= 0 and len(r["snap_times"]) > 0:
            snap_event_t[i] = float(np.argmin(np.abs(r["snap_times"] - r["event_t"])))

    baseline_snap_steps = max(2, int(args.baseline_T // args.snap_every))

    # ── τ_sing detection across seeds ────────────────────────────────────────
    tau_out = multi_seed_lead_times(
        kappa_p_arr, snap_event_t,
        cfg=PinchConfig(baseline_window=baseline_snap_steps, baseline_pct=99.0),
    )

    # ── Cluster bootstrap CI on lead time ────────────────────────────────────
    cb = cluster_bootstrap_lead(tau_out["lead_times"], n_boot=5000)

    # ── AUROC at horizons 8 / 16 / 24 (in snapshot units) ────────────────────
    horizons = [4, 8, 12, 16, 20, 24]   # in snapshot steps
    auroc_at: Dict[int, dict] = {}
    for h in horizons:
        auroc_at[h] = auroc_ews(tau_out["alarm_times"], snap_event_t, horizon=h)
    vus = vus_roc(tau_out["alarm_times"], snap_event_t, horizons=horizons)

    # ── Baselines ────────────────────────────────────────────────────────────
    print("\n[D5] running baselines (rolling-variance, AR(1), raw CSAD)...")
    base_alarms: Dict[str, np.ndarray] = {
        "rolling_variance": np.full(args.n_seeds, np.nan),
        "ar1":              np.full(args.n_seeds, np.nan),
        "csad":             np.full(args.n_seeds, np.nan),
    }
    base_leads: Dict[str, np.ndarray] = {k: np.full(args.n_seeds, np.nan)
                                          for k in base_alarms}
    for i, r in enumerate(seed_results):
        for label, fn in [
            ("rolling_variance", baseline_rolling_variance),
            ("ar1",              baseline_ar1),
            ("csad",             baseline_csad),
        ]:
            t_alarm = fn(r["returns"], args.baseline_T)
            base_alarms[label][i] = float(t_alarm) if t_alarm >= 0 else np.nan
            if t_alarm >= 0 and r["event_t"] >= 0:
                base_leads[label][i] = float(r["event_t"] - t_alarm) / args.snap_every

    base_summary = {}
    for label, leads in base_leads.items():
        bcb = cluster_bootstrap_lead(leads, n_boot=2000)
        base_summary[label] = bcb

    # Tau_sing leads expressed in same units (snapshot steps)
    print("\n[D5] HEADLINE")
    print(f"   Detection rate: {cb['detection_rate']:.2f}  "
          f"CI=[{cb['det_ci_lower']:.2f}, {cb['det_ci_upper']:.2f}]")
    print(f"   Median lead   : {cb['median_lead']:.2f} snap-steps  "
          f"CI=[{cb['ci_lower']:.2f}, {cb['ci_upper']:.2f}]  "
          f"(× snap_every = {args.snap_every} → {cb['median_lead']*args.snap_every:.0f} sim steps)")
    for h in horizons:
        a = auroc_at[h]
        print(f"   AUROC @ horizon={h}: {a['auroc']:.3f}  CI=[{a['ci_lower']:.3f}, {a['ci_upper']:.3f}]")
    print(f"   VUS-ROC      : {vus['vus_roc']:.3f}")
    print()
    print("   Baseline median lead (snap-steps):")
    for label, b in base_summary.items():
        print(f"     {label:>20s}: {b['median_lead']:.2f}  det_rate={b['detection_rate']:.2f}")

    # ── Paired bootstrap τ_sing vs each baseline ─────────────────────────────
    paired = {}
    tau_leads = tau_out["lead_times"]
    for label in base_leads:
        paired[label] = paired_bootstrap_test(tau_leads, base_leads[label], n_boot=2000)
        print(f"   τ_sing vs {label:>16s}: Δ_lead = {paired[label]['diff']:+.2f}  "
              f"p={paired[label]['p_value']:.4f}")

    # ── Save ─────────────────────────────────────────────────────────────────
    np.save(out / "lead_times_per_seed.npy", tau_leads)
    np.savez(out / "alarm_event_times.npz",
             alarm=tau_out["alarm_times"], event=snap_event_t,
             kappa_stars=tau_out["kappa_stars"])
    np.savez(out / "baseline_lead_times.npz", **base_leads)

    auroc_summary = {f"horizon_{h}": auroc_at[h] for h in horizons}
    auroc_summary["vus_roc"] = vus
    (out / "auroc_summary.json").write_text(json.dumps(auroc_summary, indent=2, default=str))
    (out / "cluster_bootstrap.json").write_text(json.dumps(cb, indent=2, default=str))
    (out / "baseline_comparison.json").write_text(json.dumps({
        "baselines": base_summary,
        "paired_bootstrap_vs_tau_sing": paired,
    }, indent=2, default=str))

    rliable_stats = {
        "n_seeds": args.n_seeds,
        "tau_sing": cb,
        "auroc_at_horizons": auroc_summary,
        "baselines": base_summary,
        "paired_tests": paired,
        "args": vars(args),
    }
    (out / "rliable_stats.json").write_text(json.dumps(rliable_stats, indent=2, default=str))


if __name__ == "__main__":
    main()
