"""
experiments/run_strategy_comparison.py
======================================

Path B, step B4 — head-to-head comparison of curvature-blind vs
curvature-aware meta-strategies on a long O(n) ABM trajectory.

Protocol
--------
1. Run ONE long OU-driven O(n) ABM (T default 6000, n_assets default 8)
   so κ(t) wanders across sub- / crit- / super-critical regimes within
   a single path.
2. Build per-step signals the strategy needs:
     • prices, returns per asset
     • κ̄(t)   ``mean_kappa`` from ``geom_herd.geometry.geo_pipeline``
               (ORC on the corr graph when ``--use-orc`` + deps, else proxy)
     • fragility(t)   composite from EarlyWarningSystem, feeding it
               τ_sing from Ricci flow at snapshots, V_eff, κ̄, |m|
3. For each asset, run run_backtest twice:
     • BLIND:  kappa_ts = zeros, fragility_ts = zeros
     • AWARE:  kappa_ts = κ̄(t), fragility_ts = fragility(t)
   Aware strategy uses StrategyConfig(kappa_critical = --kappa-crit,
   fragility_exit = --fragility-exit).  The blind run uses the SAME
   config but with zero signals, so any difference is causally
   attributable to the curvature pathway.
4. Aggregate across assets and compute deflated Sharpe ratios
   (Bailey & López de Prado 2014) with n_trials = 2 × n_assets.

Gate G5
-------
Passes iff
  (a)  median aware Sharpe  >  median blind Sharpe, AND
  (b)  aware pooled DSR > 0.5 (i.e. above the multiplicity-adjusted null),
       ideally DSR > 0.95.

Outputs
-------
  results/B4_strategy_comparison.json    — metrics, per-asset and pooled
  results/B4_equity_curves.png           — side-by-side equity curves
  results/B4_sharpe_scatter.png          — aware-vs-blind Sharpe scatter

Usage
-----
    # default (≈ 5-8 min on M-series Mac)
    python experiments/run_strategy_comparison.py

    # fast smoke
    python experiments/run_strategy_comparison.py --steps 2000 --n-noise 80

    # with real ORC
    python experiments/run_strategy_comparison.py --use-orc
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams
from geom_herd.strategy.meta_strategy import (
    run_backtest, StrategyConfig,
)
from geom_herd.strategy.early_warning import (
    EarlyWarningSystem, EarlyWarningConfig,
)
from geom_herd.strategy.deflated_sharpe import (
    deflated_sharpe_ratio, sharpe_ratio, summarise_dsr,
)

# Optional real ORC
try:
    import networkit as nk  # noqa: F401
    import ot  # noqa: F401
    HAS_ORC = True
except Exception:
    HAS_ORC = False


# ---------------------------------------------------------------------------
# Rolling κ̄ — ``geo_pipeline`` (matches corpus / CSAD bridge)
# ---------------------------------------------------------------------------
from geom_herd.geometry.geo_pipeline import rolling_mean_kappa


def kappa_bar_series(
    returns: np.ndarray, window: int, use_orc: bool
) -> np.ndarray:
    return rolling_mean_kappa(
        returns,
        window,
        top_k_per_node=4,
        force_proxy=not (bool(use_orc) and HAS_ORC),
    )


# ---------------------------------------------------------------------------
# Fragility pipeline: EWS with snapshot τ_sing + per-step proxies
# ---------------------------------------------------------------------------
def compute_fragility_series(
    returns: np.ndarray,
    kappa_bar: np.ndarray,
    sim: dict,
    *,
    window: int,
    ews_config: EarlyWarningConfig,
) -> np.ndarray:
    """Per-step fragility ∈ [0, 1] from EarlyWarningSystem.

    Signals fed in:
      • τ_sing    — taken at spin snapshots (every 100 steps) via
                    Ricci flow on the agent-correlation graph, then
                    step-interpolated.
      • V_eff     — realised vol of mean-return over rolling window
      • κ̄        — passed in (proxy or real ORC)
      • |m|       — magnetization from spin snapshots, interpolated.

    Intentionally mirrors the feature extraction the live online-EWS
    loop will use in Phase C §17 (pipeline.py), so results transfer.
    """
    from geom_herd.geometry.curvature import (
        OllivierRicciCurvature, RicciFlow, agent_graph_to_networkx,
    )
    T, n_assets = returns.shape

    # 1) τ_sing at each spin snapshot, interpolate to T
    snaps = sim.get("spin_snapshots", [])
    orc = OllivierRicciCurvature()
    flow = RicciFlow(epsilon=0.1, n_iterations=15, surgery_threshold=0.05,
                     curvature_computer=orc)
    snap_t, snap_tau, snap_mag = [], [], []
    for snap in snaps:
        s_t = snap["time"]
        active = snap["active"]
        spins = snap["spins"]
        act_spins = spins[active]
        # τ_sing
        if len(act_spins) >= 5:
            # sub-sample at most 60 agents to keep Ricci flow tractable
            if len(act_spins) > 60:
                idx = np.random.default_rng(s_t).choice(
                    len(act_spins), size=60, replace=False
                )
                sub = act_spins[idx]
            else:
                sub = act_spins
            dots = sub @ sub.T
            adj = np.maximum(dots, 0.0)
            np.fill_diagonal(adj, 0.0)
            adj[adj < 0.2] = 0.0
            G = agent_graph_to_networkx(adj, threshold=0.2)
            if G.number_of_edges() >= 3:
                try:
                    res = flow.flow(G, track_history=False)
                    tau = float(res.get("tau_sing", ews_config.tau_warning))
                except Exception:
                    tau = ews_config.tau_warning
            else:
                tau = ews_config.tau_warning
            # |m|
            m = float(np.linalg.norm(np.mean(act_spins, axis=0)))
        else:
            tau = ews_config.tau_warning
            m = 0.0
        snap_t.append(s_t)
        snap_tau.append(tau)
        snap_mag.append(m)

    if not snap_t:
        snap_t = [0, T - 1]
        snap_tau = [ews_config.tau_warning, ews_config.tau_warning]
        snap_mag = [0.0, 0.0]

    tau_series = np.interp(np.arange(T), snap_t, snap_tau)
    mag_series = np.interp(np.arange(T), snap_t, snap_mag)

    # 2) V_eff = std(mean-return) over rolling window
    r_m = returns.mean(axis=1)
    v_eff = np.zeros(T)
    for t in range(T):
        lo = max(0, t - window + 1)
        v_eff[t] = float(np.std(r_m[lo: t + 1])) if t - lo >= 5 else 0.0

    # 3) Feed EWS step-by-step
    ews = EarlyWarningSystem(ews_config)
    fragility = np.zeros(T)
    for t in range(T):
        ews.update(
            t,
            tau_sing=float(tau_series[t]),
            v_eff=float(v_eff[t]),
            kappa_mean=float(kappa_bar[t]),
            magnetization=float(mag_series[t]),
        )
        fragility[t] = ews.fragility_score()

    return fragility


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n-assets", type=int, default=8)
    ap.add_argument("--n-noise", type=int, default=120)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--use-orc", action="store_true")
    ap.add_argument("--seed", type=int, default=20260417)
    # strategy knobs
    ap.add_argument("--kappa-crit", type=float, default=0.30,
                    help="tuned for correlation-proxy κ̄ ∈ [−1, +1]. "
                         "With --use-orc, try 0.15 instead.")
    ap.add_argument("--fragility-exit", type=float, default=0.60)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--position-scale", type=float, default=0.5)
    # DSR knobs
    ap.add_argument("--periods-per-year", type=int, default=252)
    # output
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    use_orc = bool(args.use_orc) and HAS_ORC
    if args.use_orc and not HAS_ORC:
        print("[!] --use-orc requested but networkit/ot not available — "
              "falling back to correlation proxy")
    mode = "real-ORC" if use_orc else "corr-proxy"

    print("=" * 70)
    print("  B4 — blind vs aware strategy comparison")
    print("=" * 70)
    print(f"  n_assets = {args.n_assets}   T = {args.steps}   mode = {mode}")
    print(f"  kappa_crit = {args.kappa_crit}   "
          f"fragility_exit = {args.fragility_exit}   "
          f"cost = {args.cost_bps} bps")

    # ---- 1) simulate one long OU trajectory -----------------------------
    kappa_c = float(args.n_assets)
    params = OnVectorABMParams(
        N_noise=args.n_noise, N_fund=max(5, args.n_noise // 10),
        n_assets=args.n_assets, T=args.steps,
        kappa=kappa_c, kappa_dynamic=True,
        kappa_mu=kappa_c, kappa_eta=0.015, kappa_sigma=0.40,
        n_metropolis_steps=6,
        seed=args.seed,
    )
    print("\nsimulating O(n) ABM ...")
    t0 = time.perf_counter()
    sim = OnVectorABM(params).simulate()
    dt_sim = time.perf_counter() - t0
    print(f"  done in {dt_sim:.1f}s   "
          f"κ(t)∈[{sim['kappa_history'].min():.2f}, "
          f"{sim['kappa_history'].max():.2f}]")

    returns = sim["returns"]
    prices = sim["prices"][1:]                 # drop the initial price row

    # ---- 2) geo + fragility ---------------------------------------------
    print("\ncomputing κ̄(t) ...")
    t0 = time.perf_counter()
    kb = kappa_bar_series(returns, window=args.window, use_orc=use_orc)
    print(f"  done in {time.perf_counter() - t0:.1f}s   "
          f"κ̄∈[{kb.min():+.3f}, {kb.max():+.3f}]")

    print("\ncomputing fragility series (τ_sing at snapshots + EWS) ...")
    t0 = time.perf_counter()
    frag = compute_fragility_series(
        returns, kb, sim,
        window=args.window,
        ews_config=EarlyWarningConfig(),
    )
    print(f"  done in {time.perf_counter() - t0:.1f}s   "
          f"fragility∈[{frag.min():.3f}, {frag.max():.3f}]   "
          f"mean={frag.mean():.3f}")

    # ---- 3) run blind + aware per asset ---------------------------------
    print("\nbacktesting ...")
    cfg = StrategyConfig(
        kappa_critical=args.kappa_crit,
        fragility_exit=args.fragility_exit,
        cost_bps=args.cost_bps,
        position_scale=args.position_scale,
    )

    per_asset = []
    ret_series_blind_all, ret_series_aware_all = [], []

    for a in range(args.n_assets):
        p_a = prices[:, a]
        r_a = returns[:, a]

        out_blind = run_backtest(p_a, r_a, kappa_ts=None, fragility_ts=None,
                                 config=cfg)
        out_aware = run_backtest(p_a, r_a, kappa_ts=kb, fragility_ts=frag,
                                 config=cfg)

        rb = np.asarray(out_blind["history"]["returns"], dtype=float)
        ra = np.asarray(out_aware["history"]["returns"], dtype=float)
        cb = np.asarray(out_blind["history"]["capital"], dtype=float)
        ca = np.asarray(out_aware["history"]["capital"], dtype=float)

        ret_series_blind_all.append(rb)
        ret_series_aware_all.append(ra)

        sr_b = sharpe_ratio(rb, args.periods_per_year)
        sr_a = sharpe_ratio(ra, args.periods_per_year)
        per_asset.append({
            "asset": a,
            "blind": {
                "sharpe": sr_b,
                "total_return": out_blind["metrics"].get("total_return", 0.0),
                "max_drawdown": out_blind["metrics"].get("max_drawdown", 0.0),
                "trades": out_blind["metrics"].get("trades", 0),
                "_equity": cb,
            },
            "aware": {
                "sharpe": sr_a,
                "total_return": out_aware["metrics"].get("total_return", 0.0),
                "max_drawdown": out_aware["metrics"].get("max_drawdown", 0.0),
                "trades": out_aware["metrics"].get("trades", 0),
                "_equity": ca,
            },
            "delta_sharpe": sr_a - sr_b,
        })
        print(f"  asset {a}:  blind SR={sr_b:+.3f}  aware SR={sr_a:+.3f}  "
              f"ΔSR={sr_a - sr_b:+.3f}  "
              f"aware trades={out_aware['metrics'].get('trades', 0)}")

    # ---- 4) Pooled DSR -------------------------------------------------
    n_trials = 2 * args.n_assets               # blind + aware per asset
    pooled_blind = np.concatenate(ret_series_blind_all)
    pooled_aware = np.concatenate(ret_series_aware_all)
    dsr_blind = deflated_sharpe_ratio(pooled_blind, n_trials=n_trials,
                                      periods_per_year=args.periods_per_year)
    dsr_aware = deflated_sharpe_ratio(pooled_aware, n_trials=n_trials,
                                      periods_per_year=args.periods_per_year)

    sr_b_median = float(np.median([a["blind"]["sharpe"] for a in per_asset]))
    sr_a_median = float(np.median([a["aware"]["sharpe"] for a in per_asset]))
    sr_improvement = sr_a_median - sr_b_median

    gate_a = sr_a_median > sr_b_median
    gate_b = dsr_aware["dsr"] > 0.5
    passed = bool(gate_a and gate_b)

    print("\n" + "=" * 70)
    print("  Gate G5 summary")
    print("=" * 70)
    print(summarise_dsr(dsr_blind, "blind (pooled)"))
    print(summarise_dsr(dsr_aware, "aware (pooled)"))
    print(f"\n  median Sharpe  blind = {sr_b_median:+.4f}")
    print(f"  median Sharpe  aware = {sr_a_median:+.4f}")
    print(f"  Δ median Sharpe      = {sr_improvement:+.4f}")
    print(f"  aware DSR            = {dsr_aware['dsr']:.3f}   "
          f"(target > 0.5, strong > 0.95)")
    print(f"  G5 (a) aware > blind:  {'PASS' if gate_a else 'FAIL'}")
    print(f"  G5 (b) DSR  > 0.5:     {'PASS' if gate_b else 'FAIL'}")
    print(f"  G5 overall:            {'PASS' if passed else 'FAIL'}")

    # ---- 5) JSON dump --------------------------------------------------
    def clean(d):
        return {k: v for k, v in d.items() if not k.startswith("_")}

    json_out = args.outdir / "B4_strategy_comparison.json"
    with open(json_out, "w") as fh:
        json.dump(
            {
                "n_assets": args.n_assets, "steps": args.steps,
                "mode": mode, "seed": args.seed,
                "strategy_config": {
                    "kappa_critical": args.kappa_crit,
                    "fragility_exit": args.fragility_exit,
                    "cost_bps": args.cost_bps,
                    "position_scale": args.position_scale,
                },
                "kappa_bar": {"min": float(kb.min()), "max": float(kb.max()),
                              "mean": float(kb.mean())},
                "fragility": {"min": float(frag.min()), "max": float(frag.max()),
                              "mean": float(frag.mean())},
                "per_asset": [
                    {"asset": a["asset"],
                     "blind": clean(a["blind"]),
                     "aware": clean(a["aware"]),
                     "delta_sharpe": a["delta_sharpe"]}
                    for a in per_asset
                ],
                "pooled": {
                    "blind": {k: v for k, v in dsr_blind.items()
                              if k != "_series"},
                    "aware": {k: v for k, v in dsr_aware.items()
                              if k != "_series"},
                    "median_sharpe_blind": sr_b_median,
                    "median_sharpe_aware": sr_a_median,
                    "median_sharpe_delta": sr_improvement,
                },
                "gate_G5": {
                    "aware_beats_blind_sharpe": gate_a,
                    "aware_dsr_above_0p5": gate_b,
                    "passed": passed,
                    "aware_dsr": float(dsr_aware["dsr"]),
                },
            },
            fh, indent=2, default=lambda o: (
                float(o) if isinstance(o, (np.floating, np.integer))
                else list(o) if isinstance(o, (tuple, np.ndarray))
                else str(o)
            ),
        )
    print(f"\n  wrote {json_out}")

    # ---- 6) Plots ------------------------------------------------------
    # Equity curves (one small-multiples plot)
    n_cols = 4
    n_rows = int(np.ceil(args.n_assets / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.2 * n_cols, 2.4 * n_rows),
                             sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, a in zip(axes, per_asset):
        ax.plot(a["blind"]["_equity"], color="gray", lw=1.0, label="blind")
        ax.plot(a["aware"]["_equity"], color="crimson", lw=1.0, label="aware")
        ax.set_title(f"asset {a['asset']}  ΔSR={a['delta_sharpe']:+.2f}",
                     fontsize=9)
        ax.grid(alpha=0.3)
        ax.axhline(1.0, color="black", lw=0.5, ls=":")
    axes[0].legend(fontsize=8, loc="best")
    for j in range(len(per_asset), len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"B4 — equity curves  (cost={args.cost_bps} bps, mode={mode})")
    fig.tight_layout()
    p1 = args.outdir / "B4_equity_curves.png"
    fig.savefig(p1, dpi=110)
    plt.close(fig)
    print(f"  wrote {p1}")

    # Sharpe scatter
    sr_b = [a["blind"]["sharpe"] for a in per_asset]
    sr_a = [a["aware"]["sharpe"] for a in per_asset]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    lo = min(min(sr_b), min(sr_a), 0) - 0.2
    hi = max(max(sr_b), max(sr_a), 0) + 0.2
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.7, ls="--", alpha=0.6)
    ax.axhline(0, color="black", lw=0.4, alpha=0.3)
    ax.axvline(0, color="black", lw=0.4, alpha=0.3)
    ax.scatter(sr_b, sr_a, s=60, c=range(len(sr_a)),
               cmap="viridis", edgecolor="black")
    for i, (x, y) in enumerate(zip(sr_b, sr_a)):
        ax.annotate(str(i), (x, y), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("blind Sharpe")
    ax.set_ylabel("aware Sharpe")
    ax.set_title(f"B4 — per-asset Sharpe  (aware-DSR={dsr_aware['dsr']:.3f})")
    ax.grid(alpha=0.3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    fig.tight_layout()
    p2 = args.outdir / "B4_sharpe_scatter.png"
    fig.savefig(p2, dpi=110)
    plt.close(fig)
    print(f"  wrote {p2}")

    print("\ndone.")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())


