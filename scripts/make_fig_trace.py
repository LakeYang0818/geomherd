#!/usr/bin/env python3
"""Figure 1: one supercritical CWS trajectory, its curvature trace and the CUSUM alarm.

Replaces the submitted pedagogical figure, which drew a fixed threshold on a
synthetic series. Everything here is the paper's pipeline on one real run:

  * the action stream of the submission design (config_submission.yaml),
  * the all-edge mean of the signed statistic, kappa_bar(t), from the same
    agent graph and transport solver,
  * the one-sided CUSUM at the recall operating point (k = 0.5, h = 2.0,
    baseline 10 snapshots) -- the alarm the paper evaluates,
  * the order parameter V_a(t) and the event tau* = first V_a > theta_event.

The trajectory (kappa/kappa_c = 1.8, seed 76) is the run whose lead equals the
median lead of the recall operating point in the before/after panel; the script
checks that its recomputed alarm and event match that panel.

The geometry pass is resumable (one snapshot is a few seconds with the scipy LP
fallback, well under a second with POT):

    python scripts/make_fig_trace.py              # compute what is missing, then plot
    python scripts/make_fig_trace.py --max-snapshots 40   # stop early, resume later
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.detectors.cusum import OneSidedCUSUM  # noqa: E402
from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph  # noqa: E402
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature  # noqa: E402
from geomherd.pipelines import ExperimentConfig  # noqa: E402
from geomherd.pipelines.trajectory import AGENT_GRAPH_KEYS, simulate  # noqa: E402

CFG = "experiments/E02_lead_time_cws_recall/config_submission.yaml"
PANEL = "results_rb1/before_after/E02_lead_time_cws_recall/per_trajectory.csv"


def compute(cfg, kappa, seed, cache: Path, max_snapshots: int | None):
    out = simulate(cfg, kappa, seed)
    a = cfg.alarm_rule
    agcfg = AgentGraphConfig(**{k: getattr(a.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    orc = OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,
                                 sinkhorn_reg=a.curvature.sinkhorn_reg,
                                 sinkhorn_max_iter=a.curvature.sinkhorn_max_iter)
    A = out.actions
    times = np.arange(agcfg.window, A.shape[0] + 1, a.snap_every)
    kb = np.full(times.size, np.nan)
    if cache.exists():
        z = np.load(cache)
        if z["times"].shape == times.shape:
            kb = z["kappa_bar"]
    todo = np.flatnonzero(~np.isfinite(kb))
    if max_snapshots is not None:
        todo = todo[:max_snapshots]
    for j in todo:
        t = times[j]
        W = build_agent_graph(A[t - agcfg.window:t], agcfg)
        K = orc.compute(W)
        v = K[np.triu_indices(W.shape[0], 1)]
        v = v[np.isfinite(v)]
        kb[j] = float(v.mean()) if v.size else np.nan
        np.savez(cache, times=times, kappa_bar=kb)
        print(f"  snapshot {j + 1}/{times.size}  t={t}  kappa_bar={kb[j]:.4f}", flush=True)
    np.savez(cache, times=times, kappa_bar=kb)
    return out, times, kb


def plot(out, times, kb, cfg, kappa, seed, stem: Path, panel_row=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    det = OneSidedCUSUM(direction="up", baseline_window=10, k_sigma=0.5, h_sigma=2.0)
    res = det.detect(kb)
    alarm_t = int(times[res.alarm_idx]) if res.fired else None
    tau = int(out.event_time(cfg.substrate.theta_event))
    V = np.asarray(out.order_parameter, dtype=float)
    if panel_row is not None:
        print(f"  check: alarm {alarm_t} vs panel {panel_row.alarm_t:.0f}; "
              f"event {tau} vs panel {panel_row.event_t:.0f}")

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 7.5,
                         "axes.linewidth": 0.6, "savefig.dpi": 600})
    fig, ax = plt.subplots(3, 1, figsize=(3.35, 3.5), sharex=True,
                           gridspec_kw={"height_ratios": [1.0, 1.25, 0.9], "hspace": 0.18})
    # (a) action stream: dominant asset (hue), long vs short (shade)
    A = out.actions.T.astype(int)
    n_a = cfg.substrate.n_assets
    codes = np.arange(-n_a, n_a + 1)
    base = plt.get_cmap("tab10").colors[:n_a]
    cols = [tuple(0.55 + 0.45 * c for c in base[abs(k) - 1]) if k < 0 else
            (base[k - 1] if k > 0 else (1, 1, 1)) for k in codes]
    ax[0].imshow(A - codes[0], aspect="auto", interpolation="nearest",
                 cmap=ListedColormap(cols), vmin=0, vmax=len(codes) - 1,
                 extent=[0, A.shape[1], A.shape[0], 0])
    ax[0].set_ylabel("agent", labelpad=1)
    ax[0].set_yticks([0, A.shape[0]])
    ax[0].set_title(r"(a) actions: asset held long (dark) or short (light)", loc="left", fontsize=7.5, pad=2)
    # (b) curvature and its CUSUM
    ax[1].plot(times, kb, color="#1b6ca8", lw=1.0, label=r"$\bar\kappa(t)$")
    ax[1].set_ylabel(r"$\bar\kappa(t)$", color="#1b6ca8", labelpad=1)
    tw = ax[1].twinx()
    tw.plot(times, res.statistic_trace, color="#555555", lw=0.8, ls="-", label="CUSUM $S_t$")
    tw.axhline(det.h_sigma, color="#555555", lw=0.6, ls=":")
    tw.set_ylabel("CUSUM $S_t$", labelpad=1)
    tw.set_yscale("symlog", linthresh=2)
    tw.set_ylim(0, max(10.0, float(np.nanmax(res.statistic_trace)) * 1.6))
    ax[1].axvspan(times[0], times[min(9, times.size - 1)], color="#eeeeee", zorder=0)
    ax[1].set_title(r"(b) $\bar\kappa(t)$ and its CUSUM ($k{=}0.5$, $h{=}2$; grey: baseline)",
                    loc="left", fontsize=7.5, pad=2)
    # (c) order parameter
    ax[2].plot(np.arange(V.size), V, color="#2e7d32", lw=1.0)
    ax[2].axhline(cfg.substrate.theta_event, color="#c44e52", lw=0.6, ls="--")
    ax[2].set_ylabel(r"$V_a(t)$", labelpad=1)
    ax[2].set_xlabel("simulator step $t$")
    ax[2].set_title(r"(c) order parameter; event $\tau^\star$ at $V_a > 0.5$", loc="left",
                    fontsize=7.5, pad=2)
    for a_ in ax:
        if alarm_t is not None:
            a_.axvline(alarm_t, color="#1b6ca8", lw=0.9)
        a_.axvline(tau, color="#c44e52", lw=0.9)
    if alarm_t is not None:
        y = 0.64
        ax[2].annotate("", xy=(tau, y), xytext=(alarm_t, y),
                       arrowprops=dict(arrowstyle="<->", lw=0.7, color="#333333"))
        ax[2].text((alarm_t + tau) / 2, y + 0.03, f"{tau - alarm_t} steps", ha="center",
                   va="bottom", fontsize=7)
    ax[2].set_ylim(0.1, 0.85)
    ax[2].set_xlim(0, V.size)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", facecolor="white", dpi=300)
    print(f"wrote {stem}.pdf/.png  (kappa/kc={kappa}, seed={seed}, alarm={alarm_t}, tau*={tau})")
    return alarm_t, tau


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--kappa", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=76)
    ap.add_argument("--cache", default="results_camera_ready/fig1_trace.npz")
    ap.add_argument("--max-snapshots", type=int, default=None)
    ap.add_argument("--out", default="figures/fig1_trace")
    a = ap.parse_args(argv)
    cfg = ExperimentConfig.load(ROOT / a.config)
    cache = ROOT / a.cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    out, times, kb = compute(cfg, a.kappa, a.seed, cache, a.max_snapshots)
    if not np.isfinite(kb).all():
        print(f"{int((~np.isfinite(kb)).sum())} snapshots left; rerun to resume")
        return 0
    row = None
    p = ROOT / PANEL
    if p.exists():
        d = pd.read_csv(p)
        r = d[(d.signal == "kappa_bar") & (d.sweep_value == a.kappa) & (d.seed == a.seed)]
        row = r.iloc[0] if len(r) else None
    plot(out, times, kb, cfg, a.kappa, a.seed, ROOT / a.out, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
