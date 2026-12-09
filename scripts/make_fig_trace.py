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


PLAIN_STYLE = {  # the look used for the paper, in plain matplotlib
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
    "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
}
ALARM, EVENT = "#1b6ca8", "#c44e52"


def build(out, times, kb, cfg, style: bool = True):
    """Draw Figure 1; returns (fig, alarm_t, tau). style=False keeps the caller's rcParams."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if style:
        plt.rcParams.update(PLAIN_STYLE)
    det = OneSidedCUSUM(direction="up", baseline_window=10, k_sigma=0.5, h_sigma=2.0)
    res = det.detect(kb)
    alarm_t = int(times[res.alarm_idx]) if res.fired else None
    tau = int(out.event_time(cfg.substrate.theta_event))
    V = np.asarray(out.order_parameter, dtype=float)

    fig, ax = plt.subplots(3, 1, figsize=(3.3, 3.9), sharex=True,
                           gridspec_kw={"height_ratios": [1.0, 1.2, 0.9], "hspace": 0.45})
    fig.subplots_adjust(left=0.15, right=0.83, top=0.94, bottom=0.1)
    # (a) action stream: dominant asset (hue), long (dark) or short (light)
    A = out.actions.T.astype(int)
    n_a = cfg.substrate.n_assets
    codes = np.arange(-n_a, n_a + 1)
    base = plt.get_cmap("tab10").colors[:n_a]
    cols = [tuple(0.55 + 0.45 * c for c in base[abs(k) - 1]) if k < 0 else
            (base[k - 1] if k > 0 else (1, 1, 1)) for k in codes]
    ax[0].imshow(A - codes[0], aspect="auto", interpolation="nearest",
                 cmap=ListedColormap(cols), vmin=0, vmax=len(codes) - 1,
                 extent=[0, A.shape[1], A.shape[0], 0])
    ax[0].set_ylabel("agent")
    ax[0].set_yticks([0, A.shape[0]])
    ax[0].set_title("Actions: hue = asset, dark = long, light = short")
    # (b) mean edge statistic and its CUSUM
    ax[1].plot(times, kb, color=ALARM, lw=1.0)
    ax[1].set_ylabel(r"$\bar\kappa(t)$", color=ALARM)
    ax[1].tick_params(axis="y", colors=ALARM)
    tw = ax[1].twinx()
    tw.plot(times, res.statistic_trace, color="#555555", lw=0.8)
    tw.axhline(det.h_sigma, color="#555555", lw=0.6, ls=":")
    tw.set_ylabel("CUSUM $S_t$")
    tw.set_yscale("symlog", linthresh=2)
    tw.set_ylim(0, max(10.0, float(np.nanmax(res.statistic_trace)) * 1.6))
    tw.spines["top"].set_visible(False)
    ax[1].spines["right"].set_visible(True)
    ax[1].axvspan(times[0], times[min(9, times.size - 1)], color="#e6e6e6", zorder=0)
    ax[1].set_title(r"$\bar\kappa(t)$ (blue) and its CUSUM (grey; dotted: $h$)")
    # (c) order parameter
    ax[2].plot(np.arange(V.size), V, color="#2e7d32", lw=1.0)
    ax[2].axhline(cfg.substrate.theta_event, color=EVENT, lw=0.6, ls="--")
    ax[2].set_ylabel(r"$V_a(t)$")
    ax[2].set_xlabel("simulator step $t$")
    ax[2].set_title(r"Order parameter; event $\tau^\star$ when $V_a > %g$" % cfg.substrate.theta_event)
    for a_ in ax:
        if alarm_t is not None:
            a_.axvline(alarm_t, color=ALARM, lw=0.9)
        a_.axvline(tau, color=EVENT, lw=0.9)
    if alarm_t is not None:
        y = 0.64
        ax[2].annotate("", xy=(tau, y), xytext=(alarm_t, y),
                       arrowprops=dict(arrowstyle="<->", lw=0.7, color="#333333"))
        ax[2].text((alarm_t + tau) / 2, y + 0.03, f"{tau - alarm_t}", ha="center",
                   va="bottom", fontsize=plt.rcParams["legend.fontsize"])
    ax[2].set_ylim(0.1, 0.85)
    ax[2].set_xlim(0, V.size)
    for a_, letter in zip(ax, "abc"):
        fig.text(0.0, a_.get_position().y1 + 0.012, letter, fontweight="bold",
                 fontsize=plt.rcParams["font.size"] + 1, ha="left", va="bottom")
    return fig, alarm_t, tau


def plot(out, times, kb, cfg, kappa, seed, stem: Path, panel_row=None):
    import matplotlib.pyplot as plt
    fig, alarm_t, tau = build(out, times, kb, cfg)
    if panel_row is not None:
        print(f"  check: alarm {alarm_t} vs panel {panel_row.alarm_t:.0f}; "
              f"event {tau} vs panel {panel_row.event_t:.0f}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"wrote {stem}.pdf  (kappa/kc={kappa}, seed={seed}, alarm={alarm_t}, tau*={tau})")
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
