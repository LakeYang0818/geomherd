#!/usr/bin/env python3
"""Figure 1: one supercritical CWS trajectory, its curvature trace, the CUSUM alarm and the event.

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
    """Draw Figure 1 in one row (the layout of the submitted figure): (a) the all-edge mean
    and its CUSUM, (b) the order parameter. Returns (fig, alarm_t, tau). style=False keeps
    the caller's rcParams."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if style:
        plt.rcParams.update(PLAIN_STYLE)
    det = OneSidedCUSUM(direction="up", baseline_window=10, k_sigma=0.5, h_sigma=2.0)
    res = det.detect(kb)
    alarm_t = int(times[res.alarm_idx]) if res.fired else None
    tau = int(out.event_time(cfg.substrate.theta_event))
    V = np.asarray(out.order_parameter, dtype=float)
    T = V.size
    small = plt.rcParams["legend.fontsize"]

    fig, ax = plt.subplots(1, 2, figsize=(3.05, 1.35), gridspec_kw={"wspace": 1.05})
    fig.subplots_adjust(left=0.12, right=0.98, top=0.8, bottom=0.27)
    # (a) mean edge statistic and its CUSUM
    ax[0].axvspan(times[0], times[min(9, times.size - 1)], color="#e6e6e6", zorder=0)
    ax[0].plot(times, kb, color=ALARM, lw=0.9)
    ax[0].set_ylabel(r"$\bar\kappa_{OR}(t)$", color=ALARM, labelpad=1)
    ax[0].tick_params(axis="y", colors=ALARM)
    ax[0].set_title("Curvature, CUSUM")
    tw = ax[0].twinx()
    tw.plot(times, res.statistic_trace, color="#666666", lw=0.7)
    tw.axhline(det.h_sigma, color="#666666", lw=0.6, ls=":")
    tw.set_yscale("symlog", linthresh=2)
    tw.set_ylim(0, max(10.0, float(np.nanmax(res.statistic_trace)) * 1.6))
    tw.set_yticks([0, 2, 100])
    tw.set_yticklabels(["0", "$h$", "100"])
    tw.set_ylabel("$S_t$", labelpad=0)
    tw.spines["top"].set_visible(False)
    ax[0].spines["right"].set_visible(True)
    # (b) order parameter
    ax[1].plot(np.arange(T), V, color="#2e7d32", lw=0.9)
    ax[1].axhline(cfg.substrate.theta_event, color=EVENT, lw=0.6, ls="--")
    ax[1].set_ylabel(r"$V_a(t)$", labelpad=1)
    ax[1].set_title("Order parameter")
    for a_ in ax:
        if alarm_t is not None:
            a_.axvline(alarm_t, color=ALARM, lw=0.8)
        a_.axvline(tau, color=EVENT, lw=0.8)
        a_.set_xlim(0, T)
        a_.set_xticks([0, T // 2, T])
        a_.set_xlabel("step $t$", labelpad=1)
    if alarm_t is not None:
        y = 0.22
        ax[1].annotate("", xy=(tau, y), xytext=(alarm_t, y),
                       arrowprops=dict(arrowstyle="<->", lw=0.6, color="#333333",
                                       shrinkA=0, shrinkB=0))
        ax[1].text(tau + 40, y, f"{tau - alarm_t}", ha="left", va="center", fontsize=small)
    ax[1].set_ylim(0.1, 0.85)
    ax[1].set_yticks([0.25, 0.5, 0.75])
    for a_, letter in zip(ax, "ab"):
        pos = a_.get_position()
        fig.text(pos.x0 - 0.13, pos.y1 + 0.06, letter, fontweight="bold",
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
