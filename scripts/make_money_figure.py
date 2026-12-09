#!/usr/bin/env python3
"""Figure 2 of the camera-ready, read from results_camera_ready/summary.json.

(a) AUROC of each detector's maximum standardised CUSUM excursion. Bars: before
    the event only (runs that reach the event against runs that do not, with a
    time-matched pseudo-cut for the latter), 95% bootstrap CI. Circles: whole run,
    post-event included (supercritical against subcritical runs).
(b) Same-event timing: agent-graph alarm against the earliest price-side alarm on
    runs where both fire before the event, median and 95% CI, on the coarser-stride
    run quoted in the review discussion and on the headline design.

Run scripts/camera_ready_analyses.py first. `build()` draws without touching the
global style when called with style=False, so a caller can set its own.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OURS, CONTROL, BASE = "#1b6ca8", "#9a9a9a", "#d08c3c"
PLAIN_STYLE = {  # the look used for the paper, in plain matplotlib
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titleweight": "normal", "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
}
ROWS = [  # (signal, label, colour), drawn top to bottom
    ("kappa_bar", r"GeomHerd $\bar\kappa_{OR}$", OURS),
    ("kappa_bar_hop", r"$\bar\kappa_{OR}$, hop metric", OURS),
    ("density", "Graph density", CONTROL),
    ("order_param", "Order-param. oracle", CONTROL),
    ("act_collision", "Action collision", CONTROL),
    ("sandhu", "PG: Ollivier-Ricci", BASE),
    ("srinivasan", "PG: Ricci flow", BASE),
    ("lap_csad", "PG: Lapl. energy", BASE),
    ("jiang", "Co-exceedance", BASE),
    ("lsv", "LSV", BASE),
    ("csad_cck", "CSAD", BASE),
    ("scheffer", "Scheffer CSD", BASE),
    ("aa_mi", "AA-MI", CONTROL),
]
DESIGN = {"E12 (rebuttal)": "Stride 20", "before_after": "Main design"}


def _p(p: float) -> str:
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"$p={m}\times10^{{{int(e)}}}$"
    return rf"$p={p:.3f}$"


PRICE = ["srinivasan", "sandhu", "lap_csad", "jiang"]
PANELS = {"E12 (rebuttal)": "results_submission_2026-07/E12_agent_vs_price_lag/per_trajectory_recall.csv",
          "before_after": "results_rb1/before_after/E02_lead_time_cws_recall/per_trajectory.csv"}


def _split(panel) -> dict:
    """Shares of paired runs in which the agent alarm is first, tied or second, with the
    filter of the paired test (supercritical, an event, both alarms before it)."""
    import numpy as np
    import pandas as pd
    keys = ["sweep_value", "seed"]
    d = panel[panel.supercritical.astype(bool) & panel.has_event.astype(bool)]
    piv = d.pivot_table(index=keys, columns="signal", values="alarm_t", aggfunc="first")
    both = pd.DataFrame({"agent": piv["kappa_bar"],
                         "price": piv[[c for c in PRICE if c in piv.columns]].min(axis=1)}).dropna()
    ev = d.drop_duplicates(subset=keys).set_index(keys)["event_t"].reindex(both.index).to_numpy(float)
    keep = (both.agent.to_numpy(float) < ev) & (both.price.to_numpy(float) < ev) & np.isfinite(ev)
    lag = (both.price - both.agent).to_numpy(float)[keep]
    return {"n": lag.size, "first": float(np.mean(lag > 0)), "tie": float(np.mean(lag == 0)),
            "second": float(np.mean(lag < 0))}


def _head(fig, ax, letter: str, title: str) -> None:
    """Bold panel letter at the figure's left edge, the title right after it."""
    pos = ax.get_position()
    fig.text(0.0, pos.y1 + 0.018, letter, fontweight="bold",
             fontsize=plt.rcParams["font.size"] + 1, ha="left", va="bottom")
    fig.text(0.055, pos.y1 + 0.018, title, ha="left", va="bottom",
             fontsize=plt.rcParams["axes.titlesize"])


def build(summary: dict, style: bool = True, splits: dict | None = None):
    """Figure 2 in the layout of the submitted figure: (a) AUROC bars, (b) the share of
    paired runs in which the agent alarm fires first, with the median lead."""
    import pandas as pd
    if style:
        plt.rcParams.update(PLAIN_STYLE)
    disc = {r["signal"]: r for r in summary["discrimination"]}
    pt = {r["source"]: r for r in summary["paired_timing"]
          if r["agent"] == "kappa_bar" and r["comparator"] == "earliest price-side alarm"}
    if splits is None:
        splits = {src: _split(pd.read_csv(ROOT / rel)) for src, rel in PANELS.items()}
    small = plt.rcParams["legend.fontsize"]

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.1, 3.35),
                                 gridspec_kw={"height_ratios": [3.9, 0.7], "hspace": 0.62})
    fig.subplots_adjust(left=0.33, right=0.97, top=0.94, bottom=0.11)
    pos = bx.get_position()
    bx.set_position([pos.x0, pos.y0, pos.width * 0.66, pos.height])
    rows = [r for r in ROWS if r[0] in disc]
    for i, (sig, _, col) in enumerate(rows):
        r = disc[sig]
        y = len(rows) - 1 - i
        a, lo, hi = r["auroc_pre_event"], r["auroc_pre_event_lo"], r["auroc_pre_event_hi"]
        ax.barh(y, a - 0.3, left=0.3, color=col, height=0.66, edgecolor="none", zorder=2)
        ax.plot([lo, hi], [y, y], color="#222222", lw=0.8, zorder=3)
        ax.plot(r["auroc_whole_run"], y, marker="o", mfc="white", mec="#222222", ms=3.2,
                mew=0.8, ls="none", zorder=4)
    k = disc["kappa_bar"]
    ax.text(k["auroc_pre_event_hi"] + 0.012, len(rows) - 1, f"{k['auroc_pre_event']:.2f}",
            va="center", ha="left", fontsize=small, color=OURS)
    ax.axvline(0.5, color="#bbbbbb", ls="--", lw=0.7, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("AUROC", labelpad=1)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color="#555555", label="pre-event, 95% CI"),
                       Line2D([], [], marker="o", mfc="white", mec="#222222", ms=3.2, mew=0.8,
                              ls="none", label="whole run")],
              loc="lower right", ncol=1, handlelength=1.0, borderaxespad=0.2)

    order = [s for s in ("E12 (rebuttal)", "before_after") if s in pt and s in splits]
    for j, src in enumerate(order):
        y = len(order) - 1 - j
        sp, r = splits[src], pt[src]
        left = 0.0
        for share, col in ((sp["first"], OURS), (sp["tie"], "#d9d9d9"), (sp["second"], BASE)):
            bx.barh(y, share, left=left, color=col, height=0.62, edgecolor="white", lw=0.5)
            left += share
        bx.text(0.02, y, f"{100 * sp['first']:.0f}% first", color="white", va="center",
                ha="left", fontsize=small, fontweight="bold")
        bx.text(1.04, y, f"+{r['median_lag']:.0f} [{r['ci_lo']:.0f}, {r['ci_hi']:.0f}]",
                va="center", ha="left", fontsize=small)
    bx.set_yticks(range(len(order)))
    bx.set_yticklabels([f"{DESIGN[s]}, $n$={pt[s]['n_paired']}" for s in order][::-1])
    bx.tick_params(axis="y", length=0)
    bx.set_xlim(0, 1)
    bx.set_ylim(-0.55, len(order) - 0.45)
    bx.set_xticks([0, 0.5, 1])
    bx.set_xticklabels(["0", "50%", "100%"])
    bx.set_xlabel("share of paired runs (grey: tie)", labelpad=1)
    bx.spines["left"].set_visible(False)
    _head(fig, ax, "a", "Agent-layer scores separate runs before the event")
    _head(fig, bx, "b", "Same event: the agent alarm usually fires first")
    return fig


def main() -> int:
    summary = json.loads((ROOT / "results_camera_ready/summary.json").read_text())
    fig = build(summary)
    out = ROOT / "figures/fig2_money.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
