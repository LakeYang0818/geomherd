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
    ("kappa_bar", r"GeomHerd $\bar\kappa$", OURS),
    ("kappa_bar_hop", r"$\bar\kappa$, hop metric", OURS),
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
DESIGN = {"E12 (rebuttal)": "Stride-20 run", "before_after": "Headline design"}


def _p(p: float) -> str:
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"$p={m}\times10^{{{int(e)}}}$"
    return rf"$p={p:.3f}$"


def _head(fig, ax, letter: str, title: str) -> None:
    """Bold panel letter at the figure's left edge, the title right after it."""
    pos = ax.get_position()
    fig.text(0.0, pos.y1 + 0.014, letter, fontweight="bold",
             fontsize=plt.rcParams["font.size"] + 1, ha="left", va="bottom")
    fig.text(0.055, pos.y1 + 0.014, title, ha="left", va="bottom",
             fontsize=plt.rcParams["axes.titlesize"])


def build(summary: dict, style: bool = True):
    if style:
        plt.rcParams.update(PLAIN_STYLE)
    disc = {r["signal"]: r for r in summary["discrimination"]}
    pt = [r for r in summary["paired_timing"]
          if r["agent"] == "kappa_bar" and r["comparator"] == "earliest price-side alarm"]

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.3, 4.3),
                                 gridspec_kw={"height_ratios": [3.4, 1.0], "hspace": 0.85})
    fig.subplots_adjust(left=0.37, right=0.92, top=0.94, bottom=0.09)
    rows = [r for r in ROWS if r[0] in disc]
    for i, (sig, _, col) in enumerate(rows):
        r = disc[sig]
        y = len(rows) - 1 - i
        a, lo, hi = r["auroc_pre_event"], r["auroc_pre_event_lo"], r["auroc_pre_event_hi"]
        ax.barh(y, a - 0.3, left=0.3, color=col, height=0.64, edgecolor="none", zorder=2)
        ax.plot([lo, hi], [y, y], color="#222222", lw=0.8, zorder=3)
        ax.plot(r["auroc_whole_run"], y, marker="o", mfc="white", mec="#222222", ms=3.4,
                mew=0.8, ls="none", zorder=4)
    k = disc["kappa_bar"]
    ax.text(k["auroc_pre_event_hi"] + 0.012, len(rows) - 1, f"{k['auroc_pre_event']:.2f}",
            va="center", ha="left", fontsize=plt.rcParams["legend.fontsize"], color=OURS)
    ax.axvline(0.5, color="#bbbbbb", ls="--", lw=0.7, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("AUROC", labelpad=1)
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color="#555555", label="pre-event, 95% CI"),
                        Line2D([], [], marker="o", mfc="white", mec="#222222", ms=3.4, mew=0.8,
                               ls="none", label="whole run")],
               loc="upper left", bbox_to_anchor=(0.0, ax.get_position().y0 - 0.004),
               bbox_transform=fig.transFigure, ncol=1, handlelength=1.0, borderaxespad=0.0)

    for j, r in enumerate(pt):
        y = len(pt) - 1 - j
        bx.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=OURS, lw=1.6, solid_capstyle="butt")
        bx.plot(r["median_lag"], y, "o", color=OURS, ms=4)
        bx.text(r["ci_hi"] + 5, y, f"{100 * r['frac_agent_first']:.0f}% first\n{_p(r['p_value'])}",
                va="center", ha="left", fontsize=plt.rcParams["legend.fontsize"])
    bx.axvline(0, color="#777777", lw=0.6, ls=":")
    bx.set_yticks(range(len(pt)))
    bx.set_yticklabels([f"{DESIGN.get(r['source'], r['source'])}\n$n={r['n_paired']}$"
                        for r in pt][::-1])
    bx.tick_params(axis="y", length=0)
    bx.set_ylim(-0.6, len(pt) - 0.4)
    bx.set_xlim(-10, 110)
    bx.set_xlabel("lead over price-side alarm (steps)")
    bx.spines["left"].set_visible(False)
    _head(fig, ax, "a", "Agent-layer scores separate runs before the event")
    _head(fig, bx, "b", "Agent alarm precedes the price-side alarm")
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
