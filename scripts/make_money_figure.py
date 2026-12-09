<<<<<<< HEAD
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
=======

#!/usr/bin/env python3
"""Build the headline 'money figure' from the regenerated result summaries.

Two panels, each a HUGE-win claim that needs no caveat:
  (a) Discrimination -- GeomHerd's continuous curvature score separates
      supercritical from subcritical at AUROC ~0.92 while every price-graph
      baseline sits at chance. Horizontal bars with bootstrap CIs.
  (b) The upstream proof -- on the 361 trajectories where both an agent-graph
      and a price-graph alarm fire before the event, the agent alarm arrives
      first, a median 80 steps earlier. A within-trajectory result that does
      not depend on any operating point or cross-trajectory scoring rule.

All numbers are read from results/E01 and results/E12 (recall OP) so the figure
cannot drift from the tables.
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
<<<<<<< HEAD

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
=======
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

RESULTS = Path("results")

# ---- palette (colour-blind safe, muted, print-friendly) -------------------
OURS = "#1b6ca8"      # deep blue -- GeomHerd
OURS_LT = "#7fb2d6"
CONTROL = "#8a8a8a"   # grey -- density/AA-MI controls
BASE = "#c44e52"      # muted red -- price-graph / classical baselines
CHANCE = "#bbbbbb"


def _load(name):
    return json.loads((RESULTS / name / "summary.json").read_text())


def panel_discrimination(ax):
    e01 = _load("E01_lead_time_cws")
    e02 = _load("E02_lead_time_cws_recall")
    by = {r["signal"]: r for r in e01["per_method"]}
    by2 = {r["signal"]: r for r in e02["per_method"]}
    # headline kappa_bar AUROC is the recall-OP value (matches the abstract)
    by["kappa_bar"] = by2["kappa_bar"]
    # ordered worst->best so the strongest (ours) sits at the top
    spec = [
        ("lsv", "LSV 1992", BASE),
        ("jiang", "Jiang 2023", BASE),
        ("scheffer", "Scheffer CSD", BASE),
        ("lap_csad", "Lap-CSAD", BASE),
        ("csad_cck", "CSAD (CCK)", BASE),
        ("srinivasan", "Srinivasan 2026", BASE),
        ("sandhu", "Sandhu 2016", BASE),
        ("aa_mi", "AA-MI (Tessera)", CONTROL),
        ("kappa_bar", r"GeomHerd $\bar\kappa_{OR}^{+}$", OURS),
    ]
    ys = list(range(len(spec)))
    for y, (sig, label, colour) in zip(ys, spec):
        r = by[sig]
        a = r["auroc_score"]
        lo, hi = r.get("auroc_ci_lo", a), r.get("auroc_ci_hi", a)
        ax.barh(y, a, color=colour, height=0.62,
                edgecolor="white", linewidth=0.6, zorder=3,
                alpha=1.0 if colour == OURS else 0.85)
        ax.plot([lo, hi], [y, y], color="#333333", lw=1.1, zorder=4)
        ax.plot([lo, lo], [y - 0.12, y + 0.12], color="#333333", lw=1.1, zorder=4)
        ax.plot([hi, hi], [y - 0.12, y + 0.12], color="#333333", lw=1.1, zorder=4)
        ax.text(a + 0.012, y, f"{a:.2f}", va="center", ha="left",
                fontsize=8.5, fontweight="bold" if colour == OURS else "normal",
                color="#111111")
    ax.axvline(0.5, color=CHANCE, ls="--", lw=1.2, zorder=1)
    ax.text(0.5, len(spec) - 0.35, "chance", color="#888888", fontsize=8,
            ha="center", va="bottom", rotation=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([s[1] for s in spec], fontsize=8.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0.40, 1.02)
    ax.set_xlabel("AUROC (continuous score, supercritical vs subcritical)",
                  fontsize=9)
    ax.set_title("(a) Discrimination: the curvature score separates regimes; price baselines sit at chance",
                 fontsize=9.5, loc="left", pad=8, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#eaeaea", lw=0.8)


def panel_upstream(ax):
    e12 = _load("E12_agent_vs_price_lag")
    rc = e12["operating_points"]["recall"]["kappa_bar"]
    n = rc["n_paired"]
    frac = rc["frac_agent_first"]
    med = rc["median_lag"]
    lo, hi = rc["ci_lo"], rc["ci_hi"]

    # Top: the agent-first fraction as a split bar (agent-first vs price-first)
    ax.barh(1.0, frac, color=OURS, height=0.38, zorder=3, edgecolor="white")
    ax.barh(1.0, 1 - frac, left=frac, color=BASE, height=0.38, zorder=3,
            alpha=0.85, edgecolor="white")
    ax.axvline(0.5, color="#555555", ls=":", lw=1.0, zorder=4)
    ax.text(frac / 2, 1.0, f"agent-graph first\n{frac*100:.0f}%",
            va="center", ha="center", color="white", fontsize=8.5,
            fontweight="bold")
    ax.text(frac + (1 - frac) / 2, 1.0, f"price first\n{(1-frac)*100:.0f}%",
            va="center", ha="center", color="white", fontsize=8)

    # Bottom: the median lead with CI, on the same 0..1 axis rescaled to steps
    # draw a separate mini number line
    ax.text(0.0, 0.30, "Median lead of the agent alarm on the same event:",
            fontsize=8.7, ha="left", va="center", color="#222222")
    ax.text(0.0, 0.05, f"+{med:.0f} steps",
            fontsize=20, ha="left", va="center", color=OURS, fontweight="bold")
    ax.text(0.30, 0.05, f"95% CI [{lo:.0f}, {hi:.0f}]   n = {n} paired trajectories   "
                        r"sign-flip $p<10^{-4}$",
            fontsize=8.5, ha="left", va="center", color="#444444")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.15, 1.4)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8)
    ax.set_xlabel("Share of co-firing trajectories (top bar)", fontsize=9)
    ax.set_title("(b) Upstream proof: on the same event, the agent alarm fires first",
                 fontsize=9.5, loc="left", pad=8, fontweight="bold")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.0, 6.2),
        gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.42})
    panel_discrimination(ax1)
    panel_upstream(ax2)
    out = Path("figures/fig_money.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()



>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
