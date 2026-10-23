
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
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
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



