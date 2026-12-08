#!/usr/bin/env python3
"""Figure 2 of the camera-ready, read from results_camera_ready/summary.json.

(a) Regime separation on the submission design: pre-event AUROC (bars, 95% CI)
    -- only snapshots before the event, runs without an event cut at a
    time-matched pseudo-event -- with the whole-run AUROC as an open marker.
    Controls (density, the action marginal, the order-parameter oracle) are
    shown, not hidden: density separates the regimes at least as well.
(b) Same-event timing: agent-graph alarm against the earliest price-side alarm
    on runs where both fire before the event. Top row: the frozen run quoted in
    the rebuttal; bottom row: its replication on the headline design.

Run scripts/camera_ready_analyses.py first.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OURS, CONTROL, BASE = "#1b6ca8", "#8a8a8a", "#c44e52"
ROWS = [  # (signal, label, colour), drawn top to bottom
    ("kappa_bar", r"GeomHerd $\bar\kappa$ (ours)", OURS),
    ("kappa_bar_hop", r"$\bar\kappa$, hop metric (ours)", OURS),
    ("density", "graph density (control)", CONTROL),
    ("order_param", "order-param. oracle (control)", CONTROL),
    ("act_collision", "action collision (control)", CONTROL),
    ("sandhu", "price graph: ORC, corr. distance", BASE),
    ("srinivasan", "price graph: Ricci flow + surgery", BASE),
    ("lap_csad", "price graph: Laplacian energy", BASE),
    ("jiang", "co-exceedance proxy", BASE),
    ("lsv", "LSV 1992", BASE),
    ("csad_cck", "CSAD (CCK)", BASE),
    ("scheffer", "Scheffer CSD", BASE),
    ("aa_mi", "AA-MI (Tessera)", CONTROL),
]


def _p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"$p={m}\times10^{{{int(e)}}}$"
    return rf"$p={p:.3f}$"


def main() -> int:
    s = json.loads((ROOT / "results_camera_ready/summary.json").read_text())
    disc = {r["signal"]: r for r in s["discrimination"]}
    pt = [r for r in s["paired_timing"] if r["agent"] == "kappa_bar"
          and r["comparator"] == "earliest price-side alarm"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0.6})
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.4, 4.0),
                                 gridspec_kw={"height_ratios": [3.1, 1.0], "hspace": 0.55})
    rows = [r for r in ROWS if r[0] in disc]
    for i, (sig, label, col) in enumerate(rows):
        r = disc[sig]
        y = len(rows) - 1 - i
        a, lo, hi = r["auroc_pre_event"], r["auroc_pre_event_lo"], r["auroc_pre_event_hi"]
        ax.barh(y, a - 0.3, left=0.3, color=col, height=0.62, alpha=1.0 if col == OURS else 0.8,
                edgecolor="white", lw=0.4, zorder=3)
        ax.plot([lo, hi], [y, y], color="#222222", lw=0.8, zorder=4)
        ax.plot(r["auroc_whole_run"], y, marker="o", mfc="white", mec="#222222", ms=3.2,
                mew=0.7, zorder=5)
        ax.text(0.307, y, f"{a:.2f}", va="center", ha="left", fontsize=6.2, color="white",
                fontweight="bold" if col == OURS else "normal", zorder=6)
    ax.axvline(0.5, color="#bbbbbb", ls="--", lw=0.8, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows][::-1], fontsize=6.6)
    ax.set_xlim(0.3, 1.06)
    ax.set_xlabel("AUROC, supercritical vs subcritical (bar: pre-event, 95% CI;  o: whole run)",
                  fontsize=6.4)
    ax.set_title("(a) Regime separation before the event", loc="left", fontsize=7.4,
                 fontweight="bold", pad=3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)

    labels = {"E12 (rebuttal)": "separate run (rebuttal)", "before_after": "headline design"}
    for j, r in enumerate(pt):
        y = len(pt) - 1 - j
        bx.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=OURS, lw=1.6, solid_capstyle="butt")
        bx.plot(r["median_lag"], y, "o", color=OURS, ms=4)
        bx.text(r["ci_hi"] + 4, y,
                f"{labels.get(r['source'], r['source'])}: n={r['n_paired']}, "
                f"{100 * r['frac_agent_first']:.0f}% first, {_p(r['p_value'])}",
                va="center", fontsize=6.3)
    bx.axvline(0, color="#555555", lw=0.6, ls=":")
    bx.set_ylim(-0.7, len(pt) - 0.3)
    bx.set_xlim(-10, 200)
    bx.set_yticks([])
    bx.set_xlabel("agent-graph alarm lead over earliest price-side alarm (steps; median, 95% CI)",
                  fontsize=6.4)
    bx.set_title("(b) Same event, same run: agent graph vs price side", loc="left",
                 fontsize=7.4, fontweight="bold", pad=3)
    for sp in ("top", "right", "left"):
        bx.spines[sp].set_visible(False)
    out = ROOT / "figures/fig2_money"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", facecolor="white", dpi=300)
    print(f"wrote {out}.pdf/.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
