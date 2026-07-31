"""Rebuild Figure 2 (the headline results) under the AAAI-compliant style.

Demonstrates the three fixes the current figure needs:
  * two greyscale-separated colours instead of blue-vs-salmon (delta_grey 30 -> 56)
  * hatch + direct value labels so the ours/baseline split survives greyscale
  * the graph-density control shown honestly rather than omitted

Run:  python remake_fig2.py
Out:  out/fig2.pdf, out/fig2.png, out/fig2_grey.png   <- open the _grey one
"""

import matplotlib.pyplot as plt
import numpy as np

from geomherd_style import (
    INK,
    MUTED,
    SERIES,
    TEXT_WIDTH_IN,
    savefig_aaai,
    use_aaai_style,
)

use_aaai_style(base_font_pt=9.0)

OURS, COMP, CTRL = SERIES[0], SERIES[1], SERIES[2]

# ---------------------------------------------------------------- panel (a)
# AUROC on the continuous score, supercritical vs subcritical.
# Numbers from Table 3 / Sec 3.2 of the current manuscript.
rows = [
    ("GeomHerd $\\bar{\\kappa}^{+}_{OR}$ (ours)", 0.921, "ours"),
    ("Graph density (control)",                   0.974, "control"),
    ("Sandhu 2016 (price graph)",                 0.588, "base"),
    ("Srinivasan 2026 (price graph)",             0.586, "base"),
    ("CSAD / CCK (dispersion)",                   0.511, "base"),
    ("Lap-CSAD",                                  0.510, "base"),
    ("Scheffer CSD",                              0.491, "base"),
    ("Jiang 2023 (point proc.)",                  0.481, "base"),
    ("LSV 1992 (trade flow)",                     0.438, "base"),
    ("AA-MI (Tessera 2026)",                      0.434, "base"),
]
rows = sorted(rows, key=lambda r: r[1])

style_of = {
    "ours":    dict(color=OURS.color, hatch="",    edgecolor=INK),
    "control": dict(color="white",    hatch="xxx", edgecolor=INK),
    "base":    dict(color=COMP.color, hatch="///", edgecolor=INK),
}

fig, (axa, axb) = plt.subplots(
    2, 1, figsize=(TEXT_WIDTH_IN, 4.6), gridspec_kw={"height_ratios": [3.1, 1.0]}
)

y = np.arange(len(rows))
for i, (label, val, kind) in enumerate(rows):
    axa.barh(i, val, height=0.68, linewidth=0.6, **style_of[kind])
    # direct value label -> readable with zero colour information
    axa.text(val + 0.008, i, f"{val:.2f}", va="center", ha="left",
             fontsize=9, color=INK)

axa.axvline(0.5, color=INK, linestyle=(0, (2, 2)), linewidth=0.7, zorder=0)
axa.text(0.5, len(rows) - 0.3, " chance", fontsize=9, color=MUTED, va="top")

axa.set_yticks(y)
axa.set_yticklabels([r[0] for r in rows], fontsize=9)
axa.set_xlim(0.40, 1.03)
axa.set_xlabel("AUROC (continuous score, supercritical vs subcritical)")
axa.set_title(
    "(a) The curvature score separates regimes; price-graph baselines sit at chance",
    loc="left", fontsize=9,
)
axa.grid(axis="x", zorder=0)
axa.set_axisbelow(True)

# an honest caption-level note on the density control, drawn inside the axes
axa.annotate(
    "density is a strong but undifferentiated\nco-activity control (no sign structure)",
    xy=(0.974, [r[2] for r in rows].index("control")),
    xytext=(0.66, [r[2] for r in rows].index("control") - 2.6),
    fontsize=9, color=MUTED,
    arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.6),
)

# ---------------------------------------------------------------- panel (b)
agent_first, price_first = 0.681, 0.319
axb.barh(0, agent_first, height=0.5, color=OURS.color, edgecolor=INK, linewidth=0.6)
axb.barh(0, price_first, left=agent_first, height=0.5,
         color=COMP.color, hatch="///", edgecolor=INK, linewidth=0.6)

axb.text(agent_first / 2, 0, "agent graph first\n68.1%", ha="center", va="center",
         fontsize=9, color="white", fontweight="bold")
axb.text(agent_first + price_first / 2, 0, "price first\n31.9%", ha="center",
         va="center", fontsize=9, color="white", fontweight="bold")

axb.set_xlim(0, 1)
axb.set_ylim(-0.75, 0.62)
axb.set_yticks([])
axb.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
axb.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
axb.set_xlabel("Share of co-firing trajectories ($n=361$ paired)")
axb.set_title(
    "(b) On the same event, the agent-graph alarm fires first "
    "(median $+80$ steps, sign-flip $p<10^{-4}$)",
    loc="left", fontsize=9,
)
axb.grid(False)
for side in ("left", "bottom"):
    axb.spines[side].set_visible(side == "bottom")

fig.tight_layout(h_pad=1.6)
written = savefig_aaai(fig, "fig2", outdir="out")
print("wrote:", *written, sep="\n  ")

