"""Fig 5 — pedagogical schematic: agent graph → curvature → herding.

§3 conceptual figure. Three panels: (a) agent interaction graph, (b) ORC
curvature drop on edges, (c) herding event downstream. Self-explanatory and
data-free, so it's always REALIZED.

Output: paper/figures/fig5_pedagogical.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    render_status_badge, save_figure, setup_mpl,
)


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.6))
    rng = np.random.default_rng(2026)

    # Panel A: agent graph (random geometric layout, edges shaded by weight)
    ax = axes[0]
    n = 14
    pos = rng.uniform(0, 1, size=(n, 2))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pos[i] - pos[j])
            if d < 0.35:
                ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                        color="#90a4ae", lw=0.5, alpha=0.7)
    ax.scatter(pos[:, 0], pos[:, 1], s=70, c="#1976d2",
               edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_title("(a) Agent interaction graph")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Panel B: ORC curvature rises into coordination (high-similarity regime)
    ax = axes[1]
    t = np.linspace(0, 200, 200)
    kappa = 0.2 + 0.3 / (1 + np.exp(-(t - 100) / 15)) + rng.standard_normal(200) * 0.02
    ax.plot(t, kappa, color="#1976d2", lw=1.4)
    ax.axhline(0.30, color="#d32f2f", lw=0.8, ls="--", alpha=0.7,
               label="θ_geom = 0.30")
    ax.fill_between(t, kappa, kappa.max() + 0.05, where=(kappa > 0.30),
                    color="#d32f2f", alpha=0.15)
    ax.set_title("(b) Mean ORC κ̄_OR(t)")
    ax.set_xlabel("t (steps)")
    ax.set_ylabel("κ̄_OR")
    ax.legend(loc="upper right", fontsize=7)

    # Panel C: herding downstream — order parameter rises after curvature drop
    ax = axes[2]
    t = np.linspace(0, 200, 200)
    order = 0.05 + 0.7 / (1 + np.exp(-(t - 130) / 10)) + rng.standard_normal(200) * 0.01
    ax.plot(t, order, color="#388e3c", lw=1.4)
    ax.axhline(0.5, color="#d32f2f", lw=0.8, ls="--", alpha=0.7,
               label="V_a = 0.5 threshold")
    ax.axvspan(140, 200, color="#d32f2f", alpha=0.10, label="herding event")
    ax.set_title("(c) Order parameter V_a(t)")
    ax.set_xlabel("t (steps)")
    ax.set_ylabel("V_a")
    ax.legend(loc="upper left", fontsize=7)

    render_status_badge(axes[2], "realized", loc="lower right")

    fig.suptitle(
        r"Geometry leads herding: $\bar\kappa_{OR}$ rises before the order parameter",
        fontsize=10,
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig5_pedagogical")
    plt.close(fig)
    print("  fig5_pedagogical.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
