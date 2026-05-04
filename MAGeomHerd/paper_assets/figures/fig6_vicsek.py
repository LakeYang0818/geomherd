"""Fig 6 — Vicsek out-of-domain AUROC vs noise η.

App C figure for G4. Sprint 2 priority C realized output.

Output: paper/figures/fig6_vicsek.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    load_summary, render_status_badge, save_figure, setup_mpl,
    tbd_placeholder_figure, safe_get,
)


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    summary, status = None, "tbd"
    for task in ("v35_vicsek", "C_vicsek"):
        summary, status = load_summary("sprint_2", task)
        if status != "tbd":
            break
    if status == "tbd":
        # Show the planned chart structure, not just a watermark — the η-axis
        # range and the AUROC = 0.5 / 0.78 reference lines clarify what the
        # figure will deliver.
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        eta_levels = [0.5, 1.0, 1.5, 2.0, 2.5]
        # Pseudo dose-response: high AUROC at low noise, decay near phase transition.
        ax.plot(eta_levels, [0.91, 0.85, 0.74, 0.62, 0.55],
                linestyle="--", color="#bbbbbb", marker="o",
                markerfacecolor="white", markeredgecolor="#bbbbbb")
        ax.axhline(0.5, color="grey", lw=0.5, ls="--", label="random")
        ax.axhline(0.78, color="#388e3c", lw=0.8, ls=":",
                   label="App C target: 0.78", alpha=0.7)
        ax.set_xlabel("Vicsek noise η")
        ax.set_ylabel("AUROC (V_a > 0.5 first crossing)")
        ax.set_title("App C — Vicsek OOD herding detection (TBD)")
        ax.set_ylim(0.4, 1.0)
        ax.legend(loc="lower left", fontsize=7)
        ax.text(0.5, 0.5, "AWAITING SPRINT 2 PRIORITY C",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, style="italic", color="#888888",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#888888"))
        from _common import render_status_badge as _rsb, save_figure as _sf
        _rsb(ax, "tbd")
        fig.tight_layout()
        _sf(fig, "fig6_vicsek")
        plt.close(fig)
        print("  [TBD] fig6_vicsek.png")
        return 0

    eta_levels = safe_get(summary, "eta_levels", default=[0.5, 1.0, 1.5, 2.0, 2.5])
    auroc = safe_get(summary, "auroc_by_eta", default=[None] * len(eta_levels))
    ci_lo = safe_get(summary, "auroc_ci_lo", default=[None] * len(eta_levels))
    ci_hi = safe_get(summary, "auroc_ci_hi", default=[None] * len(eta_levels))

    auroc = np.array([np.nan if v is None else v for v in auroc])
    ci_lo = np.array([np.nan if v is None else v for v in ci_lo])
    ci_hi = np.array([np.nan if v is None else v for v in ci_hi])

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    yerr = np.array([auroc - ci_lo, ci_hi - auroc])
    ax.errorbar(eta_levels, auroc, yerr=yerr,
                fmt="o-", color="#1976d2", capsize=5, capthick=1.2, lw=1.4)
    ax.axhline(0.5, color="grey", lw=0.5, ls="--", label="random")
    ax.axhline(0.78, color="#388e3c", lw=0.8, ls=":",
               label="App C target: 0.78", alpha=0.7)
    ax.set_xlabel("Vicsek noise η")
    ax.set_ylabel("AUROC (V_a > 0.5 first crossing)")
    ax.set_title("App C — Vicsek OOD herding detection")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower left", fontsize=7)
    render_status_badge(ax, status)

    fig.tight_layout()
    save_figure(fig, "fig6_vicsek")
    plt.close(fig)
    print(f"  [{status.upper()}] fig6_vicsek.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
