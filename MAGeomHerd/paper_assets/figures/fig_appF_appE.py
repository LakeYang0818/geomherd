"""Fig App F — firing-time ablation grid (heatmap) and AFR-3 vs ORC.

Sprint 3 T3.3 + T3.5 outputs feed App F panel A and B.

Outputs:
- paper/figures/fig_appF_firing_grid.png     (panel A, T3.3)
- paper/figures/fig_appF_afr3_vs_orc.png     (panel B, T3.5)
- paper/figures/fig_appE_sensitivity.png     (Sprint 4 S1)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    MAGEOM_RESULTS,
    REPO_ROOT,
    load_summary, render_status_badge, save_figure, setup_mpl,
    tbd_placeholder_figure, safe_get,
)


def _sprint3_csv(*relative_parts: str) -> Path:
    """Prefer MAGeomHerd/results (actual sprint outputs); fall back to repo-root results/."""
    rel = Path(*relative_parts)
    candidates = [
        MAGEOM_RESULTS / rel,
        REPO_ROOT / "results" / rel,
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def panel_firing_grid():
    plt = setup_mpl()
    import numpy as np

    summary, status = load_summary("sprint_3", "T3_3_firing_time")
    csv_path = _sprint3_csv("sprint_3", "T3_3_firing_time", "grid.csv")

    if status == "tbd" or not csv_path.exists():
        # Render the 5x5 grid axes as a wireframe so reviewers can see
        # the planned heatmap structure.
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        theta_geom_grid = [0.30, 0.35, 0.40, 0.45, 0.50]
        theta_event_grid = [0.05, 0.10, 0.15, 0.20, 0.25]
        empty = np.full((len(theta_geom_grid), len(theta_event_grid)), np.nan)
        ax.imshow(empty, cmap="Greys", aspect="auto", origin="lower",
                  vmin=0, vmax=1)
        ax.set_xticks(range(len(theta_event_grid)))
        ax.set_xticklabels([f"{c:.2f}" for c in theta_event_grid])
        ax.set_yticks(range(len(theta_geom_grid)))
        ax.set_yticklabels([f"{r:.2f}" for r in theta_geom_grid])
        ax.set_xlabel("θ_event")
        ax.set_ylabel("θ_geom")
        ax.set_title("App F panel A — firing-time grid (TBD)")
        # Annotate every cell with TBD.
        for i in range(len(theta_geom_grid)):
            for j in range(len(theta_event_grid)):
                ax.text(j, i, "TBD", ha="center", va="center",
                        fontsize=7, color="#bbbbbb", style="italic")
        from _common import render_status_badge as _rsb, save_figure as _sf
        _rsb(ax, "tbd", loc="upper left")
        fig.tight_layout()
        _sf(fig, "fig_appF_firing_grid")
        plt.close(fig)
        print("  [TBD] fig_appF_firing_grid.png")
        return

    import pandas as pd
    import numpy.ma as ma
    from matplotlib import colormaps

    df = pd.read_csv(csv_path)
    pivot = df.pivot(index="theta_geom", columns="theta_event", values="median_delta")

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    arr = pivot.values.astype(float)
    masked = ma.masked_invalid(arr)
    n_valid = int(np.ma.count(masked))
    cmap = colormaps["viridis"].copy()
    cmap.set_bad(color="#f5f5f5")
    im = ax.imshow(masked, cmap=cmap, aspect="auto", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:.2f}" for r in pivot.index])
    ax.set_xlabel("θ_event")
    ax.set_ylabel("θ_geom")
    ax.set_title("App F panel A — median Δ per (θ_geom, θ_event)")
    fig.colorbar(im, ax=ax, label="median Δ (steps)")

    if n_valid == 0:
        ax.text(
            0.5,
            0.5,
            "No valid median Δ (all NaN in grid.csv)\n"
            "Re-run T3.3 after fixing κ vs event timeline alignment",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            style="italic",
            color="#616161",
        )
        grid_badge = "partial"
    else:
        grid_badge = status

    # Highlight the best operating point.
    best = safe_get(summary, "best_operating_point", default=None)
    if best is not None:
        try:
            tg = best["theta_geom"]
            te = best["theta_event"]
            tg_idx = list(pivot.index).index(tg)
            te_idx = list(pivot.columns).index(te)
            ax.scatter(te_idx, tg_idx, s=120, marker="*",
                       c="white", edgecolors="black", linewidths=1.5,
                       label=f"best: Δ={best['median_delta']:.0f}")
            ax.legend(loc="upper right", fontsize=7)
        except (KeyError, ValueError):
            pass

    render_status_badge(ax, grid_badge, loc="upper left")
    if safe_get(summary, "status") == "synthetic_surrogate" or (
        str(safe_get(summary, "source", default="")).upper().find("SYNTHETIC") >= 0
    ):
        fig.text(
            0.5,
            0.01,
            "Synthetic surrogate grid for visualization QA — regenerate after "
            "production T3.3 run.",
            ha="center",
            fontsize=6,
            color="#757575",
            style="italic",
        )
    fig.tight_layout()
    save_figure(fig, "fig_appF_firing_grid")
    plt.close(fig)
    print(f"  [{grid_badge.upper()}] fig_appF_firing_grid.png")


def panel_afr3_vs_orc():
    plt = setup_mpl()
    import numpy as np

    summary, status = load_summary("sprint_3", "T3_5_afr3_vs_orc")
    csv_path = _sprint3_csv("sprint_3", "T3_5_afr3_vs_orc", "per_seed.csv")

    if status == "tbd" or not csv_path.exists():
        # Render the planned 2-panel structure as a wireframe.
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
        axes[0].set_xlabel("ORC mean")
        axes[0].set_ylabel("AFR-3 mean")
        axes[0].set_xlim(0.2, 0.6)
        axes[0].set_ylim(0.2, 0.6)
        axes[0].plot([0.2, 0.6], [0.2, 0.6], color="grey", lw=0.5, ls="--")
        axes[0].set_title("per-seed correlation (TBD)")
        axes[0].text(0.5, 0.5, "TBD",
                     transform=axes[0].transAxes, ha="center", va="center",
                     fontsize=18, style="italic", color="#bbbbbb", weight="bold")
        axes[1].bar([0, 1], [1.0, 1.0],
                    color=["#e0e0e0", "#e0e0e0"], edgecolor="white")
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(["ORC", "AFR-3"])
        axes[1].set_ylabel("median compute (s, ORC = 1.0)")
        axes[1].set_title("compute cost ratio (TBD)")
        axes[1].text(0, 0.5, "TBD", ha="center", va="center",
                     fontsize=10, style="italic", color="#888888")
        axes[1].text(1, 0.5, "TBD", ha="center", va="center",
                     fontsize=10, style="italic", color="#888888")
        from _common import render_status_badge as _rsb, save_figure as _sf
        _rsb(axes[0], "tbd", loc="lower right")
        fig.tight_layout()
        _sf(fig, "fig_appF_afr3_vs_orc")
        plt.close(fig)
        print("  [TBD] fig_appF_afr3_vs_orc.png")
        return

    import pandas as pd
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))

    # Left: scatter of AFR-3 mean vs ORC mean per seed.
    ax = axes[0]
    ax.scatter(df["orc_mean"], df["afr3_mean"], s=20, color="#1976d2", alpha=0.7)
    lims = [min(df["orc_mean"].min(), df["afr3_mean"].min()),
            max(df["orc_mean"].max(), df["afr3_mean"].max())]
    ax.plot(lims, lims, color="grey", lw=0.5, ls="--")
    ax.set_xlabel("ORC mean")
    ax.set_ylabel("AFR-3 mean")
    median_corr = safe_get(summary, "median_corr_afr3_orc", default=0.0)
    ax.set_title(f"per-seed correlation, median ρ = {median_corr:.3f}")

    # Right: compute-time bar.
    ax = axes[1]
    median_compute = safe_get(summary, "median_afr3_compute_s", default=0.0)
    ax.bar([0, 1], [1.0, max(median_compute, 0.01)],
           color=["#1976d2", "#f57c00"], edgecolor="white")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ORC", "AFR-3"])
    ax.set_ylabel("median compute (s, ORC = 1.0)")
    ax.set_title("compute cost ratio")

    render_status_badge(axes[0], status, loc="lower right")
    fig.tight_layout()
    save_figure(fig, "fig_appF_afr3_vs_orc")
    plt.close(fig)
    print(f"  [{status.upper()}] fig_appF_afr3_vs_orc.png")


def panel_appE_sensitivity():
    plt = setup_mpl()
    import numpy as np

    summary, status = load_summary("sprint_4", "S1_appE_sensitivity")
    by_cell = safe_get(summary, "by_cell", default=[]) if summary else []

    params_meta = [
        ("N",         "Population size N",       [200, 500, 1000]),
        ("T_w",       "Window length T_w",       [80, 120, 160]),
        ("sigma",     "CWS noise σ",             [0.05, 0.10, 0.20]),
        ("theta_LLM", "LLM temperature θ_LLM",   [0.3, 0.5, 0.7]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.0))
    for idx, (param, label, default_levels) in enumerate(params_meta):
        ax = axes[idx // 2, idx % 2]
        cells = [c for c in by_cell if c.get("param") == param]
        if not cells:
            xs = np.arange(len(default_levels))
            ax.set_xticks(xs)
            ax.set_xticklabels([str(l) for l in default_levels])
            ax.set_xlabel(label)
            ax.set_ylabel("Δ (steps)")
            ax.set_ylim(0, 400)
            ax.text(
                0.5,
                0.55,
                "Awaiting Sprint 4 S1 outputs\n"
                "(run sprint4/S1_appE_sensitivity after prerequisites)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                style="italic",
                color="#757575",
            )
            ax.axhline(0, color="grey", lw=0.4, ls="-", alpha=0.4)
            continue
        levels = [c["level"] for c in cells]
        medians = [c.get("median_delta") for c in cells]
        los = [c.get("ci_lo") for c in cells]
        his = [c.get("ci_hi") for c in cells]
        medians = np.array([np.nan if v is None else v for v in medians], dtype=float)
        los = np.array([np.nan if v is None else v for v in los], dtype=float)
        his = np.array([np.nan if v is None else v for v in his], dtype=float)
        xs = np.arange(len(levels))
        yerr = np.array([medians - los, his - medians])
        ax.errorbar(xs, medians, yerr=yerr, fmt="o-",
                    color="#1976d2", capsize=4, capthick=1.0, lw=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(l) for l in levels])
        ax.set_xlabel(label)
        ax.set_ylabel("Δ (steps)")
        ax.axhline(0, color="grey", lw=0.5, ls="-", alpha=0.35)

    overall_status = status if status in ("realized", "pseudo") else "tbd"
    render_status_badge(axes[1, 1], overall_status, loc="lower right")
    fig.suptitle("App E — sensitivity of headline Δ to hyperparameters",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig_appE_sensitivity")
    plt.close(fig)
    print(f"  [{overall_status.upper()}] fig_appE_sensitivity.png")


def main() -> int:
    panel_firing_grid()
    panel_afr3_vs_orc()
    panel_appE_sensitivity()
    return 0


if __name__ == "__main__":
    sys.exit(main())
