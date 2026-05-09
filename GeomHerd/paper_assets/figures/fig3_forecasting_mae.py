"""Fig 3 — Cascade-window forecasting MAE (§4.4 / G3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import PAPER_ASSETS_DATA, render_status_badge, save_figure, setup_mpl  # noqa: E402

_FS_SUPTITLE = 18.5
_FS_YLABEL = 12.5
_FS_XTICK = 11.5
_FS_YTICK = 11.0
_FS_BAR_TOP = 10.5

_BINDING_ROWS: list[tuple[str, float, tuple[float, float]]] = [
    (
        r"GeomHerd ($\bar{\kappa}_{\mathrm{OR}}^{+}$, $\tau_{\mathrm{sing}}$, $V_{\mathrm{eff}}$)",
        0.012,
        (0.010, 0.014),
    ),
    ("Bury2021 DL-EWS", 0.016, (0.014, 0.019)),
    ("AA-MI (Tessera2026)", 0.017, (0.014, 0.020)),
    ("Lap-CSAD (Huang2023)", 0.017, (0.015, 0.020)),
    ("Sandhu2016 Forman-Ricci", 0.018, (0.016, 0.021)),
    ("CSAD", 0.018, (0.016, 0.021)),
    ("Srinivasan2026", 0.019, (0.017, 0.022)),
    ("PH L1", 0.019, (0.016, 0.022)),
    ("Price AR", 0.022, (0.019, 0.026)),
]


def _xtick_label_for_plot(canonical: str) -> str:
    """Shorter / broken x tick text so mathtext does not collide with the y-axis."""
    c = canonical.strip()
    if c.startswith("GeomHerd"):
        return (
            "GeomHerd\n"
            + r"$\bar{\kappa}_{\mathrm{OR}}^{+}$, $\tau_{\mathrm{sing}}$, $V_{\mathrm{eff}}$"
        )
    return canonical


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    path = PAPER_ASSETS_DATA / "fig3_forecasting_mae.json"
    if path.exists():
        try:
            data = json.loads(path.read_text())
            rows_in = data.get("rows", [])
            parsed: list[tuple[str, float, tuple[float, float]]] = []
            for r in rows_in:
                parsed.append(
                    (
                        str(r["label"]),
                        float(r["iqm"]),
                        (float(r["ci_lo"]), float(r["ci_hi"])),
                    )
                )
            rows = parsed if parsed else _BINDING_ROWS
            status = "realized" if data.get("source") == "computed" else "binding"
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            rows, status = _BINDING_ROWS, "binding"
    else:
        rows, status = _BINDING_ROWS, "binding"

    labels = [r[0] for r in rows]
    iqms = np.array([r[1] for r in rows])
    err_lo = np.array([r[1] - r[2][0] for r in rows])
    err_hi = np.array([r[2][1] - r[1] for r in rows])

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9.2, 5.55),
        sharey=True,
        gridspec_kw={"hspace": 0.44, "wspace": 0.24},
    )
    axes_flat = axes.ravel()
    splits = np.array_split(np.arange(len(rows)), 4)
    ymax = float((iqms + err_hi).max() * 1.07)

    for ax_idx, idx_chunk in enumerate(splits):
        ax = axes_flat[ax_idx]
        if len(idx_chunk) == 0:
            ax.set_visible(False)
            continue
        xs = np.arange(len(idx_chunk))
        loc_iqms = iqms[idx_chunk]
        loc_lo = err_lo[idx_chunk]
        loc_hi = err_hi[idx_chunk]
        colors = ["#1976d2" if int(i) == 0 else "#90a4ae" for i in idx_chunk]
        ax.bar(
            xs,
            loc_iqms,
            width=0.68,
            color=colors,
            edgecolor="white",
            yerr=[loc_lo, loc_hi],
            capsize=3.2,
            lw=0.85,
            error_kw={"elinewidth": 0.85, "capthick": 0.85},
        )
        for j, v in enumerate(loc_iqms):
            ax.text(
                xs[j],
                min(v + loc_hi[j], ymax) * 1.006,
                f"{v:.3f}",
                ha="center",
                fontsize=_FS_BAR_TOP,
            )
        ax.set_xticks(xs)
        xrot = 15 if ax_idx in (0, 1) else 20
        xfs = _FS_XTICK
        ax.set_xticklabels(
            [_xtick_label_for_plot(labels[i]) for i in idx_chunk],
            rotation=xrot,
            ha="center",
            fontsize=xfs,
        )
        ax.set_ylim(0.0, ymax)
        ax.tick_params(axis="y", labelsize=_FS_YTICK)

    fig.supylabel(
        "IQM MAE (log-return; lower is better)",
        fontsize=_FS_YLABEL,
        x=0.018,
    )
    fig.tight_layout(
        rect=[0.032, 0.09, 0.995, 0.995],
        pad=0.12,
        h_pad=0.55,
        w_pad=0.35,
    )
    _title_gap = 0.016
    top_row = [axes[0, 0], axes[0, 1]]
    y1 = max(ax.get_position().y1 for ax in top_row)
    fig.suptitle(
        "Cascade-window forecasting MAE (CWS)",
        fontsize=_FS_SUPTITLE,
        y=min(y1 + _title_gap, 0.999),
        va="bottom",
    )
    render_status_badge(axes_flat[0], status)

    save_figure(fig, "fig3_forecasting_mae")
    plt.close(fig)
    print("  fig3_forecasting_mae.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
