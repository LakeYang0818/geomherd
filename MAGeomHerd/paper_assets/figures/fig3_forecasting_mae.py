"""Fig 3 — Cascade-window forecasting MAE (§4.4 / G3).

Bars match ``DATA_SHEET.md`` §5 and ``paper/tables/tab_forecasting_mae.tex``.
When Sprint~3 publishes true per-seed rliable aggregates, optionally drop a JSON
at ``MAGeomHerd/paper_assets/data/fig3_forecasting_mae.json`` with the same
schema (see below) and ``"source": "computed"`` for a REALIZED badge.

Schema for optional JSON::
    {
      "source": "computed",
      "rows": [
        {"label": "GeomHerd triplet", "iqm": 0.012, "ci_lo": 0.010, "ci_hi": 0.014},
        ...
      ]
    }

Output: paper/figures/fig3_forecasting_mae.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import PAPER_ASSETS_DATA, render_status_badge, save_figure, setup_mpl  # noqa: E402

# DATA_SHEET.md §5 — keep synchronized with tab_forecasting_mae.tex
_BINDING_ROWS: list[tuple[str, float, tuple[float, float]]] = [
    (r"GeomHerd ($\bar\kappa$, $\tau_{\mathrm{sing}}$, $V_{\mathrm{eff}}$)", 0.012, (0.010, 0.014)),
    ("Bury2021 DL-EWS", 0.016, (0.014, 0.019)),
    ("Tessera2026 AA-MI", 0.017, (0.014, 0.020)),
    ("Gong2023 Lap-CSAD", 0.017, (0.015, 0.020)),
    ("Sandhu2016 Forman-Ricci", 0.018, (0.016, 0.021)),
    ("CSAD", 0.018, (0.016, 0.021)),
    ("Srinivasan2026", 0.019, (0.017, 0.022)),
    ("PH L1", 0.019, (0.016, 0.022)),
    ("Price AR", 0.022, (0.019, 0.026)),
]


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

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    xs = np.arange(len(rows))
    colors = ["#1976d2" if i == 0 else "#90a4ae" for i in range(len(rows))]
    ax.bar(xs, iqms, color=colors, edgecolor="white", yerr=[err_lo, err_hi], capsize=2.5, lw=0.8)
    for i, v in enumerate(iqms):
        ax.text(xs[i], min(v + err_hi[i], ax.get_ylim()[1]) * 1.01, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("IQM MAE (log-return; lower is better)")
    ax.set_title("§4.4 — Cascade-window forecasting (CWS)", fontsize=10)
    render_status_badge(ax, status)

    fig.tight_layout()
    save_figure(fig, "fig3_forecasting_mae")
    plt.close(fig)
    print(f"  [{status.upper()}] fig3_forecasting_mae.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
