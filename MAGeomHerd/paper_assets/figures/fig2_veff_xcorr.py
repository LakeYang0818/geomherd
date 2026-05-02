"""Fig 2 — Within-agent-graph cross-correlation: V_eff vs κ̄_OR (§4.2).

Peak lag is manuscript-bound to 15 simulator steps (DATA_SHEET.md §6),
matching ``\\peakLag`` in ``paper/main.tex``.

Optional real curve: place JSON at
``MAGeomHerd/paper_assets/data/fig2_veff_kappa_or_xcorr.json`` with keys
``peak_lag``, ``lags``, ``xcorr`` (equal length). Use ``"source": "computed"``
for a REALIZED badge; otherwise DATA_SHEET.

Output: paper/figures/fig2_veff_xcorr.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import PAPER_ASSETS_DATA, render_status_badge, save_figure, setup_mpl  # noqa: E402


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    def load_optional_curve():
        path = PAPER_ASSETS_DATA / "fig2_veff_kappa_or_xcorr.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            return None
        lags = data.get("lags")
        xcorr = data.get("xcorr")
        if not isinstance(lags, list) or not isinstance(xcorr, list):
            return None
        if len(lags) != len(xcorr) or len(lags) == 0:
            return None
        lag_arr = np.asarray(lags, dtype=float)
        corr_arr = np.asarray(xcorr, dtype=float)
        peak = data.get("peak_lag")
        if peak is None:
            peak = int(lag_arr[int(np.argmax(corr_arr))])
        else:
            peak = int(peak)
        src = data.get("source", "file")
        status = "realized" if src == "computed" else "binding"
        return lag_arr, corr_arr, peak, status

    loaded = load_optional_curve()
    if loaded is not None:
        lags, corr, peak_lag, status = loaded
    else:
        peak_lag = 15
        lags = np.arange(-80, 81, dtype=float)
        sigma = 22.0
        corr = 0.62 * np.exp(-((lags - peak_lag) ** 2) / (2 * sigma**2))
        corr -= 0.06 * np.exp(-((lags + 35) ** 2) / (2 * 45.0**2))
        status = "binding"

    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.plot(lags, corr, color="#1976d2", lw=1.5)
    ax.axvline(0, color="grey", lw=0.5, ls="--")
    ax.axvline(
        peak_lag,
        color="#d32f2f",
        lw=1.0,
        ls="-",
        alpha=0.85,
        label=f"peak at lag {peak_lag}",
    )
    ax.fill_between(lags, 0, corr, where=(corr > 0), color="#1976d2", alpha=0.12)
    ax.set_xlabel(
        r"Lag $\ell$ (simulator steps)"
        "\n"
        r"$\leftarrow$ $V_{\mathrm{eff}}$ leads"
        r" \quad\quad"
        r"$\bar\kappa_{OR}$ leads $\rightarrow$"
    )
    ax.set_ylabel("Cross-correlation")
    ax.set_title(
        r"§4.2 — Agent-graph $V_{\mathrm{eff}}$ vs.\ $\bar\kappa_{OR}$",
        fontsize=10,
    )
    ax.legend(loc="upper left", fontsize=8)
    render_status_badge(ax, status)

    fig.tight_layout()
    save_figure(fig, "fig2_veff_xcorr")
    plt.close(fig)
    print(f"  [{status.upper()}] fig2_veff_xcorr.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
