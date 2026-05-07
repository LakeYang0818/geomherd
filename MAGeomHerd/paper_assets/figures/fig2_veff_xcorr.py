"""Fig 2 — Within-agent-graph cross-correlation: V_eff vs κ̄_OR.

Peak lag is manuscript-bound when only a scalar is available; with a closed
E1 run, prefer ``veff_kappa_xcorr.json`` from ``tools/compute_veff_kappa_xcorr.py``
or the bridged file
``MAGeomHerd/paper_assets/data/fig2_veff_kappa_or_xcorr.json``.

Output: paper/figures/fig2_veff_xcorr.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    PAPER_ASSETS_DATA,
    REPO_ROOT,
    render_status_badge,
    save_figure,
    setup_mpl,
)

# Tuned for manuscript RQ4 row (~one third text width per panel).
_FS_TITLE = 12.0
_FS_AXIS = 10.5
_FS_TICK = 10.0
_FS_LEG = 9.0


def _discover_veff_xcorr_json() -> Optional[Path]:
    """Prefer paper_assets copy, then E1 result dirs (v34d → v34c)."""
    ordered = [
        PAPER_ASSETS_DATA / "fig2_veff_kappa_or_xcorr.json",
        REPO_ROOT / "MAGeomHerd/results/E1_v34d_cws_binary/veff_kappa_xcorr.json",
        REPO_ROOT / "MAGeomHerd/results/E1_v34c_cws_scale2/veff_kappa_xcorr.json",
    ]
    for p in ordered:
        if p.exists():
            return p
    return None


def _parse_curve_payload(data: Dict[str, Any]) -> Optional[Tuple[Any, Any, int, str]]:
    """Return (lags, corr, peak_lag, status) or None."""
    import numpy as np

    # Flat fig2 bridge schema
    lags = data.get("lags")
    xcorr = data.get("xcorr")
    if isinstance(lags, list) and isinstance(xcorr, list) and len(lags) == len(xcorr) and lags:
        peak = data.get("peak_lag")
        if peak is None:
            peak = int(lags[int(np.argmax(np.asarray(xcorr, dtype=float)))])
        else:
            peak = int(peak)
        src = data.get("source", "file")
        status = "realized" if src == "computed" else "binding"
        return (
            np.asarray(lags, dtype=float),
            np.asarray(xcorr, dtype=float),
            peak,
            status,
        )

    # tools/compute_veff_kappa_xcorr.py aggregate (per substrate)
    for key in ("cws", "CWS"):
        block = data.get(key)
        if not isinstance(block, dict):
            continue
        lg = block.get("lag_grid") or block.get("lags")
        mx = block.get("mean_xcorr") or block.get("xcorr")
        if not (isinstance(lg, list) and isinstance(mx, list) and len(lg) == len(mx)):
            continue
        peak_med = block.get("peak_lag_median")
        if peak_med is None:
            arr = np.asarray(mx, dtype=float)
            peak = int(lg[int(np.argmax(np.abs(arr)))])
        else:
            peak = int(round(float(peak_med)))
        return (
            np.asarray(lg, dtype=float),
            np.asarray(mx, dtype=float),
            peak,
            "realized",
        )
    return None


def load_optional_curve():
    path = _discover_veff_xcorr_json()
    if path is None:
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return _parse_curve_payload(data)


def main() -> int:
    plt = setup_mpl()
    import numpy as np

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

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(lags, corr, color="#1976d2", lw=1.75)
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
        r"          $\bar{\kappa}_{\mathrm{OR}}$ leads $\rightarrow$",
        fontsize=_FS_AXIS,
    )
    ax.set_ylabel("Cross-correlation", fontsize=_FS_AXIS)
    ax.set_title(
        r"Agent-graph $V_{\mathrm{eff}}$ vs.\ $\bar{\kappa}_{\mathrm{OR}}$",
        fontsize=_FS_TITLE,
    )
    ax.tick_params(axis="both", labelsize=_FS_TICK)
    ax.legend(loc="upper left", fontsize=_FS_LEG)
    render_status_badge(ax, status)

    fig.tight_layout()
    save_figure(fig, "fig2_veff_xcorr")
    plt.close(fig)
    print(f"  fig2_veff_xcorr.png ({status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
