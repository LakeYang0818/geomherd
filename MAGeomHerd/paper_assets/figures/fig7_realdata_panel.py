"""Fig 7 — 13F retrospective: agent-graph V_eff vs realized stress periods.

App G qualitative figure. Three vertical bands marking GFC, Flash Crash,
COVID; agent-graph V_eff trajectory across 2007–2022.

Output: paper/figures/fig7_realdata_panel.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    REPO_ROOT,
    load_summary, render_status_badge, save_figure, setup_mpl,
    tbd_placeholder_figure, safe_get,
)


def _quarter_start_iso(q: str) -> str:
    y, qn = int(q[:4]), int(q[5:])
    month = {1: 1, 2: 4, 3: 7, 4: 10}[qn]
    return f"{y:04d}-{month:02d}-01"


def _trajectory_from_kappa_history(path: Path):
    import json
    from datetime import datetime

    if not path.exists():
        return None, None, None
    hist = json.loads(path.read_text())
    keys = sorted(hist.keys())
    dates_iso = []
    yvals = []
    for k in keys:
        row = hist.get(k) or {}
        kb = row.get("kappa_bar")
        if kb is not None:
            try:
                fv = float(kb)
            except (TypeError, ValueError):
                continue
        else:
            d = row.get("density")
            if d is None:
                continue
            try:
                fv = float(d)
            except (TypeError, ValueError):
                continue
        dates_iso.append(_quarter_start_iso(k))
        yvals.append(fv)
    if not dates_iso:
        return None, None, None
    dates = [datetime.fromisoformat(d) for d in dates_iso]
    return dates, yvals, r"fund graph density (proxy; $\bar\kappa_{OR}$ pending)"


def main() -> int:
    plt = setup_mpl()
    import numpy as np
    from datetime import datetime

    summary, status = None, "tbd"
    for task in ("v35_realdata", "D_realdata"):
        summary, status = load_summary("sprint_2", task)
        if status != "tbd":
            break
    if status == "tbd":
        # Render the planned 2007-2022 timeline with the three stress bands
        # so the reader can see the figure's intent.
        from datetime import datetime
        fig, ax = plt.subplots(figsize=(7.0, 2.8))
        # Empty axis spanning 2007–2023.
        x_lo = datetime(2007, 1, 1)
        x_hi = datetime(2023, 1, 1)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0, 1)
        bands = [
            ("GFC",         "2007-08-01", "2009-06-30"),
            ("Flash Crash", "2010-05-01", "2010-05-31"),
            ("COVID",       "2020-02-15", "2020-04-30"),
        ]
        for name, lo, hi in bands:
            d_lo = datetime.fromisoformat(lo)
            d_hi = datetime.fromisoformat(hi)
            ax.axvspan(d_lo, d_hi, color="#d32f2f", alpha=0.15)
            ax.text(d_lo, 0.92, name, fontsize=7, color="#d32f2f", weight="bold")
        ax.text(datetime(2014, 1, 1), 0.5, "TBD — agent-graph V_eff trajectory",
                ha="center", va="center", fontsize=11,
                style="italic", color="#888888",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#888888"))
        ax.set_ylabel("Agent-graph V_eff")
        ax.set_title("App G — 13F co-holding agent-graph V_eff (qualitative, TBD)")
        from _common import render_status_badge as _rsb, save_figure as _sf
        _rsb(ax, "tbd")
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout()
        _sf(fig, "fig7_realdata_panel")
        plt.close(fig)
        print("  [TBD] fig7_realdata_panel.png")
        return 0

    dates_iso = safe_get(summary, "dates", default=[])
    veff = safe_get(summary, "veff_trajectory", default=[])
    ylabel = "Agent-graph $V_{\\mathrm{eff}}$"
    if dates_iso and veff:
        dates = [datetime.fromisoformat(d) for d in dates_iso]
        yplot = np.array(veff)
    else:
        hist_path = REPO_ROOT / "MAGeomHerd/data/realdata/fund_graph/kappa_bar_history.json"
        pack = _trajectory_from_kappa_history(hist_path)
        if pack[0] is None:
            tbd_placeholder_figure(plt, "13F retrospective", "fig7_realdata_panel")
            return 0
        dates, yplot, ylabel = pack[0], np.array(pack[1]), pack[2]

    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.plot(dates, yplot, color="#1976d2", lw=1.0)

    if np.all(np.isfinite(yplot)) and float(np.nanmax(np.abs(yplot))) < 1e-9:
        ax.text(
            0.5,
            0.55,
            "Zero-density placeholder (no edges in this 20-fund stub).\n"
            r"Qualitative stress bands only — $\bar{\kappa}_{OR}$ trajectory pending.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            style="italic",
            color="#546e7a",
        )

    # Stress bands.
    bands = [
        ("GFC",         "2007-08-01", "2009-06-30"),
        ("Flash Crash", "2010-05-01", "2010-05-31"),
        ("COVID",       "2020-02-15", "2020-04-30"),
    ]
    for name, lo, hi in bands:
        d_lo = datetime.fromisoformat(lo)
        d_hi = datetime.fromisoformat(hi)
        ax.axvspan(d_lo, d_hi, color="#d32f2f", alpha=0.15)
        ax.text(d_lo, ax.get_ylim()[1] * 0.92, name,
                fontsize=7, color="#d32f2f", weight="bold")

    ax.set_ylabel(ylabel)
    ax.set_title("App G — 13F co-holding fund agent graph (qualitative)")
    render_status_badge(ax, status)

    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    save_figure(fig, "fig7_realdata_panel")
    plt.close(fig)
    print(f"  [{status.upper()}] fig7_realdata_panel.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
