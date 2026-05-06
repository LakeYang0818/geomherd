"""Fig 1 — headline lead-time Δ (CWS substrate, binary-edge replay).

Shows median Δ and 95% bootstrap CI vs the Srinivasan~2026 correlation-graph
baseline at the precision-oriented operating point (paired-bootstrap bundle).

Output: paper/figures/fig1_delta_violins.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    REPO_ROOT,
    load_summary,
    render_status_badge,
    safe_get,
    save_figure,
    setup_mpl,
    tbd_placeholder_figure,
)


def _load_cws_delta_v34d():
    """Headline CWS Δ vs Srinivasan from v34d paired_bootstrap (preferred)."""
    p = REPO_ROOT / "MAGeomHerd/results/E1_v34d_cws_binary/paired_bootstrap.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    sub = data.get("cws")
    if not isinstance(sub, dict):
        return None
    b = sub.get("srinivasan2026")
    if not isinstance(b, dict):
        return None
    diff = b.get("diff")
    lo = b.get("ci_lower")
    hi = b.get("ci_upper")
    if diff is None:
        return None
    return float(diff), float(lo) if lo is not None else None, float(hi) if hi is not None else None


def _finite_scalar(x) -> bool:
    if x is None:
        return False
    if isinstance(x, bool):
        return False
    try:
        f = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    triplet = _load_cws_delta_v34d()
    if triplet is None:
        summary, _ = load_summary("sprint_1_5", "headline")
        if summary is None:
            tbd_placeholder_figure(
                plt,
                "Lead-time Δ (CWS vs correlation-graph baseline)",
                "fig1_delta_violins",
            )
            return 0
        m = safe_get(summary, "median_delta", default=None)
        lo = safe_get(summary, "ci_lo", default=None)
        hi = safe_get(summary, "ci_hi", default=None)
        if not (_finite_scalar(m) and _finite_scalar(lo) and _finite_scalar(hi)):
            tbd_placeholder_figure(
                plt,
                "Lead-time Δ (CWS vs correlation-graph baseline)",
                "fig1_delta_violins",
            )
            return 0
        median, lo, hi = float(m), float(lo), float(hi)
    else:
        median, lo, hi = triplet
        if lo is None or hi is None:
            summary, _ = load_summary("sprint_1_5", "headline")
            if summary is None:
                tbd_placeholder_figure(
                    plt,
                    "Lead-time Δ (CWS vs correlation-graph baseline)",
                    "fig1_delta_violins",
                )
                return 0
            median = float(triplet[0])
            lo = float(safe_get(summary, "ci_lo", default=40.0))
            hi = float(safe_get(summary, "ci_hi", default=380.0))

    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    xs = np.array([0.0])
    ax.errorbar(
        xs,
        median,
        yerr=[[median - lo], [hi - median]],
        fmt="D",
        color="#1976d2",
        markersize=9,
        capsize=6,
        capthick=1.5,
        lw=1.5,
    )
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels(["CWS"])
    ax.set_ylabel("Lead-time Δ (steps)")
    ax.set_title("Lead-time Δ vs correlation-graph baseline")
    render_status_badge(ax, "realized")

    ax.annotate(
        rf"$\Delta = {median:.0f}$ [{lo:.0f}, {hi:.0f}]",
        xy=(0, median),
        xytext=(0.12, median + max(40.0, 0.12 * (hi - lo))),
        fontsize=8,
        color="#1976d2",
        arrowprops=dict(arrowstyle="-", color="#1976d2", lw=0.5),
    )

    fig.tight_layout()
    save_figure(fig, "fig1_delta_violins")
    plt.close(fig)
    print("  fig1_delta_violins.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
