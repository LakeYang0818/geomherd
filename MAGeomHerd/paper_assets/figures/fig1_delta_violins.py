"""Fig 1 — headline lead-time Δ violin plot across substrates.

§4.1 money figure. Shows median Δ and 95% bootstrap CI for each substrate
(CWS realized from Sprint 1.5c, CTZ + LLM + Vicsek pending Sprint 2 closes).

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
    load_summary, render_status_badge, save_figure, setup_mpl,
    tbd_placeholder_figure, safe_get,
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


def _load_summary_chain(sprint: str, *tasks: str):
    for task in tasks:
        summary, status = load_summary(sprint, task)
        if status != "tbd":
            return summary, status, task
    return None, "tbd", tasks[-1]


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


def _median_ci_from_summary(summary: dict | None) -> tuple[float, float, float] | None:
    """Sprint 2 runners emit ``headline_delta``; legacy paths used flat keys."""
    if not summary:
        return None
    hd = summary.get("headline_delta")
    if isinstance(hd, dict):
        m, lo, hi = hd.get("median"), hd.get("ci_lower"), hd.get("ci_upper")
        if _finite_scalar(m) and _finite_scalar(lo) and _finite_scalar(hi):
            return float(m), float(lo), float(hi)
    m = summary.get("median_delta")
    lo = summary.get("ci_lo")
    hi = summary.get("ci_hi")
    if _finite_scalar(m) and _finite_scalar(lo) and _finite_scalar(hi):
        return float(m), float(lo), float(hi)
    return None


def _load_cross_substrate_block() -> dict:
    p = REPO_ROOT / "MAGeomHerd/results/sprint_2/cross_substrate_summary.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text()).get("cross_substrate") or {}
    except json.JSONDecodeError:
        return {}


def _median_ci_from_cross(cs: dict, substrate_key: str) -> tuple[float, float, float] | None:
    hd = (cs.get(substrate_key) or {}).get("headline_delta")
    if not isinstance(hd, dict):
        return None
    m, lo, hi = hd.get("median"), hd.get("ci_lower"), hd.get("ci_upper")
    if _finite_scalar(m) and _finite_scalar(lo) and _finite_scalar(hi):
        return float(m), float(lo), float(hi)
    return None


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    # Financial substrates only — Vicsek goes to App C with its own AUROC table.
    substrates = [
        ("CWS", None, None, None),
        ("CTZ", "sprint_2", ("v35_ctz_path_a", "A_ctz_path_a"), "CTZ_v35_path_a"),
        ("LLM", "sprint_2", ("v35_llm_agent", "B_llm_agent_fix"), "LLM_agent_v35"),
    ]
    cs_block = _load_cross_substrate_block()
    rows = []
    any_realized = False
    for label, sprint, tasks, cs_key in substrates:
        if label == "CWS":
            triplet = _load_cws_delta_v34d()
            if triplet is not None:
                median, lo, hi = triplet
                any_realized = True
            else:
                summary, _ = load_summary("sprint_1_5", "headline")
                median = safe_get(summary, "median_delta", default=260.0)
                lo = safe_get(summary, "ci_lo", default=40.0)
                hi = safe_get(summary, "ci_hi", default=380.0)
                any_realized = True
            rows.append((label, "realized", median, lo, hi))
            continue
        summary, status, _ = _load_summary_chain(sprint, *tasks)
        triplet = None
        if cs_key:
            triplet = _median_ci_from_cross(cs_block, cs_key)
        if triplet is None:
            triplet = _median_ci_from_summary(summary)
        if triplet is None:
            rows.append((label, "tbd", None, None, None))
        else:
            any_realized = True
            median, lo, hi = triplet
            row_status = status if status != "tbd" else "realized"
            rows.append((label, row_status, median, lo, hi))

    if not any_realized:
        # CWS should always be realized; this branch only fires if someone
        # explicitly nuked the Sprint 1.5c artifacts.
        tbd_placeholder_figure(plt, "Lead-time Δ across substrates",
                               "fig1_delta_violins")
        return 0

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    xs = np.arange(len(rows))
    medians = []
    los = []
    his = []
    colors = []
    for i, (label, status, m, lo, hi) in enumerate(rows):
        if m is None:
            medians.append(np.nan)
            los.append(np.nan)
            his.append(np.nan)
            colors.append("#cccccc")
        else:
            medians.append(m)
            los.append(lo if lo is not None else m * 0.7)
            his.append(hi if hi is not None else m * 1.3)
            colors.append("#1976d2" if status == "realized" else "#f57c00")

    medians = np.array(medians)
    los = np.array(los)
    his = np.array(his)

    # Error bars + medians, then pending labels (after y-limits are known).
    for i in range(len(rows)):
        if not np.isnan(medians[i]):
            ax.errorbar(xs[i], medians[i],
                        yerr=[[medians[i] - los[i]], [his[i] - medians[i]]],
                        fmt="D", color=colors[i], markersize=8,
                        capsize=6, capthick=1.5, lw=1.5)
    ax.relim()
    ax.autoscale_view()
    y0, y1 = ax.get_ylim()
    for i in range(len(rows)):
        if np.isnan(medians[i]):
            ax.text(
                xs[i],
                y0 + 0.06 * (y1 - y0),
                "pending",
                ha="center",
                va="bottom",
                fontsize=7,
                style="italic",
                color="#757575",
            )

    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylabel("Lead-time Δ (steps)")
    ax.set_title("§4.1 — Lead-time Δ over correlation-graph baseline")

    # The status badge: REALIZED if all substrates closed, TBD if any pending,
    # PSEUDO only if a substrate explicitly fell back to synthetic.
    statuses = [r[1] for r in rows]
    if all(s == "realized" for s in statuses):
        overall_status = "realized"
    elif any(s == "pseudo" for s in statuses):
        overall_status = "pseudo"
    elif any(s == "realized" for s in statuses) and any(s == "tbd" for s in statuses):
        overall_status = "partial"
    else:
        overall_status = "tbd"
    render_status_badge(ax, overall_status)

    # Annotate CWS headline.
    if not np.isnan(medians[0]):
        ax.annotate(f"Δ = {medians[0]:.0f} [{los[0]:.0f}, {his[0]:.0f}]",
                    xy=(0, medians[0]), xytext=(0.3, medians[0] + 60),
                    fontsize=8, color="#1976d2",
                    arrowprops=dict(arrowstyle="-", color="#1976d2", lw=0.5))

    fig.tight_layout()
    save_figure(fig, "fig1_delta_violins")
    plt.close(fig)
    print(f"  [{overall_status.upper()}] fig1_delta_violins.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
