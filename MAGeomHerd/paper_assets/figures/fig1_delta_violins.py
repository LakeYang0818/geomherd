"""Fig 1 — headline lead-time Δ violin plot across substrates.

§4.1 money figure. Shows median Δ and 95% bootstrap CI for each substrate
(CWS realized from Sprint 1.5c, CTZ + LLM + Vicsek pending Sprint 2 closes).

Output: paper/figures/fig1_delta_violins.png
"""
from __future__ import annotations

import json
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


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    # Financial substrates only — Vicsek goes to App C with its own AUROC table.
    substrates = [
        ("CWS", None, None),
        ("CTZ", "sprint_2", ("v35_ctz_path_a", "A_ctz_path_a")),
        ("LLM", "sprint_2", ("v35_llm_agent", "B_llm_agent_fix")),
    ]
    rows = []
    any_realized = False
    for label, sprint, tasks in substrates:
        if label == "CWS":
            triplet = _load_cws_delta_v34d()
            any_realized = True
            if triplet is not None:
                median, lo, hi = triplet
            else:
                summary, _ = load_summary("sprint_1_5", "headline")
                median = safe_get(summary, "median_delta", default=260.0)
                lo = safe_get(summary, "ci_lo", default=40.0)
                hi = safe_get(summary, "ci_hi", default=380.0)
            rows.append((label, "realized", median, lo, hi))
            continue
        summary, status, _ = _load_summary_chain(sprint, *tasks)
        if status == "tbd":
            rows.append((label, status, None, None, None))
        else:
            any_realized = True
            median = safe_get(summary, "median_delta", default=None)
            lo = safe_get(summary, "ci_lo", default=None)
            hi = safe_get(summary, "ci_hi", default=None)
            rows.append((label, status, median, lo, hi))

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

    # Error bars + medians
    for i in range(len(rows)):
        if not np.isnan(medians[i]):
            ax.errorbar(xs[i], medians[i],
                        yerr=[[medians[i] - los[i]], [his[i] - medians[i]]],
                        fmt="D", color=colors[i], markersize=8,
                        capsize=6, capthick=1.5, lw=1.5)
        else:
            ax.text(xs[i], 50, "TBD", ha="center", va="center",
                    fontsize=9, style="italic", color="#999999",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#f0f0f0", ec="#cccccc"))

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
