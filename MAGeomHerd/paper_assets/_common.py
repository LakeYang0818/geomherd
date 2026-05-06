"""Shared utilities for figure and table generators.

Every generator follows the same pattern:
    from _common import load_summary, render_status_badge, save_figure, save_table

Figures and tables are written next to the manuscript under paper/figures/
and paper/tables/.

Figure build modes
------------------
Pass ``--draft`` to any figure script to draw provenance corner badges
(REALIZED / DATA_SHEET / PARTIAL / …).  Default (camera-ready / NeurIPS):
no badges — omit the flag or pass ``--final`` explicitly.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results"
MAGEOM_RESULTS = REPO_ROOT / "MAGeomHerd" / "results"
PAPER_ASSETS_DATA = REPO_ROOT / "MAGeomHerd" / "paper_assets" / "data"
ASSETS_FIG = REPO_ROOT / "paper" / "figures"
ASSETS_TAB = REPO_ROOT / "paper" / "tables"


def load_summary(sprint: str, task: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Try to load summary.json for a given sprint task.

    Returns
    -------
    (summary_dict, status)
        summary_dict is None when the file does not exist.
        status is one of: "realized", "pseudo", "tbd".
    """
    candidates = [
        MAGEOM_RESULTS / sprint / task / "summary.json",
        RESULTS_ROOT / sprint / task / "summary.json",
        REPO_ROOT / sprint / task / "summary.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                summary = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            inner_status = summary.get("status", "ok")
            if inner_status == "synthetic_surrogate" or inner_status == "pseudo":
                return summary, "pseudo"
            return summary, "realized"
    return None, "tbd"


STATUS_COLORS = {
    "realized": "#2e7d32",  # green (pill mode only)
    "pseudo":   "#f57c00",  # amber
    "tbd":      "#757575",  # grey
    "partial":  "#455a64",  # blue-grey — some substrates pending
    "binding":  "#1565c0",  # blue — manuscript-bound, replaces sprint pickle
}

STATUS_LABELS = {
    "realized": "REALIZED",
    "pseudo":   "PSEUDO",
    "tbd":      "TBD",
    "partial":  "PARTIAL",
    "binding":  "DATA_SHEET",
}

# Muted ink colours for minimal badge (matches serif body text better than solid pills)
STATUS_INK = {
    "realized": "#2e5d1f",
    "pseudo":   "#bf360c",
    "tbd":      "#424242",
    "partial":  "#37474f",
    "binding":  "#0d47a1",
}


def status_badges_enabled(argv: Optional[Sequence[str]] = None) -> bool:
    """Return True only for internal ``--draft`` builds (corner provenance tags).

    Camera-ready default is **off**.  Optional env override for CI:
    ``MAGEOM_FIGURE_BADGES=1`` forces badges on; ``MAGEOM_FIGURE_BADGES=0``
    forces them off regardless of argv.
    """
    env = os.environ.get("MAGEOM_FIGURE_BADGES", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on", "draft"):
        return True
    a = list(sys.argv if argv is None else argv)
    if "--final" in a:
        return False
    return "--draft" in a


def render_status_badge(
    ax,
    status: str,
    loc: str = "upper right",
    *,
    style: str = "minimal",
    enabled: Optional[bool] = None,
) -> None:
    """Draw a small provenance tag. Default ``minimal`` = light frame + muted text
    (less “UI sticker” than the legacy saturated pill). Use ``style=\"pill\"``
    for the original high-contrast badges."""
    if enabled is False or (enabled is None and not status_badges_enabled()):
        return
    label = STATUS_LABELS.get(status, status.upper())
    if style == "pill":
        color = STATUS_COLORS.get(status, STATUS_COLORS["tbd"])
        bbox = dict(boxstyle="round,pad=0.3", fc=color, ec="none", alpha=0.85)
        text_kwargs = dict(
            fontsize=7,
            color="white",
            weight="bold",
            bbox=bbox,
        )
    else:
        ink = STATUS_INK.get(status, STATUS_INK["tbd"])
        bbox = dict(boxstyle="round,pad=0.28", fc="#fafafa", ec="#cfd8dc",
                     lw=0.75, alpha=0.96)
        text_kwargs = dict(
            fontsize=6,
            color=ink,
            style="normal",
            bbox=bbox,
        )
    if loc == "upper right":
        ax.text(0.99, 0.99, label, transform=ax.transAxes,
                ha="right", va="top", **text_kwargs)
    elif loc == "upper left":
        ax.text(0.01, 0.99, label, transform=ax.transAxes,
                ha="left", va="top", **text_kwargs)
    elif loc == "lower right":
        ax.text(0.99, 0.01, label, transform=ax.transAxes,
                ha="right", va="bottom", **text_kwargs)
    elif loc == "lower left":
        ax.text(0.01, 0.01, label, transform=ax.transAxes,
                ha="left", va="bottom", **text_kwargs)


def setup_mpl():
    """Apply consistent matplotlib styling. Called once per figure script."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi":        150,
        "savefig.dpi":       300,
        "font.family":       "serif",
        "font.size":         9,
        "axes.titlesize":    10,
        "axes.labelsize":    9,
        "legend.fontsize":   8,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })
    return plt


def save_figure(fig, name: str) -> Path:
    """Save a figure as .png under paper/figures/."""
    ASSETS_FIG.mkdir(parents=True, exist_ok=True)
    png_path = ASSETS_FIG / f"{name}.png"
    fig.savefig(png_path, bbox_inches="tight")
    return png_path


def save_table(content: str, name: str) -> Path:
    """Save a LaTeX table fragment that main.tex pulls in via \\input{}."""
    ASSETS_TAB.mkdir(parents=True, exist_ok=True)
    path = ASSETS_TAB / f"{name}.tex"
    path.write_text(content)
    return path


def tbd_placeholder_figure(plt, title: str, name: str, height: float = 3.0):
    """Standard '[TBD] — awaiting real data' placeholder figure.

    Used by every generator when no summary.json exists yet. Looks
    intentionally muted so reviewers know it's a stub.
    """
    fig, ax = plt.subplots(figsize=(7, height))
    ax.axis("off")
    ax.text(0.5, 0.6, title, ha="center", va="center",
            fontsize=14, weight="bold", color="#333333")
    ax.text(0.5, 0.4,
            "[TBD] — awaiting real data\n"
            "Re-run after sprint completes to populate.",
            ha="center", va="center",
            fontsize=10, style="italic", color="#666666")
    render_status_badge(ax, "tbd", loc="upper right")
    fig.tight_layout()
    save_figure(fig, name)
    plt.close(fig)
    print(f"  [TBD] {name}.png")


def tbd_placeholder_table(name: str, ncols: int, headers: list[str], note: str = "") -> Path:
    """Standard '[TBD]' placeholder table fragment."""
    col_spec = "l" + "c" * (ncols - 1)
    header_row = " & ".join(headers) + r" \\"
    body_rows = []
    for _ in range(3):
        cells = [r"\textit{TBD}"] * ncols
        body_rows.append(" & ".join(cells) + r" \\")
    body = "\n  ".join(body_rows)
    note_line = f"\n  \\multicolumn{{{ncols}}}{{l}}{{\\footnotesize \\textit{{{note}}}}} \\\\\n" if note else ""
    content = (
        "\\begin{tabular}{" + col_spec + "}\n"
        "  \\toprule\n"
        "  " + header_row + "\n"
        "  \\midrule\n"
        "  " + body + note_line +
        "  \\bottomrule\n"
        "\\end{tabular}\n"
    )
    return save_table(content, name)


def safe_get(summary: Optional[Dict], *keys: str, default: Any = None) -> Any:
    """Walk nested dict keys, return default if any step is missing."""
    if summary is None:
        return default
    cur = summary
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur
