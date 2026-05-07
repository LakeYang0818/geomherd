"""Fig 6 — Vicsek out-of-domain headline curve vs noise η.

Uses Sprint 2 ``v35_vicsek/summary.json`` when present. Per-η AUROC-style
series may appear as ``eta_levels`` / ``auroc_by_eta``; otherwise we plot the
rescore bundle ``v35_vicsek_rescore/vicsek_rescore_summary.json`` (median
geometric score vs η) when available.

Output: paper/figures/fig6_vicsek.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    REPO_ROOT,
    load_summary, render_status_badge, save_figure, setup_mpl,
    safe_get,
)

# Tuned for manuscript RQ4 row (~one third text width per panel).
_FS_TITLE = 12.0
_FS_AXIS = 10.5
_FS_TICK = 10.0
_FS_LEG = 9.0
_FS_NOTE = 7.5


def _rescore_curve() -> Optional[Tuple[List[float], List[float], str]]:
    p = REPO_ROOT / "MAGeomHerd/results/sprint_2/v35_vicsek_rescore/vicsek_rescore_summary.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    pes = data.get("per_eta_score") or {}
    if not pes:
        return None
    rule = str(data.get("recommended_rule", "at_event"))
    etas: List[float] = []
    meds: List[float] = []
    for k in sorted(pes.keys(), key=lambda x: float(x)):
        etas.append(float(k))
        meds.append(float(pes[k]["median_score"]))
    return etas, meds, rule


def _legacy_auroc_curve(summary: Dict[str, Any]):
    eta_levels = safe_get(summary, "eta_levels", default=None)
    auroc = safe_get(summary, "auroc_by_eta", default=None)
    if not eta_levels or not auroc:
        return None
    ci_lo = safe_get(summary, "auroc_ci_lo", default=None)
    ci_hi = safe_get(summary, "auroc_ci_hi", default=None)
    return eta_levels, auroc, ci_lo, ci_hi


def main() -> int:
    plt = setup_mpl()
    import numpy as np

    summary, status = None, "tbd"
    for task in ("v35_vicsek", "C_vicsek"):
        summary, status = load_summary("sprint_2", task)
        if status != "tbd":
            break

    if status == "tbd":
        fig, ax = plt.subplots(figsize=(6.0, 3.5))
        eta_levels = [0.5, 1.0, 1.5, 2.0, 2.5]
        ax.plot(eta_levels, [0.91, 0.85, 0.74, 0.62, 0.55],
                linestyle="--", color="#bbbbbb", marker="o",
                markerfacecolor="white", markeredgecolor="#bbbbbb", markersize=7)
        ax.axhline(0.5, color="grey", lw=0.5, ls="--", label="random")
        ax.axhline(0.78, color="#388e3c", lw=0.8, ls=":",
                   label="App C target: 0.78", alpha=0.7)
        ax.set_xlabel("Vicsek noise η", fontsize=_FS_AXIS)
        ax.set_ylabel("AUROC (V_a > 0.5 first crossing)", fontsize=_FS_AXIS)
        ax.set_title("Vicsek OOD herding detection (TBD)", fontsize=_FS_TITLE)
        ax.set_ylim(0.4, 1.0)
        ax.tick_params(axis="both", labelsize=_FS_TICK)
        ax.legend(loc="lower left", fontsize=_FS_LEG)
        ax.text(0.5, 0.5, "AWAITING SPRINT 2 PRIORITY C",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11.5, style="italic", color="#888888",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#888888"))
        render_status_badge(ax, "tbd")
        fig.tight_layout()
        save_figure(fig, "fig6_vicsek")
        plt.close(fig)
        print("  fig6_vicsek.png (tbd)")
        return 0

    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    packed = _legacy_auroc_curve(summary or {})
    rescore = _rescore_curve()

    # Prefer headline rescore (at_event AUROC / geometry score vs η), then legacy
    # per-η AUROC series; pooled horizontal AUROC is last-resort (often misleading
    # on the η axis unless explicitly annotated).
    if rescore is not None:
        etas, meds, rule = rescore
        ax.plot(etas, meds, "o-", color="#1976d2", lw=1.55, markersize=7)
        ax.set_ylabel(
            r"Median $\bar{\kappa}_{\mathrm{OR}}(\tau^\star)$ at regime onset",
            fontsize=_FS_AXIS,
        )
        ax.set_title(f"Vicsek regime separation ({rule})", fontsize=_FS_TITLE)
        # Do not overlay headline AUROC here: y is a geometry score, not AUROC.
    elif packed is not None:
        eta_levels, auroc, ci_lo, ci_hi = packed
        auroc_a = np.array([np.nan if v is None else float(v) for v in auroc])
        n = len(eta_levels)
        lo_a = np.array([
            np.nan if ci_lo is None or i >= len(ci_lo) or ci_lo[i] is None
            else float(ci_lo[i]) for i in range(n)])
        hi_a = np.array([
            np.nan if ci_hi is None or i >= len(ci_hi) or ci_hi[i] is None
            else float(ci_hi[i]) for i in range(n)])
        yerr = np.array([auroc_a - lo_a, hi_a - auroc_a])
        ax.errorbar(eta_levels, auroc_a, yerr=yerr,
                    fmt="o-", color="#1976d2", capsize=5, capthick=1.2, lw=1.55)
        ax.set_ylabel("AUROC", fontsize=_FS_AXIS)
        ax.set_title("Vicsek OOD herding detection", fontsize=_FS_TITLE)
    else:
        glo = safe_get(summary, "auroc", default=None)
        ci = safe_get(summary, "auroc_ci", default=[None, None])
        if glo is None:
            fig2, ax2 = plt.subplots(figsize=(6.0, 3.5))
            ax2.axis("off")
            ax2.text(0.5, 0.5, "Add eta_levels/auroc_by_eta to summary\n"
                               "or run scripts/vicsek_rescore.py",
                     ha="center", va="center", fontsize=11)
            render_status_badge(ax2, status)
            fig2.tight_layout()
            save_figure(fig2, "fig6_vicsek")
            plt.close(fig2)
            print("  fig6_vicsek.png (minimal)")
            return 0
        # Pooled AUROC: draw constant band vs η grid so the x-axis matches Vicsek sweep.
        eta_markers = [0.5, 1.0, 1.6, 2.0, 2.5]
        glo_f = float(glo)
        ax.plot(eta_markers, [glo_f] * len(eta_markers), "o-", color="#1976d2",
                lw=1.55, markersize=6,
                label=f"pooled AUROC={glo_f:.2f} (legacy max rule)")
        if isinstance(ci, (list, tuple)) and len(ci) == 2 \
                and ci[0] is not None and ci[1] is not None:
            lo_c, hi_c = float(ci[0]), float(ci[1])
            ax.fill_between(eta_markers, lo_c, hi_c, color="#1976d2", alpha=0.12)
        ax.set_xlim(0.35, 2.65)
        ax.set_ylabel("AUROC", fontsize=_FS_AXIS)
        ax.set_title("Vicsek (pooled AUROC; prefer rescore for headline)", fontsize=_FS_TITLE)
        ax.text(
            0.02,
            0.06,
            "Flat curve = single pooled AUROC from summary.json,\n"
            "not per-\\(\\eta\\) discrimination; run vicsek_rescore for headline.",
            transform=ax.transAxes,
            fontsize=_FS_NOTE,
            color="#616161",
            va="bottom",
        )

    ax.set_xlabel("Vicsek noise η", fontsize=_FS_AXIS)
    if rescore is not None:
        ax.margins(y=0.12)
    else:
        ax.axhline(0.5, color="grey", lw=0.5, ls="--", label="random")
        ax.axhline(0.78, color="#388e3c", lw=0.8, ls=":",
                   label="App C target: 0.78", alpha=0.7)
        ax.set_ylim(0.4, 1.0)
        ax.legend(loc="lower left", fontsize=_FS_LEG)
    ax.tick_params(axis="both", labelsize=_FS_TICK)
    render_status_badge(ax, status)
    fig.tight_layout()
    save_figure(fig, "fig6_vicsek")
    plt.close(fig)
    print(f"  fig6_vicsek.png ({status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
