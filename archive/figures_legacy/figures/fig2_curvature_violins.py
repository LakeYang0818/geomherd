"""
Figure 2 — Curvature distributions across regimes  (Paper 1 §4)

Reads:  results/D2/violin_data.npz
Writes: figures/fig2_curvature_violins.{pdf,png}

Three violins (subcritical / near_critical / supercritical) with mean
markers and a horizontal line at κ = 0. Effect size |d| annotated.
"""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _repo_root() -> Path:
    p = Path(__file__).resolve()
    for par in p.parents:
        if (par / "MAGeomHerd").is_dir() and (par / "common").is_dir():
            return par
    raise RuntimeError("geom-herd repo root not found")


def main():
    repo = _repo_root()
    d2 = repo / "archive" / "results" / "D_series_legacy" / "D2"
    src = d2 / "violin_data.npz"
    eff = d2 / "effect_sizes.json"
    out = Path(__file__).parent

    if not src.exists():
        print(f"[fig2] missing {src} — run D2_curvature_regime.py first.")
        return

    d = np.load(src, allow_pickle=True)
    data = [d["subcritical"], d["near_critical"], d["supercritical"]]
    labels = ["subcritical (s=0.6)", "near-critical (s≈1.0)", "supercritical (s=1.2)"]

    fig, ax = plt.subplots(figsize=(8, 5))
    parts = ax.violinplot(data, showmeans=True, showmedians=False)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(labels, rotation=15)
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax.set_ylabel(r"Edge curvature  $\kappa_{OR}$")
    ax.set_title("D2 — curvature distributions across saturation regimes")

    if eff.exists():
        e = json.loads(eff.read_text())
        es = e.get("effect_sizes", {}).get("coord_vs_frag", {})
        if es and np.isfinite(es.get("cohens_d", float("nan"))):
            ax.text(0.02, 0.95,
                    f"|d| (super vs sub) = {es['cohens_d']:.2f}\n"
                    f"95% CI = [{es['ci_lower']:.2f}, {es['ci_upper']:.2f}]",
                    transform=ax.transAxes, va="top",
                    bbox=dict(facecolor="white", edgecolor="#888"))

    fig.tight_layout()
    fig.savefig(out / "fig2_curvature_violins.png")
    fig.savefig(out / "fig2_curvature_violins.png", dpi=150)
    print(f"wrote {out / 'fig2_curvature_violins.png'}")


if __name__ == "__main__":
    main()
