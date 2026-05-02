"""
Figure 4 — V_eff vs saturation s = κ/κ_c  (Paper 1 §6 / D3)

Reads:  results/D3/veff_by_s.npz, collapse_stats.json
Writes: figures/fig4_veff_curve.{pdf,png}

Three lines (coarse / fine / action) with seed-level error bands; vertical
dashed line at s = 1; annotation of K_2*.
"""

from __future__ import annotations

import json
from pathlib import Path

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
    d3 = repo / "archive" / "results" / "D_series_legacy" / "D3"
    src = d3 / "veff_by_s.npz"
    stats_p = d3 / "collapse_stats.json"
    out = Path(__file__).parent
    if not src.exists():
        print(f"[fig4] missing {src} — run D3_veff_collapse.py first.")
        return

    d = np.load(src)
    sats = d["saturations"]
    streams = {"coarse": d["v_eff_coarse"], "fine": d["v_eff_fine"], "action": d["v_eff_action"]}
    colors = {"coarse": "#a82525", "fine": "#2566a8", "action": "#2da82d"}

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, arr in streams.items():
        mu = np.nanmean(arr, axis=1)
        sd = np.nanstd(arr, axis=1)
        ax.plot(sats, mu, marker="o", label=f"V_eff ({label})", color=colors[label])
        ax.fill_between(sats, mu - sd, mu + sd, color=colors[label], alpha=0.15)

    ax.axvline(1.0, color="grey", linestyle="--", linewidth=0.8, label="s = 1 (κ_c)")
    ax.set_xlabel(r"saturation  $s = \kappa / \kappa_c$")
    ax.set_ylabel("Effective vocabulary  V_eff = exp(H(p))")
    ax.set_title("D3 — codebook utilization collapses at the herding threshold")

    if stats_p.exists():
        c = json.loads(stats_p.read_text())
        K2_star = c.get("bic", {}).get("K2_star")
        if K2_star is not None:
            ax.text(0.02, 0.05, f"K_2* = {K2_star} (BIC)",
                    transform=ax.transAxes,
                    bbox=dict(facecolor="white", edgecolor="#888"))

    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig4_veff_curve.png")
    fig.savefig(out / "fig4_veff_curve.png", dpi=150)
    print(f"wrote {out / 'fig4_veff_curve.png'}")


if __name__ == "__main__":
    main()
