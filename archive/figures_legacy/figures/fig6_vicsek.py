"""
Figure 6 — D6: Vicsek cross-domain (Paper 1 §10)

Three panels:
  (a) Polarization φ vs noise η — order-disorder transition.
  (b) Curvature distribution histograms at one disordered η and one
      ordered η, on the same axes.
  (c) Position-quiver snapshot at the most-ordered η.

Reads:
  results/D6/eta_sweep.npz
  results/D6/curvature_distributions.npz
  results/D6/snapshots.npz

Writes:
  figures/fig6_vicsek.{pdf,png}
"""

from __future__ import annotations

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
    src = repo / "archive" / "results" / "D_series_legacy" / "D6"
    out = Path(__file__).parent
    sweep_p = src / "eta_sweep.npz"
    curv_p = src / "curvature_distributions.npz"
    snap_p = src / "snapshots.npz"
    if not sweep_p.exists():
        print(f"[fig6] missing {sweep_p} — run D6_vicsek.py first.")
        return

    sweep = np.load(sweep_p)
    eta = sweep["eta"]; phi = sweep["phi"]; veff = sweep["v_eff"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    ax = axes[0]
    mu_phi = np.nanmean(phi, axis=1); sd_phi = np.nanstd(phi, axis=1)
    ax.errorbar(eta, mu_phi, yerr=sd_phi, marker="o", color="#2566a8", capsize=3, label="φ")
    if veff.size:
        ax2 = ax.twinx()
        mu_v = np.nanmean(veff, axis=1)
        ax2.plot(eta, mu_v, "s-", color="#a82525", label="V_eff")
        ax2.set_ylabel("V_eff", color="#a82525")
    ax.set_xlabel("Noise η"); ax.set_ylabel("Polarization φ", color="#2566a8")
    ax.set_title("(a) order-disorder transition")

    ax = axes[1]
    if curv_p.exists():
        d = np.load(curv_p)
        eta_low = float(eta.min()); eta_high = float(eta.max())
        keys = list(d.keys())
        ord_key = next((k for k in keys if abs(float(k.split("_")[1]) - eta_low) < 1e-6), None)
        dis_key = next((k for k in keys if abs(float(k.split("_")[1]) - eta_high) < 1e-6), None)
        if ord_key and dis_key:
            for key, label, color in [(ord_key, f"η = {eta_low:.2f} (ordered)", "#2566a8"),
                                       (dis_key, f"η = {eta_high:.2f} (disordered)", "#a82525")]:
                arr = d[key]
                if len(arr):
                    ax.hist(arr, bins=30, alpha=0.55, color=color, label=label, edgecolor="white")
            ax.set_xlabel(r"$\kappa_{OR}$"); ax.set_ylabel("count")
            ax.set_title("(b) κ distribution: ordered vs disordered")
            ax.legend()

    ax = axes[2]
    if snap_p.exists():
        d = np.load(snap_p)
        eta_low = float(eta.min())
        pos_key = f"pos_eta_{eta_low:.2f}"
        theta_key = f"theta_eta_{eta_low:.2f}"
        if pos_key in d and theta_key in d:
            pos = d[pos_key]; th = d[theta_key]
            ax.quiver(pos[:, 0], pos[:, 1], np.cos(th), np.sin(th),
                      scale=30, width=0.003, color="#2566a8")
            ax.set_aspect("equal"); ax.set_title(f"(c) snapshot at η = {eta_low:.2f}")
            ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out / "fig6_vicsek.png")
    fig.savefig(out / "fig6_vicsek.png", dpi=150)
    print(f"wrote {out / 'fig6_vicsek.png'}")


if __name__ == "__main__":
    main()
