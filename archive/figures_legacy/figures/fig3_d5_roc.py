"""
Figure 3 — D5: τ_sing AUROC at horizons + lead-time distribution

Two panels:
  (a) AUROC (with bootstrap CI) at horizons 4..24, with horizontal line
      at AUROC = 0.5.
  (b) Histogram of per-seed lead times, vertical line at median, shaded
      cluster-bootstrap CI band.

Reads:
  results/D5/auroc_summary.json
  results/D5/lead_times_per_seed.npy
  results/D5/cluster_bootstrap.json

Writes:
  figures/fig3_d5_roc.{pdf,png}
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
    src = repo / "archive" / "results" / "D_series_legacy" / "D5"
    out = Path(__file__).parent

    auroc_p = src / "auroc_summary.json"
    leads_p = src / "lead_times_per_seed.npy"
    cb_p = src / "cluster_bootstrap.json"
    if not (auroc_p.exists() and leads_p.exists()):
        print(f"[fig3] missing D5 outputs in {src} — run D5_tausign_ews.py first.")
        return

    auroc = json.loads(auroc_p.read_text())
    leads = np.load(leads_p)

    horizons, vals, lo, hi = [], [], [], []
    for k, v in auroc.items():
        if not k.startswith("horizon_"):
            continue
        h = int(k.split("_")[1])
        horizons.append(h); vals.append(v["auroc"])
        lo.append(v["ci_lower"]); hi.append(v["ci_upper"])
    order = np.argsort(horizons)
    horizons = np.array(horizons)[order]
    vals = np.array(vals)[order]
    lo = np.array(lo)[order]; hi = np.array(hi)[order]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.errorbar(horizons, vals, yerr=[vals - lo, hi - vals],
                marker="o", capsize=3, color="#2566a8")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Horizon (snapshot steps)"); ax.set_ylabel("AUROC")
    ax.set_title("(a) D5 — AUROC at horizon")
    ax.set_ylim(0.4, 1.0)

    ax = axes[1]
    finite = leads[np.isfinite(leads)]
    if len(finite):
        ax.hist(finite, bins=20, color="#2566a8", alpha=0.7, edgecolor="white")
        med = float(np.median(finite))
        ax.axvline(med, color="darkred", linestyle="--",
                   label=f"median = {med:.1f}")
        if cb_p.exists():
            cb = json.loads(cb_p.read_text())
            ax.axvspan(cb.get("ci_lower", med), cb.get("ci_upper", med),
                       color="darkred", alpha=0.15, label="95% cluster CI")
        ax.set_xlabel("Lead time (snapshot steps)")
        ax.set_ylabel("Seeds")
        ax.set_title("(b) D5 — lead-time distribution"); ax.legend()
    else:
        ax.text(0.5, 0.5, "No detections", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out / "fig3_d5_roc.png")
    fig.savefig(out / "fig3_d5_roc.png", dpi=150)
    print(f"wrote {out / 'fig3_d5_roc.png'}")


if __name__ == "__main__":
    main()
