"""
Figure 5 — D4: CSAD ↔ curvature bridge (Paper 1 §7 Proposition 1)

Two panels:
  (a) Scatter of pooled (κ̄, CSAD) with the fitted power-law curve.
  (b) Cross-correlation Cxy(ℓ) of κ̄ → CSAD across seeds; mean ± std band.

Reads:
  results/D4/csad_kappa_pairs.npz
  results/D4/cross_corr.npz
  results/D4/bridge_fit.json

Writes:
  figures/fig5_d4_bridge.{pdf,png}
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
    src = repo / "archive" / "results" / "D_series_legacy" / "D4"
    out = Path(__file__).parent
    pairs_p = src / "csad_kappa_pairs.npz"
    cc_p = src / "cross_corr.npz"
    fit_p = src / "bridge_fit.json"
    if not pairs_p.exists():
        print(f"[fig5] missing {pairs_p} — run D4_bridge.py first.")
        return

    pairs = np.load(pairs_p)
    kappa = pairs["kappa"]; csad = pairs["csad"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.scatter(kappa, csad, s=8, alpha=0.4, color="#2566a8")
    if fit_p.exists():
        fit = json.loads(fit_p.read_text()).get("bridge_fit", {})
        a, b, c = fit.get("a"), fit.get("b"), fit.get("c")
        if all(v is not None for v in (a, b, c)) and np.all([np.isfinite(v) for v in (a, b, c)]):
            kx = np.linspace(kappa.min(), kappa.max(), 100)
            ax.plot(kx, a * np.power(np.maximum(1 - kx, 1e-9), b) + c,
                    "r-", linewidth=2,
                    label=f"a(1-κ̄)^b + c, b={b:.2f}  R²={fit.get('r_squared', 0):.2f}")
            ax.legend()
    ax.set_xlabel(r"$\bar{\kappa}_{OR}(t)$")
    ax.set_ylabel("CSAD(t)")
    ax.set_title("(a) Proposition 1 — power-law bridge")

    if cc_p.exists():
        cc = np.load(cc_p)
        lags = cc["lags"]; mean = cc["mean"]; std = cc["std"]
        ax = axes[1]
        ax.plot(lags, mean, color="#2566a8", linewidth=2)
        ax.fill_between(lags, mean - std, mean + std, color="#2566a8", alpha=0.2)
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_xlabel(r"Lag $\ell$ (snapshot steps; negative → κ̄ leads)")
        ax.set_ylabel(r"$C_{\bar\kappa, \mathrm{CSAD}}(\ell)$")
        ax.set_title("(b) Cross-correlation κ̄ → CSAD")
        if fit_p.exists():
            fit = json.loads(fit_p.read_text())
            ell_star = fit.get("cross_correlation", {}).get("lag_at_peak")
            if ell_star is not None:
                ax.axvline(ell_star, color="red", linestyle=":",
                           label=f"ℓ* = {ell_star}")
                ax.legend()

    fig.tight_layout()
    fig.savefig(out / "fig5_d4_bridge.png")
    fig.savefig(out / "fig5_d4_bridge.png", dpi=150)
    print(f"wrote {out / 'fig5_d4_bridge.png'}")


if __name__ == "__main__":
    main()
