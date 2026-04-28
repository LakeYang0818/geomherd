"""Visualization utilities for GeomHerd."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Optional

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight"})


def plot_price_series(prices, title="Prices", labels=None, save_path=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    if prices.ndim == 1:
        prices = prices.reshape(-1, 1)
    for k in range(prices.shape[1]):
        lbl = labels[k] if labels else f"Asset {k + 1}"
        ax.plot(prices[:, k], label=lbl, alpha=0.8)
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    ax.set_title(title)
    if prices.shape[1] > 1:
        ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def plot_comprehensive_validation(prices, returns, facts, title="ABM Validation", save_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    r = returns[np.isfinite(returns)]
    # Price
    ax = axes[0, 0]
    if prices.ndim == 1:
        ax.plot(prices, linewidth=0.5)
    else:
        for k in range(min(prices.shape[1], 4)):
            ax.plot(prices[:, k], linewidth=0.5, alpha=0.8)
    ax.set_title("(a) Price")
    ax.set_xlabel("Time")
    ax.grid(True, alpha=0.3)
    # Returns
    axes[0, 1].plot(r, linewidth=0.2, alpha=0.7)
    axes[0, 1].set_title("(b) Returns")
    axes[0, 1].set_xlabel("Time")
    # Histogram
    axes[1, 0].hist(r, bins=100, density=True, alpha=0.7, color="steelblue")
    x = np.linspace(r.min(), r.max(), 300)
    axes[1, 0].plot(
        x,
        (1 / (np.std(r) * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - np.mean(r)) / np.std(r)) ** 2),
        "r--",
        linewidth=2,
        label="Gaussian",
    )
    axes[1, 0].set_title("(c) Distribution")
    axes[1, 0].legend()
    # CCDF
    r_abs = np.abs(r)
    r_sorted = np.sort(r_abs)[::-1]
    ccdf = np.arange(1, len(r_sorted) + 1) / len(r_sorted)
    axes[1, 1].loglog(r_sorted, ccdf, ".", markersize=1, alpha=0.5)
    alpha = facts.get("fat_tails", {}).get("alpha_pos", np.nan)
    axes[1, 1].set_title(f"(d) Tail CCDF (α+={alpha:.2f})")
    axes[1, 1].set_xlabel("|Return|")
    axes[1, 1].set_ylabel("P(|R|>x)")
    # Vol clustering
    vc = facts.get("vol_clustering_abs", {})
    lags, acf = vc.get("lags", np.arange(100)), vc.get("acf", np.zeros(100))
    valid = (lags > 0) & (acf > 0)
    if np.any(valid):
        axes[0, 2].loglog(lags[valid], acf[valid], "o", markersize=2)
    beta_val = vc.get("beta", np.nan)
    axes[0, 2].set_title(f"(e) Vol ACF (β={beta_val:.3f})")
    axes[0, 2].set_xlabel("Lag")
    # Leverage
    lv = facts.get("leverage", {})
    L_tau = lv.get("L_tau", np.zeros(50))
    axes[1, 2].plot(range(1, min(50, len(L_tau))), L_tau[1:50], "o-", markersize=3)
    axes[1, 2].axhline(0, color="gray", linestyle="--", alpha=0.5)
    amp = lv.get("amplitude", 0)
    axes[1, 2].set_title(f"(f) Leverage (A={amp:.3f})")
    axes[1, 2].set_xlabel("Lag τ")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def plot_curvature_structure_validation(
    kappa_dense: np.ndarray,
    kappa_sparse: np.ndarray,
    kappa_intra: float,
    kappa_bridge: float,
    *,
    title_hist: str = "Curvature Distribution: Herding vs Fragmented",
    title_bar: str = "Curvature Correctly Identifies Structure",
    save_path: Optional[str] = None,
):
    """
    Reproduce the curvature validation dashboard (dense vs sparse + intra vs bridge).

    Guidance:
      - Dense / intra-cluster (herding): positive κ̄, histogram shifted right.
      - Sparse: broader distribution around 0.
      - Bridge / fragmentation: strongly negative mean κ̄_OR.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    bins = np.linspace(-0.45, 0.45, 46)
    ax.hist(
        kappa_dense,
        bins=bins,
        density=True,
        alpha=0.65,
        color="steelblue",
        label=f"Dense (μ={np.mean(kappa_dense):.2f})",
    )
    ax.hist(
        kappa_sparse,
        bins=bins,
        density=True,
        alpha=0.55,
        color="darkorange",
        label=f"Sparse (μ={np.mean(kappa_sparse):.2f})",
    )
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel(r"Curvature $\kappa$")
    ax.set_ylabel("Density")
    ax.set_title(title_hist)
    ax.legend()
    ax.grid(True, alpha=0.25)

    axb = axes[1]
    cats = ["Intra-cluster\n(herding)", "Bridge\n(fragmentation)"]
    vals = [kappa_intra, kappa_bridge]
    colors = ["steelblue", "darkorange"]
    axb.bar(cats, vals, color=colors, width=0.55, edgecolor="black", linewidth=0.5)
    axb.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axb.set_ylabel(r"Mean $\kappa_{OR}$")
    axb.set_title(title_bar)
    axb.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
    return fig


