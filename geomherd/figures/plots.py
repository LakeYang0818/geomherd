
"""Figures. Import matplotlib lazily so the core stays importable without it."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def lead_violin(panel, signals, out_path="paper/figures/fig1_lead.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data, labels = [], []
    for s in signals:
        v = panel[(panel.signal == s)]["lead_positive"].dropna().to_numpy()
        if v.size:
            data.append(v)
            labels.append(s.replace("_", " "))
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.violinplot(data, showmedians=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("lead (steps)")
    ax.axhline(0, color="k", lw=0.8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def curvature_vs_order(trace, out_path="paper/figures/fig2_trace.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    ax[0].plot(trace.snap_times, trace.signals["kappa_bar"], label=r"$\bar\kappa$")
    ax[0].plot(trace.snap_times, trace.signals["density"], label="density", ls="--")
    ax[0].legend(); ax[0].set_ylabel("signal")
    ax[1].plot(np.arange(trace.order_parameter.size), trace.order_parameter, color="k")
    if trace.event_t >= 0:
        for a in ax:
            a.axvline(trace.event_t, color="r", ls=":")
    ax[1].set_ylabel("order parameter"); ax[1].set_xlabel("step")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


__all__ = ["lead_violin", "curvature_vs_order"]



