"""
Figure 1 — Pedagogical illustration  (Paper 1 §3 / §4 intro)

A 3-panel toy figure:
  (a) Two well-separated clusters connected by a single bridge edge;
      label edges with their ORC values to make "intra-cluster ≈ +1,
      bridge ≈ −1" visible.
  (b) Same graph after one Ricci-flow step — bridge weight has shrunk.
  (c) After surgery: clusters are disconnected → τ_sing realised.

This is the *only* figure that does not depend on a results/D{N}/
artifact. It runs from a hand-built graph in this file.

Reads:  (nothing)
Writes: figures/fig1_pedagogical.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import sys


def _repo_root() -> Path:
    p = Path(__file__).resolve()
    for par in p.parents:
        if (par / "MAGeomHerd").is_dir() and (par / "common").is_dir():
            return par
    raise RuntimeError("geom-herd repo root not found")


sys.path.insert(0, str(_repo_root()))

from common.geometry import (
    OllivierRicciCurvature,
    RicciFlow,
    compute_geometric_metrics,
)


def build_toy_graph() -> nx.Graph:
    """Two K_4 cliques bridged by a single edge."""
    G = nx.Graph()
    cluster_A = list(range(4))
    cluster_B = list(range(4, 8))
    for u in cluster_A:
        for v in cluster_A:
            if u < v:
                G.add_edge(u, v, weight=1.0)
    for u in cluster_B:
        for v in cluster_B:
            if u < v:
                G.add_edge(u, v, weight=1.0)
    G.add_edge(3, 4, weight=1.0)  # the bridge
    return G


def main():
    out = Path(__file__).parent
    G = build_toy_graph()
    pos = nx.spring_layout(G, seed=42)

    orc = OllivierRicciCurvature()
    kappa_init = orc.compute(G)

    flow = RicciFlow(epsilon=0.1, n_iterations=1, surgery_threshold=0.05, curvature_computer=orc)
    res = flow.flow(G, track_history=True)
    G_after = res["final_graph"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (Gx, kx, title) in zip(axes, [
        (G, kappa_init, "(a) Initial graph + ORC"),
        (G_after, orc.compute(G_after) if G_after.number_of_edges() else {},
            "(b) After 1 Ricci-flow step"),
        (G_after, {}, "(c) After surgery / τ_sing"),
    ]):
        if Gx.number_of_edges() == 0:
            ax.text(0.5, 0.5, "Disconnected\n(τ_sing fired)", ha="center", va="center")
            ax.set_axis_off(); ax.set_title(title); continue
        edge_colors = [kx.get((min(u, v), max(u, v)),
                              kx.get((u, v), kx.get((v, u), 0.0))) for u, v in Gx.edges()]
        nx.draw_networkx_nodes(Gx, pos, ax=ax, node_color="#444", node_size=300)
        nx.draw_networkx_edges(Gx, pos, ax=ax, edge_color=edge_colors,
                                edge_cmap=plt.cm.RdBu, edge_vmin=-1, edge_vmax=1, width=2)
        nx.draw_networkx_labels(Gx, pos, ax=ax, font_color="white")
        ax.set_title(title); ax.set_axis_off()

    fig.suptitle("Fig 1 — Curvature, flow, and surgery on the agent interaction graph")
    fig.tight_layout()
    fig.savefig(out / "fig1_pedagogical.png")
    fig.savefig(out / "fig1_pedagogical.png", dpi=150)
    print(f"wrote {out / 'fig1_pedagogical.png'}")


if __name__ == "__main__":
    main()
