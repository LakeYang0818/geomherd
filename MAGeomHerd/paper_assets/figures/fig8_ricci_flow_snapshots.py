"""Fig 8 — Ricci-flow snapshots on the agent interaction graph.

§3 / §4.2 illustrative figure. Four panels showing the evolution of the
agent graph $G_t$ on a single supercritical CWS trajectory at four
time points: baseline ($t_0$), pre-alarm ($t = T_{\\mathrm{base}}$),
$\\tau_{\\mathrm{sing}}$ alarm, and $\\tau^\\star$ herding event. Edges
are coloured by Ollivier--Ricci curvature $\\kappa_{OR}$ (diverging
red--blue scale, red = negative / bridge, blue = positive / clique);
candidate pinch edges at the alarm snapshot are highlighted.

Data hook (optional, for REALIZED badge):
    MAGeomHerd/paper_assets/data/fig8_ricci_flow_snapshots.json
schema:
    {
      "source": "computed",
      "seed": <int>,
      "node_xy": [[x, y], ...],            # length N
      "snapshots": [
        {
          "label": "t = 0 (baseline)",
          "edges": [[i, j, kappa_or], ...],
          "pinch_edges": [[i, j], ...]     # optional
        },
        ...                                # 4 snapshots total
      ]
    }
When the file is absent the script renders a schematic version that
matches the dynamics described in §3.5 and §4.2 (binding badge).

Output: paper/figures/fig8_ricci_flow_snapshots.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import (  # noqa: E402
    PAPER_ASSETS_DATA,
    REPO_ROOT,
    render_status_badge,
    save_figure,
    setup_mpl,
    status_badges_enabled,
)


# ---------------------------------------------------------------------------
# Data: optional real-trajectory load, otherwise schematic
# ---------------------------------------------------------------------------

def _load_optional_snapshots():
    path = PAPER_ASSETS_DATA / "fig8_ricci_flow_snapshots.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if data.get("source") != "computed":
        return None
    snaps = data.get("snapshots")
    xy = data.get("node_xy")
    if not isinstance(snaps, list) or len(snaps) != 4:
        return None
    if not isinstance(xy, list) or len(xy) == 0:
        return None
    return data


def _try_snapshots_from_sprint3_bundle():
    """Build the four-panel figure from v34c-style per-seed graph stacks (graphs.npz).

    Expects ``seed_<job>_kappa_<sweep>/graphs.npz`` + ``kappa_or.npz`` under a
    closed E1 directory (same layout as ``scripts/regenerate_v34c_cws_sprint3_bundle.py``).
    """
    import re

    import numpy as np
    import networkx as nx

    try:
        from common.geometry.ollivier_ricci import compute_geometric_metrics
    except Exception:
        return None

    e1_dirs = [
        REPO_ROOT / "MAGeomHerd/results/E1_v34c_cws_scale2",
        REPO_ROOT / "MAGeomHerd/results/E1_v34d_cws_binary",
    ]

    def _lookup(raw_rows: list, seed: int, sweep: float) -> dict | None:
        for r in raw_rows:
            if not isinstance(r, dict) or not r.get("ok", True):
                continue
            if str(r.get("substrate", "")).lower() != "cws":
                continue
            if int(r.get("seed", -1)) != int(seed):
                continue
            if not abs(float(r.get("sweep_value", -999)) - float(sweep)) < 1e-4:
                continue
            return r
        return None

    def _nearest_snap_idx(snap_times: np.ndarray, t_goal: int) -> int:
        st = snap_times.astype(int)
        return int(np.argmin(np.abs(st - int(t_goal))))

    def _snapshot_from_adj(
        label: str,
        si: int,
        adj: np.ndarray,
        wts: np.ndarray,
        rng: np.random.Generator,
        flag_pinch: bool,
    ) -> dict | None:
        n = int(adj.shape[1])
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                if adj[si, i, j] <= 0 and adj[si, j, i] <= 0:
                    continue
                ww = float(max(wts[si, i, j], wts[si, j, i], 0.0))
                if ww <= 0.0:
                    continue
                G.add_edge(i, j, weight=ww)
        if G.number_of_edges() < 2:
            return None
        met = compute_geometric_metrics(G)
        curvs = met.get("full_curvatures") or {}
        edge_list = []
        between_neg = []
        for (u, v), kappa in curvs.items():
            a, b = int(min(u, v)), int(max(u, v))
            kk = float(kappa)
            edge_list.append([a, b, kk])
            if kk < 0.0:
                between_neg.append((a, b, kk))
        pinch = []
        if flag_pinch and between_neg:
            ranked = sorted(between_neg, key=lambda e: e[2])
            pinch = [[a, b] for (a, b, _k) in ranked[:3]]
        pos = nx.spring_layout(G, weight="weight", seed=int(rng.integers(0, 2**31 - 1)))
        node_xy = [[float(pos[i][0]), float(pos[i][1])] for i in range(n)]
        return {"label": label, "edges": edge_list, "pinch_edges": pinch, "node_xy": node_xy}

    for e1_dir in e1_dirs:
        if not e1_dir.is_dir():
            continue
        raw_rows: list = []
        raw_path = e1_dir / "raw_results.json"
        if raw_path.exists():
            try:
                blob = json.loads(raw_path.read_text())
                if isinstance(blob, list):
                    raw_rows = blob
            except json.JSONDecodeError:
                raw_rows = []
        for sub in sorted(e1_dir.glob("seed_*_kappa_*")):
            m = re.match(r"seed_(\d+)_kappa_([0-9.]+)$", sub.name)
            if not m:
                continue
            job_seed = int(m.group(1))
            sweep = float(m.group(2))
            gpath, kpath = sub / "graphs.npz", sub / "kappa_or.npz"
            if not (gpath.exists() and kpath.exists()):
                continue
            row = _lookup(raw_rows, job_seed, sweep)
            if row is None:
                continue
            event_t = int(row.get("event_t", -1) or -1)
            if event_t < 0:
                continue
            alarm_t = None
            diags = row.get("diags") or row.get("diagnostics") or {}
            gkb = diags.get("geomherd_kappa_bar") or {}
            if isinstance(gkb, dict) and gkb.get("alarm_t") is not None:
                alarm_t = int(gkb["alarm_t"])
            if alarm_t is None or alarm_t < 0:
                continue
            try:
                gnp = np.load(gpath)
                knp = np.load(kpath)
                adj = np.asarray(gnp["adj"])
                wts = np.asarray(gnp["weights"])
                snap_times = np.asarray(knp["snap_times"], dtype=np.int32)
            except Exception:
                continue
            n_snap = int(adj.shape[0])
            if n_snap < 2:
                continue

            rng = np.random.default_rng(900_000 + job_seed * 17 + int(sweep * 100))

            def _clamp_si(t: int) -> int:
                j = _nearest_snap_idx(snap_times, t)
                return max(0, min(n_snap - 1, j))

            t_pre = max(0, int(alarm_t) - max(10, int(snap_times[1] - snap_times[0])))
            plan = [
                (r"$t = 0$ (baseline)", _clamp_si(0), False),
                (r"$t \approx \tau_{\mathrm{sing}}$ (pre-alarm)", _clamp_si(t_pre), False),
                (r"$t = \tau_{\mathrm{sing}}$ (alarm fires)", _clamp_si(alarm_t), True),
                (r"$t = \tau^\star$ (herding event)", _clamp_si(event_t), False),
            ]
            snaps_out = []
            for lab, si, fp in plan:
                snap = _snapshot_from_adj(lab, si, adj, wts, rng, fp)
                if snap is None:
                    snaps_out = []
                    break
                snaps_out.append(snap)
            if len(snaps_out) != 4:
                continue
            n_nodes = len(snaps_out[0]["node_xy"])
            return {
                "source": "computed",
                "seed": job_seed,
                "node_xy": [[0.0, 0.0]] * n_nodes,
                "snapshots": snaps_out,
            }
    return None


def _schematic_snapshots(rng, N=66):
    """Build four illustrative snapshots that match §4.2 dynamics.

    Returns a tuple (node_xy, [snapshot_dict, ...]) with consistent
    node IDs but visually-contracting positions across the four panels.
    """
    import numpy as np

    # Two latent clusters that crystallise as time advances
    n_a = N // 2
    n_b = N - n_a
    centers = np.array([[-0.85, 0.05], [0.85, -0.05]])
    spread_baseline = 0.70  # large spread = clusters overlap visually at t=0
    pos = np.zeros((N, 2))
    pos[:n_a] = centers[0] + rng.normal(0, spread_baseline, size=(n_a, 2))
    pos[n_a:] = centers[1] + rng.normal(0, spread_baseline, size=(n_b, 2))

    # Persistent ID groups for each agent
    grp = np.zeros(N, dtype=int)
    grp[n_a:] = 1

    def _build_snapshot(label, p_within, p_between, contraction,
                        kappa_within, kappa_between, kappa_within_sigma,
                        flag_pinch=False):
        """Construct an edge list with κ_OR values consistent with phase.

        p_within       : per-pair retention probability for within-cluster edges
        p_between      : per-pair retention probability for between-cluster edges
        contraction    : 0.0 -> baseline spread, 1.0 -> clusters at their centres
        kappa_within   : centre of κ_OR distribution on within-cluster edges
        kappa_between  : centre of κ_OR distribution on between-cluster edges
        kappa_within_sigma : noise on within-cluster κ_OR
        flag_pinch     : flag the most-negative between-cluster edges as pinch candidates
        """
        # Visual contraction: pull each cluster toward its centre
        snap_xy = pos.copy()
        for c in (0, 1):
            mask = (grp == c)
            shrink = 1.0 - 0.85 * contraction
            snap_xy[mask] = centers[c] + shrink * (pos[mask] - centers[c])

        edges = []
        between_candidates = []
        for i in range(N):
            for j in range(i + 1, N):
                same_grp = grp[i] == grp[j]
                p = p_within if same_grp else p_between
                if rng.random() > p:
                    continue
                if same_grp:
                    k = kappa_within + rng.normal(0, kappa_within_sigma)
                else:
                    k = kappa_between + rng.normal(0, 0.05)
                edges.append((i, j, float(k)))
                if not same_grp:
                    between_candidates.append((i, j, k))

        pinch = []
        if flag_pinch and between_candidates:
            # Top 3 most-negative between-cluster edges = pinch candidates
            ranked = sorted(between_candidates, key=lambda e: e[2])
            pinch = [(i, j) for (i, j, _k) in ranked[:3]]

        return {
            "label": label,
            "edges": edges,
            "pinch_edges": pinch,
            "node_xy": snap_xy.tolist(),
        }

    snapshots = [
        # Snapshot 0 — baseline: sparse, no structure, mostly noise edges
        _build_snapshot(
            label=r"$t = 0$  (baseline)",
            p_within=0.06, p_between=0.06, contraction=0.00,
            kappa_within=0.00, kappa_between=-0.02,
            kappa_within_sigma=0.06,
        ),
        # Snapshot 1 — pre-alarm: clusters tightening, modest density
        _build_snapshot(
            label=r"$t = T_{\mathrm{base}}$  (pre-alarm)",
            p_within=0.18, p_between=0.05, contraction=0.45,
            kappa_within=0.10, kappa_between=-0.10,
            kappa_within_sigma=0.05,
        ),
        # Snapshot 2 — τ_sing alarm: dense within-clique, bridges visible
        _build_snapshot(
            label=r"$t = \tau_{\mathrm{sing}}$  (alarm fires)",
            p_within=0.30, p_between=0.04, contraction=0.78,
            kappa_within=0.22, kappa_between=-0.30,
            kappa_within_sigma=0.04,
            flag_pinch=True,
        ),
        # Snapshot 3 — τ* event: tight cliques, sparse residual bridges
        _build_snapshot(
            label=r"$t = \tau^\star$  (herding event)",
            p_within=0.40, p_between=0.015, contraction=0.95,
            kappa_within=0.34, kappa_between=-0.20,
            kappa_within_sigma=0.04,
        ),
    ]
    return pos.tolist(), snapshots


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render_panel(ax, snap, vmin, vmax, cmap):
    """Draw one snapshot panel on ax."""
    import numpy as np
    from matplotlib.collections import LineCollection

    xy = np.asarray(snap.get("node_xy"))
    edges = snap["edges"]
    pinch = set(tuple(sorted(e)) for e in snap.get("pinch_edges", []))

    # Edge segments + colours, sorted so high-|κ| edges draw on top
    segs, kappas, lws = [], [], []
    for (i, j, k) in edges:
        segs.append([xy[i], xy[j]])
        kappas.append(k)
        lws.append(1.4 if (min(i, j), max(i, j)) in pinch else 0.7)
    if segs:
        order = np.argsort(np.abs(np.asarray(kappas)))
        segs = [segs[idx] for idx in order]
        kappas = [kappas[idx] for idx in order]
        lws = [lws[idx] for idx in order]
        lc = LineCollection(
            segs, array=np.asarray(kappas), cmap=cmap, norm=None,
            linewidths=lws, alpha=0.85,
        )
        lc.set_clim(vmin, vmax)
        ax.add_collection(lc)

    # Pinch overlay — modest red border on the few candidate pinch edges
    if pinch:
        pinch_segs = []
        for (i, j, _k) in edges:
            if (min(i, j), max(i, j)) in pinch:
                pinch_segs.append([xy[i], xy[j]])
        if pinch_segs:
            ax.add_collection(LineCollection(
                pinch_segs, colors="#d32f2f", linewidths=3.0, alpha=0.95,
                zorder=4,
            ))
            # Tiny "pinch" annotation on the first pinch midpoint
            mid = np.mean(pinch_segs[0], axis=0)
            ax.annotate(
                "pinch", xy=tuple(mid), xytext=(mid[0], mid[1] + 0.35),
                fontsize=7, color="#b71c1c", ha="center",
                arrowprops=dict(arrowstyle="-", color="#b71c1c", lw=0.6),
            )

    # Nodes
    ax.scatter(xy[:, 0], xy[:, 1], s=22, c="#37474f",
               edgecolor="white", linewidth=0.6, zorder=3)

    ax.set_title(snap["label"], fontsize=9, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if xy.size:
        xmin, xmax = float(np.min(xy[:, 0])), float(np.max(xy[:, 0]))
        ymin, ymax = float(np.min(xy[:, 1])), float(np.max(xy[:, 1]))
        dx = max(xmax - xmin, 0.2)
        dy = max(ymax - ymin, 0.2)
        ax.set_xlim(xmin - 0.12 * dx, xmax + 0.12 * dx)
        ax.set_ylim(ymin - 0.12 * dy, ymax + 0.12 * dy)
    else:
        ax.set_xlim(-2.1, 2.1)
        ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")


def main() -> int:
    plt = setup_mpl()
    import numpy as np
    from matplotlib.cm import get_cmap
    try:
        cmap = plt.get_cmap("RdBu")  # red = negative κ, blue = positive
    except Exception:
        cmap = get_cmap("RdBu")

    # ---- Data ------------------------------------------------------------
    loaded = _load_optional_snapshots()
    if loaded is None:
        loaded = _try_snapshots_from_sprint3_bundle()
    if loaded is not None:
        xy_global = np.asarray(loaded["node_xy"])
        snaps = loaded["snapshots"]
        # Each snapshot may carry its own xy (for visual contraction); fallback to global
        for s in snaps:
            if "node_xy" not in s:
                s["node_xy"] = xy_global.tolist()
        status = "realized"
        seed_label = f"seed {loaded.get('seed', '?')}"
    else:
        rng = np.random.default_rng(20260505)
        _, snaps = _schematic_snapshots(rng, N=66)
        status = "binding"
        seed_label = "schematic, $N=66$"

    # Symmetric colour scale across all four panels
    all_k = [k for s in snaps for (_i, _j, k) in s["edges"]]
    if all_k:
        kmax = float(max(abs(min(all_k)), abs(max(all_k))))
    else:
        kmax = 0.4
    vmin, vmax = -kmax, kmax

    # ---- Layout ----------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.6))
    for ax, snap in zip(axes.flat, snaps):
        _render_panel(ax, snap, vmin, vmax, cmap)

    # Shared colourbar
    fig.subplots_adjust(right=0.88, hspace=0.0, wspace=0.04,
                        top=0.91, bottom=0.05, left=0.02)
    cax = fig.add_axes([0.90, 0.18, 0.018, 0.62])
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=vmin, vmax=vmax))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\kappa_{OR}(i, j; t)$", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle(
        r"Ricci-flow snapshots on $G_t$: agent graph contracts as herding develops",
        fontsize=10, y=0.98,
    )
    if status_badges_enabled() and seed_label:
        fig.text(
            0.02,
            0.02,
            seed_label,
            fontsize=6,
            color="#666666",
            style="italic",
        )

    render_status_badge(axes[0, 1], status, loc="upper right")

    save_figure(fig, "fig8_ricci_flow_snapshots")
    plt.close(fig)
    print(f"  fig8_ricci_flow_snapshots.png ({status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
