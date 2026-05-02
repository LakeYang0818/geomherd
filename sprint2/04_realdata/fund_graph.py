r"""
Fund-co-holding agent graph for the real-data retrospective panel.

Sprint 2 Priority D (continued).

Builds the quarterly fund-co-holding agent graph from the (Q, F, S)
holdings tensor produced by `sec_13f_ingest.py`:

    nodes  = funds
    edges  = pairs (i, j) with cosine similarity of fund-i and fund-j
             holdings vectors, computed over a rolling 4-quarter window.
    weight = w_ij(t) = mean over 4 trailing quarters of cosine(h_i, h_j)
             where h_i is the value-weighted holdings vector (USD-thousands)

This is the natural real-data analogue of Eq.~\eqref{eq:edgeweight} in the
manuscript. The cosine kernel preserves the Path-A non-negativity contract
and yields semantically correct ORC.

Output (per script run)
-----------------------
    MAGeomHerd/data/realdata/fund_graph/
        per_quarter/
            <YYYYQq>.gpickle               networkx graph, edge weight in [0,1]
        kappa_bar_history.json             { quarter -> κ̄_OR(t) }
        adjacency_summary.json             |E|, density, mean weight, etc.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from scipy import sparse

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.geometry.ollivier_ricci import (                              # noqa: E402
    OllivierRicciCurvature,
    compute_geometric_metrics,
)
from common.geometry.pinch_points import (                                # noqa: E402
    PinchConfig,
    detect_pinch_points,
)


# =============================================================================
# Loaders
# =============================================================================


def load_holdings_tensor(out_dir: Path) -> Dict:
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    T_value = sparse.load_npz(out_dir / "tensor_value.npz")
    T_share = sparse.load_npz(out_dir / "tensor_share.npz")
    Q, F, S = manifest["shape_QFS"]
    return {
        "manifest": manifest,
        "T_value": T_value.reshape((Q, F * S)) if S > 0 else T_value,    # placeholder
        "T_value_dense": None,
        "Q": Q, "F": F, "S": S,
        "T_value_csr": T_value,
        "T_share_csr": T_share,
    }


# =============================================================================
# Graph builder
# =============================================================================


def _quarter_holdings_matrix(T_value: sparse.csr_matrix, qi: int, F: int, S: int) -> sparse.csr_matrix:
    """Slice rows [qi*F : (qi+1)*F] from the (Q*F, S) tensor — returns (F, S)."""
    return T_value[qi * F : (qi + 1) * F]


def fund_holdings_cosine(H: sparse.csr_matrix, eps: float = 1e-9) -> np.ndarray:
    """Compute pairwise cosine similarity of fund holdings vectors.

    Parameters
    ----------
    H : sparse (F, S) matrix of USD-thousands position values.
    eps : numerical floor.

    Returns
    -------
    W : dense (F, F) array, in [0, 1]. Diagonal zeroed.
    """
    F = H.shape[0]
    if H.nnz == 0 or F == 0:
        return np.zeros((F, F), dtype=np.float32)

    norms = np.sqrt(H.multiply(H).sum(axis=1)).A1                          # (F,)
    norms = np.where(norms < eps, 1.0, norms)
    Hn_dense = (H.multiply(1.0 / norms[:, None])).toarray()                 # (F, S)
    W = Hn_dense @ Hn_dense.T                                               # (F, F)
    W = np.maximum(W, 0.0)                                                  # cosine of non-negative vecs ∈ [0,1]
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float32)


def build_rolling_fund_graph(
    quarters: List[str],
    fund_names: List[str],
    T_value_csr: sparse.csr_matrix,
    F: int,
    S: int,
    qi: int,
    window: int = 4,
    threshold: float = 0.30,
) -> nx.Graph:
    """Build the fund agent graph at quarter index `qi`, averaging cosine
    similarity over the trailing `window` quarters and thresholding at
    `threshold` to drop spurious co-holding noise.
    """
    start = max(0, qi - window + 1)
    Ws: List[np.ndarray] = []
    for q in range(start, qi + 1):
        H = _quarter_holdings_matrix(T_value_csr, q, F, S)
        Ws.append(fund_holdings_cosine(H))
    if not Ws:
        G = nx.Graph()
        G.add_nodes_from(range(F))
        return G
    W = np.stack(Ws, axis=0).mean(axis=0)
    W[W < threshold] = 0.0

    G = nx.Graph()
    G.add_nodes_from(range(F))
    for i in range(F):
        G.nodes[i]["name"] = fund_names[i]
    iu, ju = np.where(np.triu(W, k=1) > 0)
    for i, j in zip(iu, ju):
        G.add_edge(int(i), int(j), weight=float(W[i, j]))
    return G


# =============================================================================
# Orc trajectory on fund graph
# =============================================================================


def fund_graph_kappa_bar_trajectory(
    quarters: List[str],
    fund_names: List[str],
    T_value_csr: sparse.csr_matrix,
    F: int,
    S: int,
    out_dir: Path,
    rolling_window: int = 4,
    edge_threshold: float = 0.30,
) -> Dict:
    """Compute κ̄_OR per quarter on the rolling fund-co-holding graph."""
    out_dir = Path(out_dir)
    (out_dir / "per_quarter").mkdir(parents=True, exist_ok=True)
    orc = OllivierRicciCurvature()
    pinch_cfg = PinchConfig()

    history: "OrderedDict[str, Dict]" = OrderedDict()
    for qi, q in enumerate(quarters):
        G = build_rolling_fund_graph(
            quarters, fund_names, T_value_csr, F, S, qi,
            window=rolling_window, threshold=edge_threshold,
        )
        with open(out_dir / "per_quarter" / f"{q}.gpickle", "wb") as f:
            pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
        if G.number_of_edges() < 2:
            history[q] = {
                "n_nodes": G.number_of_nodes(),
                "n_edges": G.number_of_edges(),
                "kappa_bar": None,
                "kappa_var": None,
                "kappa_p": None,
                "density": 0.0,
            }
            continue
        metrics = compute_geometric_metrics(G, curvature_computer=orc)
        _, kp = detect_pinch_points(G, metrics["full_curvatures"], pinch_cfg)
        history[q] = {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "kappa_bar": float(metrics["kappa_mean"]),
            "kappa_var": float(metrics["kappa_var"]),
            "kappa_p": float(kp) if np.isfinite(kp) else None,
            "density": float(nx.density(G)),
        }

    (out_dir / "kappa_bar_history.json").write_text(json.dumps(history, indent=2))
    summary = {
        "n_quarters": len(quarters),
        "n_funds": F,
        "n_securities": S,
        "n_quarters_with_signal": sum(1 for v in history.values() if v["kappa_bar"] is not None),
        "kappa_bar_min": min(
            (v["kappa_bar"] for v in history.values() if v["kappa_bar"] is not None),
            default=None,
        ),
        "kappa_bar_max": max(
            (v["kappa_bar"] for v in history.values() if v["kappa_bar"] is not None),
            default=None,
        ),
        "kappa_bar_min_quarter": (
            min(
                (q for q, v in history.items() if v["kappa_bar"] is not None),
                key=lambda q: history[q]["kappa_bar"],
                default=None,
            )
        ),
    }
    (out_dir / "adjacency_summary.json").write_text(json.dumps(summary, indent=2))
    return {"history": history, "summary": summary}


# =============================================================================
# CLI
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("MAGeomHerd/data/realdata/13f"))
    ap.add_argument("--out-dir", type=Path, default=Path("MAGeomHerd/data/realdata/fund_graph"))
    ap.add_argument("--rolling-window", type=int, default=4)
    ap.add_argument("--edge-threshold", type=float, default=0.30)
    args = ap.parse_args()

    if not (args.in_dir / "manifest.json").exists():
        print(f"[fund_graph] no holdings tensor at {args.in_dir}; run sec_13f_ingest first.")
        sys.exit(2)

    bundle = load_holdings_tensor(args.in_dir)
    res = fund_graph_kappa_bar_trajectory(
        quarters=bundle["manifest"]["quarters"],
        fund_names=bundle["manifest"]["fund_names"],
        T_value_csr=bundle["T_value_csr"],
        F=bundle["F"], S=bundle["S"],
        out_dir=args.out_dir,
        rolling_window=args.rolling_window,
        edge_threshold=args.edge_threshold,
    )
    print("=" * 72)
    print("  Fund agent-graph κ̄_OR trajectory written.")
    print(f"  Quarters with signal: {res['summary']['n_quarters_with_signal']}")
    print(f"  Min κ̄_OR           : {res['summary']['kappa_bar_min']} "
          f"({res['summary']['kappa_bar_min_quarter']})")
    print("=" * 72)


if __name__ == "__main__":
    main()
