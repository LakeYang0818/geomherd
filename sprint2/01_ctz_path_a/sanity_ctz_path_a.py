"""
CTZ Path A sanity check — single-trajectory diagnostic.

Sprint 2 Priority A. The v33b CTZ run produced a flat κ̄_OR(t) trace
because the binary action-agreement edge weight saturated near 1 across
the bulk of the agent graph (off-diagonal mean 0.96 at t=900).
Path A replaces the binary kernel with the (cos+1)/2 multi-asset cosine,
which preserves intra-cluster heterogeneity even when discrete actions
have saturated.

This script runs ONE supercritical CTZ trajectory and produces (by default under
``MAGeomHerd/results/sprint_2/v35_ctz_path_a/sanity/``):

        kappa_bar_trace.png                  v33b binary vs Path-A overlay
        kappa_bar_trace.json                 raw arrays
        edge_weight_distribution.png         off-diag W histogram, two epochs
        sanity.json                          gate verdict + statistics

Gate
----
By default (CLI defaults) the Path A construction is considered to have
restored signal iff:

  (i)  κ̄_OR range ratio Path-A / binary ≥ ``range_ratio_min`` (default 5),
  (ii) |Δκ̄| between post-baseline and baseline windows ≥ ``abs_delta_min``
       (default 0.05).

Sprint 2 passes relaxed thresholds via ``run_sprint_2a_ctz.sh`` when the
strict §4.4 diagnostic is deferred but the run should proceed.

If both pass, Sprint 2 Priority A proceeds to the full E1 run.
If either fails, the failure mode is documented and the §4.4 cross-substrate
claim weakens to "co-localized lead time on the substrate where κ̄_OR is
well-calibrated" per row 2 of the §4 decision rule.

Usage
-----
    python -m sprint2.01_ctz_path_a.sanity_ctz_path_a \
        --sweep 2.0 --seed 7 \
        --out-dir MAGeomHerd/results/sprint_2/v35_ctz_path_a/sanity
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Path-A module sits in this priority directory; we import as a sibling.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agent_graph_path_a import (  # noqa: E402
    PathAAgentGraphConfig,
    extract_ctz_multi_asset_actions,
    path_a_agent_graph_trajectory,
    wrap_chen_to_record_multi_asset,
)
from common.abm.chen2013 import ChenABMParams, ChenAsymmetricABM  # noqa: E402
from common.geometry.agent_graph import (  # noqa: E402
    AgentGraphConfig,
    agent_graph_trajectory,
)


def run_sanity(
    sweep_value: float = 2.0,
    seed: int = 7,
    T: int = 1200,
    baseline_T: int = 350,
    snap_every: int = 50,
    window: int = 100,
    knn_k: int = 10,
    range_ratio_min: float = 5.0,
    abs_delta_min: float = 0.05,
    out_dir: Path = Path("MAGeomHerd/results/sprint_2/v35_ctz_path_a/sanity"),
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Build CTZ supercritical trajectory ----------------------------------
    base_cap = 50
    cap = max(5, int(round(base_cap * sweep_value)))
    params = ChenABMParams(
        N=500, p=0.0154, a=1.0, DR=3, M=150,
        max_group_size=cap, n_assets=4, T=T, seed=seed,
    )
    model = ChenAsymmetricABM(params)
    wrap_chen_to_record_multi_asset(model)
    for t in range(T):
        model._step_timestep(t)

    actions_headline = model.action_history                     # (T, N)
    actions_multi = extract_ctz_multi_asset_actions(model)      # (T, N, n_assets)

    # --- v33b binary kernel (the legacy default that flattened) --------------
    binary_cfg = AgentGraphConfig(
        edge_semantic="action_corr",
        edge_weight="binary",
        window=window,
        sparsification="knn",
        knn_k=knn_k,
    )
    binary_traj = agent_graph_trajectory(
        actions_headline, snap_every=snap_every, cfg=binary_cfg
    )

    # --- Path A multi-asset kernel ------------------------------------------
    path_a_cfg = PathAAgentGraphConfig(
        substrate="ctz",
        window=window,
        sparsification="knn",
        knn_k=knn_k,
    )
    path_a_traj = path_a_agent_graph_trajectory(
        actions_multi, snap_every=snap_every, cfg=path_a_cfg
    )

    # --- Statistics + gate ---------------------------------------------------
    def _trace_stats(name: str, traj: dict) -> dict:
        # Prefer κ̄⁺ when emitted by the Path-A trajectory builder
        # (headline scalar; DATA_SHEET §2.10). Fall back to global κ̄ on
        # caches generated before the κ̄⁺ migration.
        scalar_key = "kappa_pos_mean" if "kappa_pos_mean" in traj else "kappa_bar"
        kb = np.asarray(traj[scalar_key], dtype=float)
        finite = kb[np.isfinite(kb)]
        if len(finite) == 0:
            return {
                "name": name,
                "range": float("nan"),
                "baseline_mean": float("nan"),
                "post_baseline_mean": float("nan"),
                "delta": float("nan"),
                "n_finite": 0,
            }
        snap_t = np.asarray(traj["snap_times"], dtype=int)
        baseline_mask = snap_t < baseline_T
        baseline_kb = kb[baseline_mask][np.isfinite(kb[baseline_mask])]
        post_kb = kb[~baseline_mask][np.isfinite(kb[~baseline_mask])]
        return {
            "name": name,
            "range": float(np.nanmax(finite) - np.nanmin(finite)),
            "baseline_mean": float(baseline_kb.mean()) if len(baseline_kb) else float("nan"),
            "post_baseline_mean": float(post_kb.mean()) if len(post_kb) else float("nan"),
            "delta": (
                float(post_kb.mean() - baseline_kb.mean())
                if len(post_kb) and len(baseline_kb) else float("nan")
            ),
            "n_finite": int(len(finite)),
        }

    binary_stats = _trace_stats("v33b_binary", binary_traj)
    path_a_stats = _trace_stats("path_a_multi_asset", path_a_traj)

    range_ratio = (
        path_a_stats["range"] / max(binary_stats["range"], 1e-9)
        if np.isfinite(binary_stats["range"]) else float("inf")
    )
    delta_signal_ok = abs(path_a_stats["delta"]) >= abs_delta_min
    range_ok = range_ratio >= range_ratio_min
    sanity_pass = bool(delta_signal_ok and range_ok)

    sanity = {
        "sweep_value": sweep_value,
        "seed": seed,
        "T": T,
        "baseline_T": baseline_T,
        "snap_every": snap_every,
        "window": window,
        "knn_k": knn_k,
        "thresholds": {
            "range_ratio_min": float(range_ratio_min),
            "abs_delta_min": float(abs_delta_min),
        },
        "binary_stats": binary_stats,
        "path_a_stats": path_a_stats,
        "range_ratio_path_a_over_binary": float(range_ratio),
        "gate": {
            "range_ratio_ok": range_ok,
            "abs_delta_ok": delta_signal_ok,
            "verdict": "PASS" if sanity_pass else "FAIL",
        },
    }
    (out_dir / "sanity.json").write_text(json.dumps(sanity, indent=2))

    # --- Plot 1: κ̄_OR trace overlay -----------------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.plot(
        binary_traj["snap_times"], binary_traj["kappa_bar"],
        color="C7", marker="o", markersize=3, label="v33b binary",
    )
    ax.plot(
        path_a_traj["snap_times"], path_a_traj["kappa_bar"],
        color="C0", marker="o", markersize=3, label="Path A (multi-asset)",
    )
    ax.axvline(baseline_T, color="C3", ls=":", lw=1, label="end of baseline")
    ax.set_xlabel("simulator step t")
    ax.set_ylabel(r"$\bar\kappa_{OR}(t)$")
    ax.set_title(
        f"CTZ {('PASS' if sanity_pass else 'FAIL')} — "
        f"sweep={sweep_value}, seed={seed}, range_ratio={range_ratio:.2f}"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "kappa_bar_trace.png", dpi=140)
    plt.close(fig)

    # --- JSON of arrays for downstream inspection ----------------------------
    (out_dir / "kappa_bar_trace.json").write_text(json.dumps({
        "binary": {
            "snap_times": binary_traj["snap_times"].tolist(),
            "kappa_bar": [
                None if not np.isfinite(x) else float(x)
                for x in binary_traj["kappa_bar"]
            ],
            "n_edges": binary_traj["n_edges"].tolist(),
        },
        "path_a": {
            "snap_times": path_a_traj["snap_times"].tolist(),
            "kappa_bar": [
                None if not np.isfinite(x) else float(x)
                for x in path_a_traj["kappa_bar"]
            ],
            "n_edges": path_a_traj["n_edges"].tolist(),
        },
    }, indent=2))

    # --- Plot 2: edge-weight distribution at two epochs ----------------------
    from agent_graph_path_a import _ctz_multi_asset_cosine
    from common.geometry.agent_graph import _action_corr_binary

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, t_eval, label in zip(axes, (baseline_T - 50, T - 50), ("baseline", "post-ramp")):
        start = max(0, t_eval - window + 1)
        aw = actions_headline[start:t_eval + 1]
        amw = actions_multi[start:t_eval + 1]
        W_b = _action_corr_binary(aw)
        W_p = _ctz_multi_asset_cosine(amw, eps=1e-9)
        # off-diagonal upper triangle, drop zeros to make distributions readable
        iu, ju = np.triu_indices(W_b.shape[0], k=1)
        ax.hist(W_b[iu, ju], bins=40, alpha=0.5, label="v33b binary", color="C7")
        ax.hist(W_p[iu, ju], bins=40, alpha=0.5, label="Path A", color="C0")
        ax.set_title(f"{label} (t≈{t_eval})")
        ax.set_xlabel("edge weight")
        ax.legend()
    axes[0].set_ylabel("count")
    fig.suptitle("Off-diagonal edge-weight distribution: v33b vs Path A on CTZ")
    fig.tight_layout()
    fig.savefig(out_dir / "edge_weight_distribution.png", dpi=140)
    plt.close(fig)

    return sanity


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=float, default=2.0,
                    help="sweep_value (interpreted as max_group_size multiplier)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--T", type=int, default=1200)
    ap.add_argument("--baseline-T", type=int, default=350)
    ap.add_argument("--snap-every", type=int, default=50)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--knn-k", type=int, default=10)
    ap.add_argument(
        "--range-ratio-min",
        type=float,
        default=5.0,
        help="Path-A κ̄ range must be ≥ this × binary range (default 5).",
    )
    ap.add_argument(
        "--abs-delta-min",
        type=float,
        default=0.05,
        help="|post-baseline mean − baseline mean| must be ≥ this (default 0.05).",
    )
    ap.add_argument("--out-dir", type=Path,
                    default=Path("MAGeomHerd/results/sprint_2/v35_ctz_path_a/sanity"))
    args = ap.parse_args()

    res = run_sanity(
        sweep_value=args.sweep, seed=args.seed,
        T=args.T, baseline_T=args.baseline_T,
        snap_every=args.snap_every, window=args.window, knn_k=args.knn_k,
        range_ratio_min=args.range_ratio_min,
        abs_delta_min=args.abs_delta_min,
        out_dir=args.out_dir,
    )

    print("=" * 72)
    print(f"  CTZ Path A sanity verdict: {res['gate']['verdict']}")
    print(f"    binary range            : {res['binary_stats']['range']:.4f}")
    print(f"    Path A range            : {res['path_a_stats']['range']:.4f}")
    print(f"    range ratio             : {res['range_ratio_path_a_over_binary']:.2f}")
    print(f"    Path A baseline mean    : {res['path_a_stats']['baseline_mean']:.4f}")
    print(f"    Path A post-baseline mean: {res['path_a_stats']['post_baseline_mean']:.4f}")
    print(f"    Path A Δ                : {res['path_a_stats']['delta']:.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
