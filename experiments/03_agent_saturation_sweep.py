"""
03_agent_saturation_sweep.py
============================

Headline experiment for the agent-saturated-market framing.

Sweeps agent-saturation level s = kappa / kappa_c across a grid and, for each s,
measures the discriminative power of two herding signals:

    (1) CSAD  — the classical statistical herding measure (Chang-Cheng-Khorana)
    (2) kbar  — ``mean_kappa`` (geo channel 0) from ``geo_pipeline`` / ORC or proxy
        when ``--use-orc`` and networkit+POT are available

Hypothesis (thesis figure of the paper):

    As s -> supercritical, the population of trading agents synchronizes.
    CSAD, being a dispersion measure of statistical deviations, loses its
    discriminative power because dispersion -> 0 uniformly.
    kbar, being a measure of *geometric* structure on the interaction
    graph, is tracked alongside CSAD for contrast.

Outputs JSON with per-saturation statistics plus a single-figure PDF.

Usage
-----
    python experiments/03_agent_saturation_sweep.py \\
        --saturations 0.3 0.6 1.0 1.2 1.5 2.0 \\
        --n-trajectories 6 \\
        --out results/saturation_sweep.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

try:
    import networkit as nk  # noqa: F401
    import ot  # noqa: F401

    HAS_ORC = True
except Exception:
    HAS_ORC = False

from geom_herd.geometry.geo_pipeline import extract_geo_features_timeseries


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Agent-saturation sweep (headline experiment).")
    p.add_argument(
        "--saturations",
        nargs="+",
        type=float,
        default=[0.3, 0.6, 1.0, 1.2, 1.5, 2.0],
        help="Agent-saturation levels s = kappa/kappa_c to sweep.",
    )
    p.add_argument("--n-assets", type=int, default=8, help="O(n) spin dimension / κ_c = n_assets.")
    p.add_argument("--n-noise", type=int, default=120, help="Number of noise traders (N_noise).")
    p.add_argument("--n-steps", type=int, default=512, help="Timesteps per trajectory.")
    p.add_argument("--n-trajectories", type=int, default=6, help="Trajectories per saturation level.")
    p.add_argument("--geo-window", type=int, default=32, help="Rolling window for geo / κ̄ features.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-orc", action="store_true", help="Use real Ollivier-Ricci (networkit + POT).")
    p.add_argument("--out", type=str, default="results/saturation_sweep.json")
    p.add_argument("--fig", type=str, default="results/saturation_sweep.pdf")
    return p.parse_args()


def compute_csad(returns: np.ndarray) -> np.ndarray:
    """Cross-Sectional Absolute Deviation per timestep.

    returns : (T, N) array of per-asset returns
    returns CSAD_t : (T,) array
    """
    r_m = returns.mean(axis=1, keepdims=True)
    return np.mean(np.abs(returns - r_m), axis=1)


def csad_discriminative_power(csad: np.ndarray, mkt_ret: np.ndarray) -> Dict[str, float]:
    """OLS CSAD_t = a + b1 |R_m| + b2 R_m^2 + eps; report b2 and R^2."""
    x = np.column_stack([np.ones_like(mkt_ret), np.abs(mkt_ret), mkt_ret**2])
    beta, *_ = np.linalg.lstsq(x, csad, rcond=None)
    resid = csad - x @ beta
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((csad - csad.mean()) ** 2) + 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    return {"b2": float(beta[2]), "r2": float(r2)}


def kbar_summary(kbar_series: np.ndarray) -> Dict[str, float]:
    k = np.asarray(kbar_series, dtype=float)
    k = k[np.isfinite(k)]
    if k.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0}
    return {
        "mean": float(np.mean(k)),
        "std": float(np.std(k)),
        "min": float(np.min(k)),
    }


def run_for_saturation(
    s: float,
    *,
    n_assets: int,
    n_noise: int,
    n_steps: int,
    n_trajectories: int,
    seed: int,
    use_orc: bool,
    geo_window: int,
) -> Dict:
    from geom_herd.abm.on_vector_abm import OnVectorABM, OnVectorABMParams

    kappa_c = float(n_assets)
    kappa = s * kappa_c

    rng = np.random.default_rng(seed)
    records: List[Dict] = []

    for traj in range(n_trajectories):
        params = OnVectorABMParams(
            N_noise=n_noise,
            N_fund=max(5, n_noise // 10),
            n_assets=n_assets,
            T=n_steps,
            kappa=kappa,
            kappa_dynamic=False,
            seed=int(rng.integers(1 << 31)),
            n_metropolis_steps=3,
        )
        abm = OnVectorABM(params)
        sim = abm.simulate()
        returns = np.asarray(sim["returns"], dtype=float)
        mkt_ret = returns.mean(axis=1)

        csad = compute_csad(returns)
        csad_stats = csad_discriminative_power(csad, mkt_ret)

        force_proxy = not use_orc
        geo = extract_geo_features_timeseries(
            returns,
            geo_window,
            top_k_per_node=4,
            force_proxy=force_proxy,
        )
        kbar_series = geo[:, 0]

        records.append(
            {
                "traj": traj,
                "kappa": kappa,
                "ret_std": float(returns.std()),
                "csad_mean": float(csad.mean()),
                "csad_b2": csad_stats["b2"],
                "csad_r2": csad_stats["r2"],
                **{f"kbar_{k}": v for k, v in kbar_summary(kbar_series).items()},
            }
        )

    return {
        "saturation": s,
        "kappa": kappa,
        "kappa_c": kappa_c,
        "n_trajectories": n_trajectories,
        "csad_b2_mean": float(np.mean([r["csad_b2"] for r in records])),
        "csad_r2_mean": float(np.mean([r["csad_r2"] for r in records])),
        "kbar_mean_mean": float(np.mean([r["kbar_mean"] for r in records])),
        "kbar_std_mean": float(np.mean([r["kbar_std"] for r in records])),
        "per_trajectory": records,
    }


def main() -> None:
    args = parse_args()
    use_orc = bool(args.use_orc) and HAS_ORC
    if args.use_orc and not HAS_ORC:
        print("[!] --use-orc requested but networkit/ot not available — using correlation proxy")

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print(f"agent-saturation sweep  s = {args.saturations}")
    print(f"n_assets = {args.n_assets}   kappa_c = {args.n_assets}   N_noise = {args.n_noise}")
    print(f"use_orc = {use_orc}")
    print()

    all_results: List[Dict] = []
    t0 = time.time()
    for s in args.saturations:
        print(f"[saturation s = {s:.2f}]  kappa = {s * args.n_assets:.2f}")
        res = run_for_saturation(
            s,
            n_assets=args.n_assets,
            n_noise=args.n_noise,
            n_steps=args.n_steps,
            n_trajectories=args.n_trajectories,
            seed=args.seed + int(s * 1000),
            use_orc=use_orc,
            geo_window=args.geo_window,
        )
        all_results.append(res)
        print(
            f"  kbar_mean = {res['kbar_mean_mean']:+.3f}   "
            f"csad_b2 = {res['csad_b2_mean']:+.4f}   "
            f"csad_r2 = {res['csad_r2_mean']:.3f}"
        )

    out_json.write_text(
        json.dumps(
            {
                "args": vars(args),
                "use_orc_effective": use_orc,
                "elapsed_sec": time.time() - t0,
                "results": all_results,
            },
            indent=2,
        )
    )
    print(f"\nsaved -> {out_json}")

    try:
        import matplotlib.pyplot as plt

        s_arr = np.array([r["saturation"] for r in all_results])
        kbar = np.array([r["kbar_mean_mean"] for r in all_results])
        b2 = np.array([r["csad_b2_mean"] for r in all_results])

        _, ax1 = plt.subplots(figsize=(7.0, 4.2))
        ax1.plot(s_arr, kbar, "o-", label=r"$\bar\kappa$ (geo dim 0)", linewidth=2)
        ax1.axvline(1.0, color="k", linestyle="--", alpha=0.3, label=r"$s=1$")
        ax1.set_xlabel(r"agent-saturation level $s = \kappa / \kappa_c$")
        ax1.set_ylabel(r"$\bar\kappa$  (rolling graph signal)")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(s_arr, np.abs(b2), "s--", color="crimson", label=r"$|b_2|$ (CSAD herding coef.)")
        ax2.set_ylabel(r"$|b_2|$  (CSAD herding coefficient, abs.)")

        lines1, labs1 = ax1.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labs1 + labs2, loc="best", fontsize=9)

        plt.title("Agent saturation and herding signals")
        plt.tight_layout()
        Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.fig)
        print(f"saved -> {args.fig}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] could not make figure: {e}")


if __name__ == "__main__":
    main()


