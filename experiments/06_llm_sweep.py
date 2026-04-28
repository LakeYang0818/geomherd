"""
06_llm_sweep.py
===============

LLM-in-the-loop sweep: fixed ``kappa`` with increasing Bedrock-backed LLM
fraction, measuring cross-asset geometric features (mean κ, etc.).

Requires AWS credentials + ``boto3``. For cheap iteration set
``BEDROCK_MODEL_ID`` to a Haiku-class model.
"""

from __future__ import annotations

import argparse
import json
import os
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


def load_env(env_path: str = ".env") -> None:
    p = Path(env_path)
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))


def _family_seed_component(family: str) -> int:
    return int(sum(ord(c) for c in family) % 10_007)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM agent-fraction sweep (Bedrock).")
    p.add_argument("--phis", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--n-assets", type=int, default=6)
    p.add_argument("--n-noise", type=int, default=80)
    p.add_argument("--n-steps", type=int, default=64)
    p.add_argument("--kappa", type=float, default=None, help="Default: kappa_c = n_assets")
    p.add_argument(
        "--prompt-families",
        nargs="+",
        default=["plain", "momentum-biased", "meanrev-biased"],
    )
    p.add_argument(
        "--model-id",
        default=os.environ.get(
            "BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0"
        ),
    )
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-replicates", type=int, default=2)
    p.add_argument("--out", default="results/llm_sweep.json")
    p.add_argument("--fig", default="results/llm_sweep.pdf")
    p.add_argument(
        "--use-orc",
        action="store_true",
        help="Use Networkit+POT ORC on correlation graphs (needs optional deps).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    load_env(".env")
    kappa = float(args.kappa) if args.kappa is not None else float(args.n_assets)
    print(f"kappa = {kappa}   kappa_c = {args.n_assets}   s = {kappa / args.n_assets:.2f}")
    print(f"model = {args.model_id}")
    print(f"phi sweep = {args.phis}")
    print(f"prompt families = {args.prompt_families}")

    from geom_herd.abm.llm_agents import BedrockLLM, LLMAugmentedABM
    from geom_herd.geometry.geo_pipeline import extract_geo_features_timeseries

    use_orc = bool(args.use_orc) and HAS_ORC
    if args.use_orc and not HAS_ORC:
        print("[!] --use-orc requested but networkit/ot not installed — using proxy edges")

    llm = BedrockLLM(model_id=args.model_id, region=args.region)
    results: List[Dict] = []

    for family in args.prompt_families:
        for phi in args.phis:
            for rep in range(args.n_replicates):
                seed = args.seed + 1000 * int(phi * 10) + 10 * rep + _family_seed_component(
                    family
                )
                t0 = time.time()
                sim = LLMAugmentedABM(
                    n_assets=args.n_assets,
                    kappa=kappa,
                    llm_fraction=phi,
                    n_noise=args.n_noise,
                    llm=llm,
                    prompt_family=family,
                    seed=seed,
                )
                returns = sim.simulate(n_steps=args.n_steps)
                dt = time.time() - t0

                w_win = max(8, args.n_steps // 4)
                feats = extract_geo_features_timeseries(
                    returns,
                    w_win,
                    top_k_per_node=3,
                    force_proxy=not use_orc,
                )
                kbar_series = [float(x) for x in feats[w_win:, 0]]
                nef_series = [float(x) for x in feats[w_win:, 2]]
                v_eff_series = [float(x) for x in feats[w_win:, 4]]

                row = {
                    "family": family,
                    "phi": phi,
                    "replicate": rep,
                    "seed": seed,
                    "kbar_mean": float(np.mean(kbar_series)) if kbar_series else float("nan"),
                    "kbar_final": float(kbar_series[-1]) if kbar_series else float("nan"),
                    "neg_edge_fraction_mean": float(np.mean(nef_series)) if nef_series else float("nan"),
                    "v_eff_mean": float(np.mean(v_eff_series)) if v_eff_series else float("nan"),
                    "ret_std": float(np.std(returns)),
                    "elapsed_sec": dt,
                }
                print(
                    f"[{family}] phi={phi:.2f} rep={rep}  "
                    f"kbar={row['kbar_mean']:+.3f}  nef={row['neg_edge_fraction_mean']:.2f}  "
                    f"v_eff={row['v_eff_mean']:.1f}  [{dt:.1f}s]"
                )
                results.append(row)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"[write] {args.out}")

    try:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(6.8, 4.2))
        for family in args.prompt_families:
            per_phi: Dict[float, List[float]] = {}
            for r in results:
                if r["family"] != family:
                    continue
                per_phi.setdefault(float(r["phi"]), []).append(r["kbar_mean"])
            xs = sorted(per_phi.keys())
            mean = [float(np.mean(per_phi[x])) for x in xs]
            std = [float(np.std(per_phi[x])) for x in xs]
            ax.errorbar(xs, mean, yerr=std, marker="o", capsize=3, label=family)
        ax.set_xlabel(r"LLM agent fraction $\phi$")
        ax.set_ylabel(r"$\bar\kappa$  (cross-asset graph)")
        ax.set_title("Geometric herding vs. LLM agent fraction")
        ax.axhline(0.0, color="k", linestyle=":", alpha=0.3)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.fig)
        print(f"[write] {args.fig}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] figure failed: {e}")


if __name__ == "__main__":
    main()


