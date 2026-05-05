#!/usr/bin/env python3
"""
compute_stylized_facts.py — aggregate Cont (2001) stylized facts on the
CWS substrate's simulated returns.

Why this exists
---------------
A common reviewer concern is whether a *simulator-only* paper exhibits the
canonical empirical regularities of asset returns. We compute three of the
four headline stylized facts from Cont (2001) — fat tails (Hill-α),
volatility clustering (β slope of |r| ACF in log-log), and absence of
autocorrelation in raw returns (Ljung-Box on r) — across the per-seed
returns produced by the v34c head-to-head closed run, and emit
a JSON summary + a LaTeX macro file consumed by §2 / §4.

Inputs
------
Per-seed bundle returns at:
    <e1_dir>/seed_<NNN>_kappa_<X.XX>/returns.npz
        returns : (T, n_assets) float64

We restrict to *supercritical* seeds (κ/κ_c ≥ 1) by default since the
question is whether the herding regime reproduces fat tails — the
sub-critical regime is mostly Gaussian, and reporting an aggregate that
mixes both would obscure the signal.

Outputs
-------
1) JSON summary:
       MAGeomHerd/paper_assets/data/stylized_facts.json

2) LaTeX macros (consumed by paper/main.tex):
       paper/auto/stylized_facts_macros.tex

   Defines:
       \\styFactAlpha       — median Hill-α on |r|, all super seeds
       \\styFactAlphaCI     — 95% bootstrap CI as "[L, H]"
       \\styFactAlphaPos    — median α on positive tail
       \\styFactAlphaNeg    — median α on negative tail
       \\styFactBeta        — median vol-clustering β
       \\styFactBetaCI      — 95% bootstrap CI as "[L, H]"
       \\styFactKurt        — median excess kurtosis
       \\styFactNumSeeds    — number of seeds aggregated
       \\styFactSweepVals   — sweep values aggregated, e.g. "1.20, 1.80, 2.50"

Usage
-----
    python scripts/compute_stylized_facts.py \\
        --e1-dir MAGeomHerd/results/E1_v34c_cws_scale2 \\
        --supercritical-only

Citation note
-------------
Cont (2001), Quant. Finance 1(2):223–236 — canonical stylized-fact survey.
The usual targets for daily equity returns are α ∈ [2, 4] (often α ≈ 3),
β ≈ 0.2–0.4 for the volatility ACF decay, and Ljung-Box p > 0.05 on raw r.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.utils.stylized_facts import (  # noqa: E402
    fat_tail_exponent,
    return_autocorrelation,
    volatility_clustering,
)


_RE_BUNDLE = re.compile(r"^seed_(\d+)_kappa_([0-9]+\.?[0-9]*)$")


def _enumerate_bundles(e1_dir: Path, supercritical_only: bool,
                       cutoff: float) -> List[Tuple[Path, int, float]]:
    out: List[Tuple[Path, int, float]] = []
    for child in sorted(e1_dir.iterdir()):
        if not child.is_dir():
            continue
        m = _RE_BUNDLE.match(child.name)
        if not m:
            continue
        seed = int(m.group(1))
        kappa = float(m.group(2))
        if supercritical_only and kappa < cutoff:
            continue
        if not (child / "returns.npz").exists():
            continue
        out.append((child, seed, kappa))
    return out


def _per_bundle_facts(returns_path: Path) -> Dict[str, Any]:
    """Compute stylized facts on one (seed, kappa) bundle.

    The bundle stores a (T, n_assets) returns array. We aggregate per
    asset and return per-asset facts so the caller can choose how to
    pool them.
    """
    data = np.load(returns_path)
    if "returns" not in data.files:
        return {"ok": False, "reason": f"no 'returns' key, got {data.files}"}
    R = np.asarray(data["returns"], dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    T, A = R.shape
    if T < 200:
        return {"ok": False, "reason": f"trace too short (T={T})"}

    out: Dict[str, Any] = {"ok": True, "T": int(T), "n_assets": int(A),
                           "per_asset": []}
    for a in range(A):
        r = R[:, a]
        r = r[np.isfinite(r)]
        if r.size < 200:
            out["per_asset"].append(None)
            continue
        ft = fat_tail_exponent(r, tail_fraction=0.05)
        vc = volatility_clustering(r, max_lag=100, measure="abs")
        ac = return_autocorrelation(r, max_lag=50)
        out["per_asset"].append({
            "alpha_abs": float(ft.get("alpha_abs", np.nan)),
            "alpha_pos": float(ft.get("alpha_pos", np.nan)),
            "alpha_neg": float(ft.get("alpha_neg", np.nan)),
            "kurtosis": float(ft.get("kurtosis", np.nan)),
            "skewness": float(ft.get("skewness", np.nan)),
            "beta_vol": float(vc.get("beta", np.nan)),
            "vol_acf_r2": float(vc.get("r_squared", 0.0)),
            "ljung_box_p_r": float(ac.get("ljung_box_pvalue", np.nan)),
        })
    return out


def _bootstrap_ci(values: np.ndarray, ci: float = 0.95,
                  n_boot: int = 5000, rng_seed: int = 20260505) -> Tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 5:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.median(v[idx], axis=1)
    lo = float(np.quantile(boots, (1 - ci) / 2))
    hi = float(np.quantile(boots, (1 + ci) / 2))
    return float(np.median(v)), lo, hi


def _aggregate(facts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool per-asset stylized facts across all (seed, kappa, asset) triples."""
    fields = ("alpha_abs", "alpha_pos", "alpha_neg", "kurtosis", "skewness",
              "beta_vol", "ljung_box_p_r")
    pooled: Dict[str, List[float]] = {f: [] for f in fields}
    for entry in facts:
        if not entry.get("ok"):
            continue
        for asset in entry["per_asset"]:
            if asset is None:
                continue
            for f in fields:
                v = asset.get(f, np.nan)
                if np.isfinite(v):
                    pooled[f].append(float(v))

    summary: Dict[str, Any] = {"n_pooled": len(pooled["alpha_abs"])}
    for f, vs in pooled.items():
        med, lo, hi = _bootstrap_ci(np.asarray(vs))
        summary[f"{f}_median"] = med
        summary[f"{f}_ci95"] = [lo, hi]
        summary[f"{f}_n_finite"] = int(np.sum(np.isfinite(vs)))
    return summary


def _emit_macros(summary: Dict[str, Any], n_seeds: int, sweep_vals: List[float],
                 macro_path: Path) -> None:
    def f(x):
        return "n/a" if not np.isfinite(x) else f"{x:.2f}"

    def ci(x):
        if not (np.isfinite(x[0]) and np.isfinite(x[1])):
            return "n/a"
        return f"[{x[0]:.2f}, {x[1]:.2f}]"

    sweep_str = ", ".join(f"{v:.2f}" for v in sweep_vals)
    lines = [
        r"\providecommand{\styFactAlpha}{" + f(summary["alpha_abs_median"]) + "}",
        r"\providecommand{\styFactAlphaCI}{" + ci(summary["alpha_abs_ci95"]) + "}",
        r"\providecommand{\styFactAlphaPos}{" + f(summary["alpha_pos_median"]) + "}",
        r"\providecommand{\styFactAlphaNeg}{" + f(summary["alpha_neg_median"]) + "}",
        r"\providecommand{\styFactBeta}{" + f(summary["beta_vol_median"]) + "}",
        r"\providecommand{\styFactBetaCI}{" + ci(summary["beta_vol_ci95"]) + "}",
        r"\providecommand{\styFactKurt}{" + (
            "n/a" if not np.isfinite(summary["kurtosis_median"])
            else f"{summary['kurtosis_median']:.1f}"
        ) + "}",
        r"\providecommand{\styFactNumSeeds}{" + str(int(n_seeds)) + "}",
        r"\providecommand{\styFactSweepVals}{" + sweep_str + "}",
        "",
    ]
    macro_path.parent.mkdir(parents=True, exist_ok=True)
    macro_path.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compute Cont (2001) stylized facts on CWS returns.",
    )
    ap.add_argument("--e1-dir", type=Path, required=True,
                    help="Closed E1 dir (e.g., MAGeomHerd/results/E1_v34c_cws_scale2).")
    ap.add_argument("--supercritical-only", action="store_true",
                    help="Restrict to seeds with κ/κ_c ≥ supercritical_cutoff.")
    ap.add_argument("--cutoff", type=float, default=1.0,
                    help="Supercritical cutoff (default 1.0 = κ_c).")
    ap.add_argument("--summary-out", type=Path,
                    default=REPO_ROOT / "MAGeomHerd" / "paper_assets" / "data"
                            / "stylized_facts.json")
    ap.add_argument("--macros-out", type=Path,
                    default=REPO_ROOT / "paper" / "auto"
                            / "stylized_facts_macros.tex")
    args = ap.parse_args()

    bundles = _enumerate_bundles(args.e1_dir, args.supercritical_only,
                                 args.cutoff)
    print(f"  found {len(bundles)} bundles in {args.e1_dir}")
    if not bundles:
        print("  ERROR: no bundles found; aborting", file=sys.stderr)
        return 2

    facts = []
    for bundle, seed, kappa in bundles:
        f = _per_bundle_facts(bundle / "returns.npz")
        f["seed"] = int(seed)
        f["kappa"] = float(kappa)
        facts.append(f)

    n_ok = sum(1 for f in facts if f.get("ok"))
    print(f"  computed stylized facts on {n_ok}/{len(facts)} bundles")

    summary = _aggregate(facts)
    seeds = sorted({f["seed"] for f in facts if f.get("ok")})
    sweep_vals = sorted({f["kappa"] for f in facts if f.get("ok")})
    summary["n_seeds"] = int(len(seeds))
    summary["sweep_values"] = sweep_vals
    summary["e1_dir"] = str(args.e1_dir)
    summary["supercritical_only"] = bool(args.supercritical_only)

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {args.summary_out}")

    _emit_macros(summary, n_seeds=len(seeds), sweep_vals=sweep_vals,
                 macro_path=args.macros_out)
    print(f"  wrote {args.macros_out}")

    print()
    print(f"  α (|r|, Hill, 5% tail)   median = {summary['alpha_abs_median']:.2f}  "
          f"CI95 = {summary['alpha_abs_ci95']}")
    print(f"  α positive tail          median = {summary['alpha_pos_median']:.2f}")
    print(f"  α negative tail          median = {summary['alpha_neg_median']:.2f}")
    print(f"  β volatility clustering  median = {summary['beta_vol_median']:.2f}  "
          f"CI95 = {summary['beta_vol_ci95']}")
    print(f"  excess kurtosis          median = {summary['kurtosis_median']:.1f}")
    print(f"  Ljung-Box p (raw r)      median = {summary['ljung_box_p_r_median']:.3f}")
    print(f"  pooled (seed, κ, asset)  n      = {summary['n_pooled']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
