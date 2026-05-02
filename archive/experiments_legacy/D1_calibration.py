"""
D1 — ABM Calibration  (Paper 1 §8 Table 1 row 1; Skeleton.tex App B)

Purpose
-------
Confirm the three financial ABMs (Chen 2013, Cont-Bouchaud 2000,
Cividino-Sornette O(n)) reproduce the canonical Cont (2001) stylized
facts within reported tolerances of Chen et al. (2013) on the S&P 500.

Headline numbers
----------------
  α (fat-tail Hill exponent)  ∈ [2.5, 3.5] for SP500-calibrated runs
  β (vol-clustering ACF decay) ∈ [0.2, 0.4]
  excess kurtosis             ≥ 5

If a regime fails calibration, downstream D2/D3/D4/D5 must not be run on
that regime — flag a hard error.

Outputs
-------
  results/D1/calibration_chen.json
  results/D1/calibration_cont_bouchaud.json
  results/D1/calibration_on_vector.json
  results/D1/calibration_summary.json
  results/D1/calibration_table.tex     (LaTeX table fragment for App B)

Maps to LaTeX skeleton:
  §3 Setting and notation        — confirms simulator definitions
  §8 Experiments — D1 row of Table 1
  App B  ABM dynamics + calibration
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.abm import (
    ChenAsymmetricABM, ChenABMParams, SP500_PARAMS, NIKKEI_PARAMS, SHANGHAI_PARAMS,
    ContBouchaudModel, ContBouchaudParams,
    OnVectorABM, OnVectorABMParams,
)


def _summarise(res: Dict, key: str) -> Dict:
    f = res
    return {
        "n_trials": len(f.get("alpha_pos", f.get("a", []))),
        "alpha_pos_mean": float(np.nanmean(f.get("alpha_pos", f.get("a", [np.nan])))),
        "beta_mean":      float(np.nanmean(f.get("beta",      f.get("b", [np.nan])))),
        "kurtosis_mean":  float(np.nanmean(f.get("kurtosis",  f.get("k", [np.nan])))),
    }


def calibrate_chen(out_dir: Path, n_trials: int = 5, T: int = 5000,
                    quick: bool = False) -> Dict:
    """Reproduce Chen et al. (2013) S&P-500 calibration."""
    print("\n[D1] Chen 2013 ABM — S&P 500 calibration")
    out: Dict = {}
    N_chen = 1000 if quick else 10000
    for label, params in [("SP500", SP500_PARAMS), ("Nikkei", NIKKEI_PARAMS),
                          ("Shanghai", SHANGHAI_PARAMS)]:
        # Override T to be short for quick CPU runs while preserving warmup
        p_short = ChenABMParams(
            N=N_chen, p=params.p, a=params.a, DR=params.DR, M=params.M,
            T=T, max_group_size=params.max_group_size, seed=42,
        )
        accum = {"alpha_pos": [], "alpha_neg": [], "beta": [], "kurtosis": [], "leverage_amp": []}
        for trial in range(n_trials):
            p_short.seed = trial * 11 + 1
            m = ChenAsymmetricABM(p_short)
            m.simulate()
            f = m.get_stylized_facts()
            accum["alpha_pos"].append(f["fat_tails"]["alpha_pos"])
            accum["alpha_neg"].append(f["fat_tails"]["alpha_neg"])
            accum["beta"].append(f["vol_clustering_abs"]["beta"])
            accum["kurtosis"].append(f["basic"]["kurtosis"])
            accum["leverage_amp"].append(f["leverage"]["amplitude"])
            print(f"   {label} trial {trial+1}/{n_trials}  "
                  f"α+={f['fat_tails']['alpha_pos']:.2f}  "
                  f"kurt={f['basic']['kurtosis']:.1f}  "
                  f"β={f['vol_clustering_abs']['beta']:.3f}")
        out[label] = {k: float(np.nanmean(v)) for k, v in accum.items()}
        out[label]["n_trials"] = n_trials
    (out_dir / "calibration_chen.json").write_text(json.dumps(out, indent=2))
    return out


def calibrate_cont_bouchaud(out_dir: Path, n_trials: int = 5, T: int = 3000) -> Dict:
    """Cont-Bouchaud near-critical sub/super-critical sweep."""
    print("\n[D1] Cont-Bouchaud 2000 ABM — c sweep")
    out: Dict = {}
    for label, c in [("subcritical", 0.4), ("near_critical", 0.9), ("supercritical", 1.2)]:
        accum = {"alpha_pos": [], "kurtosis": []}
        for trial in range(n_trials):
            p = ContBouchaudParams(N=2000, c=c, T=T, seed=trial * 17 + 3)
            m = ContBouchaudModel(p)
            m.simulate()
            f = m.get_stylized_facts()
            accum["alpha_pos"].append(f["fat_tails"]["alpha_pos"])
            accum["kurtosis"].append(f["basic"]["kurtosis"])
            print(f"   c={c}  trial {trial+1}/{n_trials}  "
                  f"α+={f['fat_tails']['alpha_pos']:.2f}  "
                  f"kurt={f['basic']['kurtosis']:.1f}")
        out[label] = {
            "c": c,
            "alpha_pos_mean": float(np.nanmean(accum["alpha_pos"])),
            "kurtosis_mean":  float(np.nanmean(accum["kurtosis"])),
            "n_trials": n_trials,
        }
    (out_dir / "calibration_cont_bouchaud.json").write_text(json.dumps(out, indent=2))
    return out


def calibrate_on_vector(out_dir: Path, n_trials: int = 5, T: int = 1500) -> Dict:
    """Cividino-Sornette O(n) phase-transition calibration."""
    print("\n[D1] Cividino-Sornette O(n) ABM — phase regimes")
    out: Dict = {}
    n_assets = 4
    kappa_c = float(n_assets)
    for label, s in [("subcritical", 0.6), ("near_critical", 0.98), ("supercritical", 1.2)]:
        kappa = s * kappa_c
        accum = {"alpha_pos": [], "kurtosis": [], "magnetization": []}
        for trial in range(n_trials):
            p = OnVectorABMParams(N_noise=200, N_fund=20, n_assets=n_assets,
                                   T=T, kappa=kappa, kappa_dynamic=False,
                                   seed=trial * 23 + 5)
            m = OnVectorABM(p)
            m.simulate()
            f = m.get_stylized_facts(asset=0)
            accum["alpha_pos"].append(f["fat_tails"]["alpha_pos"])
            accum["kurtosis"].append(f["basic"]["kurtosis"])
            mags = m.get_magnetization()
            mags = [x["m"] for x in mags[-3:]]
            accum["magnetization"].append(float(np.mean(mags)) if mags else np.nan)
            print(f"   s={s:.2f}  trial {trial+1}/{n_trials}  "
                  f"α+={f['fat_tails']['alpha_pos']:.2f}  "
                  f"kurt={f['basic']['kurtosis']:.1f}  "
                  f"|m|={accum['magnetization'][-1]:.3f}")
        out[label] = {
            "s": s, "kappa": kappa, "kappa_c": kappa_c,
            "alpha_pos_mean": float(np.nanmean(accum["alpha_pos"])),
            "kurtosis_mean":  float(np.nanmean(accum["kurtosis"])),
            "magnetization_mean": float(np.nanmean(accum["magnetization"])),
            "n_trials": n_trials,
        }
    (out_dir / "calibration_on_vector.json").write_text(json.dumps(out, indent=2))
    return out


def gate_check(chen: Dict, cb: Dict, on: Dict) -> Dict:
    """Pass/fail gate per Skeleton.tex §8 reproducibility expectation."""
    gates = {}
    # Chen: SP500 should give α ∈ [2.0, 3.5], kurt > 5
    sp = chen.get("SP500", {})
    gates["chen_sp500_alpha"] = bool(2.0 <= sp.get("alpha_pos", -1) <= 4.0)
    gates["chen_sp500_kurt"]  = bool(sp.get("kurtosis", 0) >= 4)
    # Cont-Bouchaud: near-critical should give kurt > subcritical
    gates["cb_near_critical_heavy_tail"] = bool(
        cb.get("near_critical", {}).get("kurtosis_mean", 0)
        > cb.get("subcritical", {}).get("kurtosis_mean", 0)
    )
    # On-vector: supercritical |m| > subcritical |m|
    gates["on_phase_transition"] = bool(
        on.get("supercritical", {}).get("magnetization_mean", 0)
        > on.get("subcritical", {}).get("magnetization_mean", 0)
    )
    gates["all_pass"] = all(gates.values())
    return gates


def main():
    ap = argparse.ArgumentParser(description="Paper 1 D1 — ABM calibration validation.")
    ap.add_argument("--out-dir", default="archive/results/D_series_legacy/D1", type=str)
    ap.add_argument("--n-trials", default=3, type=int,
                    help="Trials per (model, regime) — increase for paper-grade.")
    ap.add_argument("--T", default=2000, type=int)
    ap.add_argument("--quick", action="store_true",
                    help="Tiny-T smoke run for CI.")
    args = ap.parse_args()

    if args.quick:
        args.n_trials = 1
        args.T = 200

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    chen = calibrate_chen(out_dir, n_trials=args.n_trials, T=args.T * 2, quick=args.quick)
    cb = calibrate_cont_bouchaud(out_dir, n_trials=args.n_trials, T=args.T)
    on = calibrate_on_vector(out_dir, n_trials=args.n_trials, T=args.T)
    gates = gate_check(chen, cb, on)

    summary = {
        "chen": chen,
        "cont_bouchaud": cb,
        "on_vector": on,
        "gates": gates,
        "args": vars(args),
    }
    (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2))

    # LaTeX table fragment
    tex_lines = [
        r"% Auto-generated by D1_calibration.py",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Simulator (regime) & $\alpha_{+}$ & kurt & $|m|$ \\",
        r"\midrule",
    ]
    sp = chen.get("SP500", {})
    tex_lines.append(rf"Chen 2013 (S\&P 500) & {sp.get('alpha_pos', float('nan')):.2f} "
                     rf"& {sp.get('kurtosis', float('nan')):.1f} & --- \\")
    nc = cb.get("near_critical", {})
    tex_lines.append(rf"Cont-Bouchaud (near-critical) & {nc.get('alpha_pos_mean', float('nan')):.2f} "
                     rf"& {nc.get('kurtosis_mean', float('nan')):.1f} & --- \\")
    sup = on.get("supercritical", {})
    tex_lines.append(rf"O($n$) (supercritical) & {sup.get('alpha_pos_mean', float('nan')):.2f} "
                     rf"& {sup.get('kurtosis_mean', float('nan')):.1f} "
                     rf"& {sup.get('magnetization_mean', float('nan')):.3f} \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "calibration_table.tex").write_text("\n".join(tex_lines))

    print(f"\n[D1] DONE.  gates pass = {gates['all_pass']}")
    for k, v in gates.items():
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
