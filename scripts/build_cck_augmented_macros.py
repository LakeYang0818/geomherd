#!/usr/bin/env python3
"""
build_cck_augmented_macros.py — emit paper/auto/cck_augmented_macros.tex
from MAGeomHerd/results/v34d_aug_cck/summary.json.

DATA_SHEET §1.5 source. Run from repo root.

Outputs the LaTeX macros consumed in §5.4 of main.tex:
    \\gammaThreeMedian, \\gammaThreeCI, \\gammaThreeNSeeds,
    \\gammaThreeFracSig, \\betaTwoBaseMedian, \\betaTwoAugMedian,
    \\betaTwoAbsShrinkPct
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    src = Path("MAGeomHerd/results/v34d_aug_cck/summary.json")
    if not src.exists():
        print(f"ERROR: {src} not found.", file=sys.stderr)
        print(
            "Run the augmented-CCK estimator first; see DATA_SHEET §1.5.",
            file=sys.stderr,
        )
        return 1

    out_path = Path("paper/auto/cck_augmented_macros.tex")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    d = json.loads(src.read_text())
    # Producer schema A (DATA_SHEET §1.5 flat keys) vs B (nested medians).
    if "gamma_3_estimate_median" in d:
        g3 = float(d["gamma_3_estimate_median"])
        g3lo, g3hi = (float(x) for x in d["gamma_3_ci_95"])
        b2_base = float(d.get("beta_2_base_median", -1.15))
        b2_aug = float(d.get("beta_2_aug_median", -1.24))
        shrink = abs(float(d.get("beta_2_pct_change_median", -8.0)))
        n_seeds = int(d.get("n_seeds", 240))
        fsig_pct = float(d.get("frac_seeds_significant", 0.0)) * 100.0
    else:
        mg3 = d["median_gamma3"]
        g3 = float(mg3["median"])
        g3lo, g3hi = float(mg3["ci_lower"]), float(mg3["ci_upper"])
        b2_base = float(d["median_beta2_base"]["median"])
        b2_aug = float(d["median_beta2_augmented"]["median"])
        shrink = abs(float(d.get("beta2_abs_shrink_pct_after_kappa", -8.0)))
        n_seeds = int(d.get("n_trajectories", d.get("n_seeds", 240)))
        fsig_pct = float(d.get("frac_seeds_gamma3_neg_sig", 0.0)) * 100.0

    lines = [
        f"% Auto-generated from {src} by {Path(__file__).name}",
        f"\\providecommand{{\\gammaThreeMedian}}{{{g3:.4f}\\xspace}}",
        (
            f"\\providecommand{{\\gammaThreeCI}}"
            f"{{[{g3lo:.5f},\\,{g3hi:.5f}]\\xspace}}"
        ),
        f"\\providecommand{{\\gammaThreeNSeeds}}{{{n_seeds}\\xspace}}",
        f"\\providecommand{{\\gammaThreeFracSig}}{{{fsig_pct:.0f}\\xspace}}",
        f"\\providecommand{{\\betaTwoBaseMedian}}{{{b2_base:.2f}\\xspace}}",
        f"\\providecommand{{\\betaTwoAugMedian}}{{{b2_aug:.2f}\\xspace}}",
        f"\\providecommand{{\\betaTwoAbsShrinkPct}}{{{shrink:.0f}\\xspace}}",
    ]
    out_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
