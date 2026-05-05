#!/usr/bin/env python3
"""
build_scheffer_macros.py — emit paper/auto/scheffer_macros.tex
from MAGeomHerd/results/v34d_scheffer/summary.json.

DATA_SHEET §1.6 source. Run from repo root.

Outputs the LaTeX macros consumed in §5.5 of main.tex:
    \\schefferAcOneSlope, \\schefferVarSlope, \\schefferSkewSlope,
    \\schefferAllThreeRate, \\schefferAnyRate, \\schefferNSuper
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    src = Path("MAGeomHerd/results/v34d_scheffer/summary.json")
    if not src.exists():
        print(f"ERROR: {src} not found.", file=sys.stderr)
        print(
            "Run the Scheffer-triplet sanity script first; see DATA_SHEET §1.6.",
            file=sys.stderr,
        )
        return 1

    out_path = Path("paper/auto/scheffer_macros.tex")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    d = json.loads(src.read_text())
    # Schema A: mean_normalized_slope + co_fire_rate_* ; Schema B: supercritical.* medians.
    if "mean_normalized_slope" in d:
        slopes = d["mean_normalized_slope"]
        ac1 = float(slopes["lag1_ac"])
        var_s = float(slopes["variance"])
        skew_s = float(slopes["skewness"])
        strict_r = float(d["co_fire_rate_strict"])
        loose_r = float(d["co_fire_rate_loose"])
    else:
        sup = d["supercritical"]
        ac1 = float(sup["ac1_pre_slope"]["median"])
        var_s = float(sup["var_pre_slope"]["median"])
        skew_s = float(sup["skew_pre_slope"]["median"])
        strict_r = float(sup["frac_all_three_co_fire"])
        loose_r = float(sup["frac_at_least_one_co_fire"])

    lines = [
        f"% Auto-generated from {src} by {Path(__file__).name}",
        (
            f"\\providecommand{{\\schefferAcOneSlope}}"
            f"{{{ac1:.3f}\\xspace}}"
        ),
        (
            f"\\providecommand{{\\schefferVarSlope}}"
            f"{{{var_s:.3f}\\xspace}}"
        ),
        (
            f"\\providecommand{{\\schefferSkewSlope}}"
            f"{{{skew_s:.3f}\\xspace}}"
        ),
        (
            f"\\providecommand{{\\schefferAllThreeRate}}"
            f"{{{strict_r:.2f}\\xspace}}"
        ),
        (
            f"\\providecommand{{\\schefferAnyRate}}"
            f"{{{loose_r:.2f}\\xspace}}"
        ),
        (
            f"\\providecommand{{\\schefferNSuper}}"
            f"{{{int(d['n_supercritical'])}\\xspace}}"
        ),
    ]
    out_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
