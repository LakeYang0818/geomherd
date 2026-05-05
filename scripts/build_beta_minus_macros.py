#!/usr/bin/env python3
"""
build_beta_minus_macros.py — emit paper/auto/beta_minus_macros.tex
from MAGeomHerd/results/v34d_beta_minus/beta_minus_summary.json.

DATA_SHEET §1.4 source. Run from repo root.

Outputs the LaTeX macros consumed in main.tex:
    \\betaMinusRecall, \\betaMinusLead, \\betaMinusLeadCI,
    \\betaMinusNLead, \\betaMinusTauNeg, \\betaMinusNSuper,
    \\betaMinusNSub, \\betaMinusFAR, \\betaMinusPrecision,
    \\betaMinusCaveatActive

When n_subcritical == 0 the FAR / Precision macros emit \\textit{n/a}
and \\betaMinusCaveatActive=1; running scripts/regenerate_v34d_subcritical.sh
+ this script flips them to real numbers + \\betaMinusCaveatActive=0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    src = Path("MAGeomHerd/results/v34d_beta_minus/beta_minus_summary.json")
    if not src.exists():
        print(f"ERROR: {src} not found.", file=sys.stderr)
        print(
            "Run beta_minus_detector_v2.py first; see DATA_SHEET §1.4.",
            file=sys.stderr,
        )
        return 1

    out_path = Path("paper/auto/beta_minus_macros.tex")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    d = json.loads(src.read_text())
    n_sub = int(d.get("n_subcritical", 0))
    far_sub = d.get("far_sub")
    precision = d.get("precision")
    caveat_active = (n_sub == 0) or (far_sub is None) or (precision is None)

    lines: list[str] = [
        f"% Auto-generated from {src} by {Path(__file__).name}",
        f"\\providecommand{{\\betaMinusRecall}}{{{d['recall_super']:.2f}\\xspace}}",
        f"\\providecommand{{\\betaMinusLead}}{{{int(d['median_lead'])}\\xspace}}",
        (
            f"\\providecommand{{\\betaMinusLeadCI}}"
            f"{{[{int(d['ci_lower'])},\\,{int(d['ci_upper'])}]\\xspace}}"
        ),
        f"\\providecommand{{\\betaMinusNLead}}{{{int(d['n_lead'])}\\xspace}}",
        f"\\providecommand{{\\betaMinusTauNeg}}{{{d['detector']['tau_neg']}\\xspace}}",
        f"\\providecommand{{\\betaMinusNSuper}}{{{int(d['n_supercritical'])}\\xspace}}",
        f"\\providecommand{{\\betaMinusNSub}}{{{n_sub}\\xspace}}",
    ]
    if caveat_active:
        lines += [
            f"\\providecommand{{\\betaMinusFAR}}{{\\textit{{n/a}}\\xspace}}",
            f"\\providecommand{{\\betaMinusPrecision}}{{\\textit{{n/a}}\\xspace}}",
            f"\\providecommand{{\\betaMinusCaveatActive}}{{1}}",
        ]
    else:
        lines += [
            f"\\providecommand{{\\betaMinusFAR}}{{{far_sub:.2f}\\xspace}}",
            f"\\providecommand{{\\betaMinusPrecision}}{{{precision:.2f}\\xspace}}",
            f"\\providecommand{{\\betaMinusCaveatActive}}{{0}}",
        ]

    out_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_path} (caveat_active={int(caveat_active)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
