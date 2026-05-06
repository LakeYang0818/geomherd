"""Master driver — regenerate main-manuscript figures only.

Individual figure scripts may still read ``MAGeomHerd/results/`` or
``MAGeomHerd/paper_assets/data/``; they do not write ``paper/auto/``.

Manuscript bundle (``paper/main.tex`` + ``paper/tex/*.tex``) references:

Figures (``\\graphicspath{{figures/}}`` → ``paper/figures/``)
    fig5_pedagogical, fig8_ricci_flow_snapshots  — ``tex/method.tex``
    fig9_money_trace, fig1_delta_violins, fig2_veff_xcorr,
    fig6_vicsek, fig3_forecasting_mae            — ``tex/empirical-study.tex``

LaTeX fragments under ``paper/auto/`` (each has its own builder; not run here)
    v34d_macros, beta_minus_macros, beta_minus_extras, cck_augmented_macros,
    scheffer_macros, vicsek_rescore_macros, stylized_facts_macros,
    agent_vs_price_lag_macros                    — ``main.tex`` (\\IfFileExists)
    precision_recall_lead_table, ablation_table  — ``tex/empirical-study.tex``
    calibration_sweep_table, cusum_vs_zscore_stylized — ``tex/appendix.tex``

Files present under ``paper/auto/`` but **not** ``\\input`` from this bundle
(e.g. ``n_scaling*_macros.tex``, ``main_tex_macros_patch.tex``) are out of scope
for this driver.

``paper/tables/tab_*.tex`` is produced by ``paper_assets/tables/generate_tables.py``
and is **not** ``\\input`` anywhere in the current manuscript; run that script
only if you still want those standalone table fragments.

Usage (from repo root):
    python MAGeomHerd/paper_assets/generate_all_assets.py
    python MAGeomHerd/paper_assets/generate_all_assets.py --draft

Outputs:
    paper/figures/*.png for the seven figure names listed in ``main()`` below.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
ASSETS_FIG = _PKG / "figures"


def run_module(path: Path) -> int:
    """Load and execute a generator module's main()."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        print(f"  ERROR: could not load {path}")
        return 1
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    if hasattr(mod, "main"):
        try:
            old_argv = sys.argv[:]
            passthrough = [a for a in old_argv[1:] if a in ("--draft", "--final")]
            sys.argv = [path.name] + passthrough
            try:
                return mod.main() or 0
            finally:
                sys.argv = old_argv
        except Exception as e:
            print(f"  ERROR in {path.name}: {e}")
            return 1
    return 0


def main() -> int:
    print("Generating figures…")
    # Keep in sync with \includegraphics{...} in paper/tex/method.tex and
    # paper/tex/empirical-study.tex only (main.tex bundle).
    fig_modules = [
        "fig1_delta_violins.py",
        "fig2_veff_xcorr.py",
        "fig3_forecasting_mae.py",
        "fig5_pedagogical.py",
        "fig6_vicsek.py",
        "fig8_ricci_flow_snapshots.py",
        "fig9_money_trace.py",
    ]
    rc = 0
    for name in fig_modules:
        path = ASSETS_FIG / name
        if path.exists():
            rc = max(rc, run_module(path))
        else:
            print(f"  MISSING: {name}")
            rc = max(rc, 1)

    print()
    if rc == 0:
        print("All assets generated successfully.")
    else:
        print(f"Asset generation finished with rc={rc} (some generators failed).")
    return rc


if __name__ == "__main__":
    sys.exit(main())
