"""Master driver — regenerate every paper figure and table.

Reads from results/sprint_{2,3,4}/<task>/summary.json when available.
Falls back to TBD placeholders otherwise.

Usage (from repo root):
    python MAGeomHerd/paper_assets/generate_all_assets.py

Outputs:
    paper/figures/*.png
    paper/tables/*.tex
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
ASSETS_FIG = _PKG / "figures"
ASSETS_TAB = _PKG / "tables"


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
            sys.argv = [path.name]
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
    fig_modules = [
        "fig1_delta_violins.py",
        "fig2_veff_xcorr.py",
        "fig3_forecasting_mae.py",
        "fig5_pedagogical.py",
        "fig6_vicsek.py",
        "fig7_realdata_panel.py",
        "fig_appF_appE.py",
        "fig8_ricci_flow_snapshots.py",
        "fig9_money_trace.py",
        "figN_n_scaling.py",
    ]
    rc = 0
    for name in fig_modules:
        path = ASSETS_FIG / name
        if path.exists():
            rc = max(rc, run_module(path))
        else:
            print(f"  MISSING: {name}")
            rc = max(rc, 1)

    tables_path = ASSETS_TAB / "generate_tables.py"
    if tables_path.exists():
        rc = max(rc, run_module(tables_path))
    else:
        print(f"  MISSING: {tables_path}")
        rc = max(rc, 1)

    print()
    if rc == 0:
        print("All assets generated successfully.")
    else:
        print(f"Asset generation finished with rc={rc} (some generators failed).")
    return rc


if __name__ == "__main__":
    sys.exit(main())
