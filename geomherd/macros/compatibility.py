"""Compatibility shim: emit legacy macro filenames alongside new semantic names."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

LEGACY_ALIAS_MAP: dict[str, list[str]] = {
    "e01_macros.tex": ["v34d_macros.tex"],
    "e02_macros.tex": ["lead_time_recall_macros.tex"],
    "e04_macros.tex": ["n_scaling_macros.tex"],
    "e07_macros.tex": ["cck_per_seed_macros.tex"],
    "e08_macros.tex": ["cck_augmented_pooled_macros.tex"],
    "e09_macros.tex": ["beta_minus_macros.tex", "beta_minus_extras.tex"],
    "e10_macros.tex": ["sign_threshold_sensitivity_macros.tex"],
    "e12_macros.tex": ["agent_vs_price_lag_macros.tex"],
    "e13_macros.tex": ["vicsek_macros.tex"],
    "e14_macros.tex": ["vicsek_lead_macros.tex"],
    "e16_macros.tex": ["forecasting_paired_macros.tex"],
    "e18_macros.tex": ["compute_table_macros.tex"],
    "e19_macros.tex": ["stylized_facts_macros.tex"],
    "e20_macros.tex": ["afr3_orc_macros.tex"],
}


def emit_legacy_aliases(paper_auto_dir: Path) -> int:
    if not paper_auto_dir.exists():
        print(f"ERROR: {paper_auto_dir} does not exist; nothing to alias.")
        return 1
    n_aliased = 0
    for new_name, legacy_names in LEGACY_ALIAS_MAP.items():
        new_path = paper_auto_dir / new_name
        if not new_path.exists():
            continue
        for legacy in legacy_names:
            legacy_path = paper_auto_dir / legacy
            shutil.copy2(new_path, legacy_path)
            new_prov = new_path.with_suffix(new_path.suffix + ".provenance.json")
            if new_prov.exists():
                shutil.copy2(
                    new_prov,
                    legacy_path.with_suffix(legacy_path.suffix + ".provenance.json"),
                )
            print(f"  aliased {new_name} -> {legacy}")
            n_aliased += 1
    print(f"emitted {n_aliased} legacy alias(es)")
    return 0


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit-legacy-aliases", action="store_true",
                    help="copy new macro files to their legacy filenames")
    ap.add_argument("--paper-auto", type=Path, default=Path("paper/auto"))
    args = ap.parse_args(argv)
    if args.emit_legacy_aliases:
        return emit_legacy_aliases(args.paper_auto)
    print("Nothing to do. Pass --emit-legacy-aliases.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
