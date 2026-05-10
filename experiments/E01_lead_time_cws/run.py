"""E01 -- lead time on CWS substrate, precision-oriented operating point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from geomherd.pipelines import run_experiment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path,
                    default=Path(__file__).parent / "config.yaml")
    ap.add_argument("--output", type=Path,
                    default=Path("results/E01_lead_time_cws"))
    ap.add_argument("--smoke", action="store_true",
                    help="quick mode: 4 seeds, T=200")
    ap.add_argument("--n-workers", type=int, default=None)
    ap.add_argument("--macros-dir", type=Path, default=Path("paper/auto"))
    args = ap.parse_args(argv)
    return run_experiment(
        config_path=args.config,
        output_dir=args.output,
        smoke=args.smoke,
        n_workers=args.n_workers,
        macros_dir=args.macros_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
