#!/usr/bin/env python3
"""Design ablations plus the matched-substrate ladder: actions -> AA-MI -> unsigned curvature -> sign-decomposed.

Claim served: C10
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.common import add_common_args, load_config
from geomherd.experiments import suite as impl

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)

    args = ap.parse_args()
    cfg = load_config(args, str(HERE / "config.yaml"))
    impl.ablations(cfg, args, exp_id="E06_ablations")


if __name__ == "__main__":
    main()
