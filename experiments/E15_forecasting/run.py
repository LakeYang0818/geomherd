#!/usr/bin/env python3
"""Curvature-conditioned forecasting head. RESCOPED - see docs/DECISIONS.md.

Claim served: C11 (rescoped)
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
    impl.not_implemented_forecasting(cfg, args, exp_id="E15_forecasting")


if __name__ == "__main__":
    main()
