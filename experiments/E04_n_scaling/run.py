#!/usr/bin/env python3
"""Scaling of lead and discrimination with agent count N.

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
    ap.add_argument("--n-values", type=int, nargs="*", default=None)

    args = ap.parse_args()
    cfg = load_config(args, str(HERE / "config.yaml"))
    impl.n_scaling(cfg, args, exp_id="E04_n_scaling")


if __name__ == "__main__":
    main()
