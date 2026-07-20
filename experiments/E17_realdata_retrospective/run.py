#!/usr/bin/env python3
"""13F retrospective. Requires a holdings panel that is not part of this repository.

Claim served: C12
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
    impl.not_implemented_realdata(cfg, args, exp_id="E17_realdata_retrospective")


if __name__ == "__main__":
    main()
