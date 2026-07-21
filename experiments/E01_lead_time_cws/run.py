#!/usr/bin/env python3
"""Lead time on CWS at the precision-oriented operating point (2.0, 4.0).

Claim served: C2 C5 C6
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from geomherd.experiments.common import add_common_args, load_config
from geomherd.experiments import lead_time as impl

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)

    args = ap.parse_args()
    cfg = load_config(args, str(HERE / "config.yaml"))
    impl.run_precision(cfg, args, exp_id="E01_lead_time_cws")


if __name__ == "__main__":
    main()
