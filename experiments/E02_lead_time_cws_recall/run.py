#!/usr/bin/env python3
"""Lead time on CWS at the recall-oriented operating point (0.5, 2.0). This is the power fix for the paired comparison.

Claim served: C1 C5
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
    impl.run_recall(cfg, args, exp_id="E02_lead_time_cws_recall")


if __name__ == "__main__":
    main()
