#!/usr/bin/env python3
"""Lead time on the LLM-agent substrate. Requires an LLM response cache that is not part of this repository.

Claim served: --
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
    impl.not_implemented_llm(cfg, args, exp_id="E03_lead_time_llm")


if __name__ == "__main__":
    main()
