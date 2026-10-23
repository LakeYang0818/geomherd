
"""One argument parser and one dispatch for every registered experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import add_common_args, load_config, write_run_record
from .registry import resolve


def main(exp_dir: str | Path, argv=None, doc: str | None = None) -> int:
    """Run the experiment whose config lives in `exp_dir`.

    The directory name is the experiment id, which is what the registry and the
    results tree are both keyed on, so they cannot drift apart.
    """
    exp_dir = Path(exp_dir).resolve()
    exp_id = exp_dir.name
    fn = resolve(exp_id)
    ap = argparse.ArgumentParser(prog=exp_id, description=doc)
    add_common_args(ap)
    args = ap.parse_args(argv)
    cfg = load_config(args, str(exp_dir / "config.yaml"))
    write_run_record(cfg, exp_id, args.results, argv)
    fn(cfg, args, exp_id=exp_id)
    return 0


