"""Shared experiment machinery.

Every experiment is a cheap functional of the shared trace cache. Nothing in
this package recomputes geometry; if an experiment needs different geometry it
declares a different config and the content hash gives it a separate cache.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.pipelines import ExperimentConfig, build_cache, load_all

# Pre-registered operating points. Fixed before any label is inspected; an
# experiment that wants a different one must say so in its own config.
OP_PRECISION = {"k_sigma": 2.0, "h_sigma": 4.0}
OP_RECALL = {"k_sigma": 0.5, "h_sigma": 2.0}

METHOD_SIGNALS = ["kappa_bar", "kappa_pos_mean", "kappa_pos_mass", "beta_minus", "afr3"]
CONTROL_SIGNALS = ["density", "aa_mi"]
PRICE_GRAPH_SIGNALS = ["srinivasan", "sandhu", "lap_csad", "jiang"]
ALL_BASELINE_SIGNALS = PRICE_GRAPH_SIGNALS + ["csad_cck", "lsv", "scheffer"]


def default_signals(traces) -> list[str]:
    have = set()
    for r in traces:
        have |= set(r.signals)
    order = METHOD_SIGNALS + CONTROL_SIGNALS + ALL_BASELINE_SIGNALS + ["veff"]
    return [s for s in order if s in have]


def results_dir(exp_id: str, root: str = "results") -> Path:
    p = Path(root) / exp_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_cache(cfg: ExperimentConfig, cache_root: str, n_workers: int,
                 allow_build: bool = True):
    """Load the traces this experiment needs, building them if permitted."""
    try:
        return load_all(cfg, cache_root, strict=True)
    except FileNotFoundError:
        if not allow_build:
            raise
        build_cache(cfg, cache_root=cache_root, n_workers=n_workers)
        return load_all(cfg, cache_root, strict=True)


def write_json(path: Path, obj) -> None:
    def enc(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)
    path.write_text(json.dumps(obj, indent=2, default=enc))


def smoke_config(cfg: ExperimentConfig) -> ExperimentConfig:
    """Shrink a config to something that finishes in a couple of minutes."""
    cfg.substrate.n_seeds = max(2, min(3, cfg.substrate.n_seeds))
    cfg.substrate.n_agents = min(cfg.substrate.n_agents, 28)
    cfg.alarm_rule.snap_every = max(cfg.alarm_rule.snap_every, 50)
    cfg.alarm_rule.cusum.baseline_window = min(cfg.alarm_rule.cusum.baseline_window, 5)
    return cfg


def add_common_args(ap):
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--results", default="results")
    ap.add_argument("--smoke", action="store_true", help="tiny run for wiring checks")
    ap.add_argument("--no-build", action="store_true",
                    help="fail instead of computing missing traces")
    return ap


def load_config(args, default_path: str | None = None) -> ExperimentConfig:
    path = args.config or default_path
    cfg = ExperimentConfig.load(path) if path and Path(path).exists() else ExperimentConfig()
    if getattr(args, "smoke", False):
        cfg = smoke_config(cfg)
    errs = cfg.validate()
    if errs:
        raise SystemExit("config invalid:\n  - " + "\n  - ".join(errs))
    return cfg

