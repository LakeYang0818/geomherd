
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
#: [REBUTTAL FIX] Controls every headline comparison must report beside curvature:
#: the oracle (the event variable itself), the action-marginal statistics, the
#: metric-consistent curvature and the action-side V_eff.
ORACLE_SIGNALS = ["order_param_win", "order_param", "block_order_second", "block_order_max"]
ACTION_MARGINAL_SIGNALS = ["act_collision", "act_entropy", "act_top_share",
                           "act_switch_rate", "veff_actions"]
HOP_SIGNALS = ["kappa_bar_hop", "kappa_pos_mean_hop", "beta_minus_hop"]
LEGACY_PRICE_GRAPH_SIGNALS = ["orc_corr_mean", "samal_forman", "alg_connectivity"]
PRICE_GRAPH_SIGNALS = ["srinivasan", "sandhu", "lap_csad", "jiang"]
ALL_BASELINE_SIGNALS = PRICE_GRAPH_SIGNALS + ["csad_cck", "lsv", "scheffer"]


def default_signals(traces) -> list[str]:
    have = set()
    for r in traces:
        have |= set(r.signals)
    order = (METHOD_SIGNALS + HOP_SIGNALS + CONTROL_SIGNALS + ORACLE_SIGNALS
             + ACTION_MARGINAL_SIGNALS + ALL_BASELINE_SIGNALS
             + LEGACY_PRICE_GRAPH_SIGNALS + ["veff", "veff_returns_causal"])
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
    ap.add_argument("--allow-default-config", action="store_true",
                    help="run on built-in defaults when config.yaml is missing "
                         "(refused otherwise: a run must name its configuration)")
    ap.add_argument("--ablation-seeds", type=int, default=None,
                    help="seeds per sweep value for every ablation variant")
    ap.add_argument("--n-values", type=int, nargs="*", default=None,
                    help="population or asset counts swept by E04 / E22")
    ap.add_argument("--null-trajectories", type=int, default=None,
                    help="trajectories re-simulated for the pairing null (E21)")
    return ap


def load_config(args, default_path: str | None = None) -> ExperimentConfig:
    """Load the run's configuration, refusing to fall back silently.

    [REBUTTAL FIX] A missing config.yaml used to fall through to the dataclass
    defaults with no message. The submitted supplement shipped no configs, so
    anyone running it got defaults (w0 = 0.5, CUSUM baseline 20) that differ
    from the paper's design. Defaults now require --allow-default-config.
    """
    path = args.config or default_path
    if path and Path(path).exists():
        cfg = ExperimentConfig.load(path)
    elif getattr(args, "allow_default_config", False) or getattr(args, "smoke", False):
        print(f"  [config] {path or '(none)'} not found: using built-in defaults "
              "because --allow-default-config/--smoke was given")
        cfg = ExperimentConfig()
    else:
        raise SystemExit(f"config not found: {path}. Every run must name its "
                         "configuration; pass --config, or --allow-default-config "
                         "to run on the built-in defaults deliberately.")
    if getattr(args, "smoke", False):
        cfg = smoke_config(cfg)
    errs = cfg.validate()
    if errs:
        raise SystemExit("config invalid:\n  - " + "\n  - ".join(errs))
    return cfg





def write_run_record(cfg: ExperimentConfig, exp_id: str, root: str, argv=None) -> Path:
    """Write config_used.yaml and run_meta.json beside the results.

    [REBUTTAL FIX] The September reruns overwrote the July results in place, so
    the numbers in the submitted paper lost their source files. Every run now
    records the exact configuration, the cache key, the code revision and the
    time, and refuses to overwrite a directory marked frozen.
    """
    import subprocess
    import sys as _sys
    from datetime import datetime, timezone

    from geomherd.cache.traces import CACHE_VERSION, content_hash

    out = Path(root) / exp_id
    if (out / "FROZEN").exists():
        raise SystemExit(f"{out} is marked FROZEN (it backs a submitted number); "
                         "write to a new --results root instead.")
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config_used.yaml")
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True,
                                             stderr=subprocess.DEVNULL).strip())
    except Exception:
        rev, dirty = "unknown", None
    meta = {"experiment_id": exp_id,
            "utc": datetime.now(timezone.utc).isoformat(),
            "git": rev, "git_dirty": dirty,
            # The cache directory name: what geomherd_ext gates take as --hash.
            "geometry_hash": content_hash({"v": CACHE_VERSION, **cfg.geometry_payload()}),
            "argv": list(argv) if argv is not None else _sys.argv[1:]}
    write_json(out / "run_meta.json", meta)
    return out
