"""Stable trajectory keys for Sprint 3 closed-run bundles.

Bundles live under e.g. ``MAGeomHerd/results/E1_v34c_cws_scale2/`` as::

    seed_<job_seed>_kappa_<sweep_value>/

where the same ``job_seed`` appears at multiple sweep values.  Downstream
tasks must not key dicts by ``job_seed`` alone — use :func:`traj_key_from_bundle_dir`.
"""
from __future__ import annotations

import re
from pathlib import Path

_RE_SEED_KAPPA = re.compile(
    r"^seed_(\d+)_kappa_([0-9]+\.?[0-9]*)$",
    re.IGNORECASE,
)


def traj_key_from_bundle_dir(bundle_dir: Path) -> int:
    """Integer key unique per (job_seed, sweep_value) for standard bundle names."""
    m = _RE_SEED_KAPPA.match(bundle_dir.name)
    if not m:
        raise ValueError(f"not a seed_*_kappa_* bundle directory: {bundle_dir}")
    job_seed = int(m.group(1))
    sweep100 = int(round(float(m.group(2)) * 100.0))
    return job_seed * 1_000_000 + sweep100


def try_traj_key_from_bundle_dir(bundle_dir: Path) -> int | None:
    try:
        return traj_key_from_bundle_dir(bundle_dir)
    except ValueError:
        return None
