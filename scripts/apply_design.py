
"""Apply a WO-7 design patch to an experiment config, all keys or none.

    python scripts/apply_design.py results/wo7/design_1_w25_s5_b150_th0.5.yaml \
        --config experiments/E01_lead_time_cws/config.yaml

`runway.config_patch` emits three keys that must move together: `snap_every`,
`agent_graph.window` and `substrate.theta_event`. Applying two of the three by
hand produces a config that is valid, hashes to a new tranche, and answers a
question nobody asked. This merges all of them, prints the before/after, and
refuses to write if the merge changed nothing.

`baseline_steps` is deliberately NOT in the patch and NOT written here: it is a
detector setting, it is not in the cache key, and it is passed to the gates as
`--baseline-steps`. That is why two baselines can share one tranche.

Writes `<config>.bak` first. YAML round-trips through `safe_load`/`safe_dump`,
so comments and key order in the config are not preserved; the backup is.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml


def deep_merge(base: dict, patch: dict) -> dict:
    """Recursive dict merge. Scalars and lists in `patch` win outright."""
    out = dict(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def flatten(d: dict, prefix: str = "") -> dict:
    flat = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, key + "."))
        else:
            flat[key] = v
    return flat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("patch", help="results/wo7/design_*.yaml")
    ap.add_argument("--config", default="experiments/E01_lead_time_cws/config.yaml")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    cfg_path, patch_path = Path(a.config), Path(a.patch)
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    patch = yaml.safe_load(patch_path.read_text()) or {}
    merged = deep_merge(cfg, patch)

    before, after = flatten(cfg), flatten(merged)
    changed = {k: (before.get(k, "<absent>"), after[k])
               for k in flatten(patch) if before.get(k, "<absent>") != after[k]}

    print(f"config : {cfg_path}")
    print(f"patch  : {patch_path}")
    if not changed:
        print("\nnothing to change: the config already matches the patch. "
              "Not writing, so the mtime stays honest.")
        return 0
    print("\nchanging:")
    for k, (b, aft) in changed.items():
        print(f"  {k}: {b} -> {aft}")
    for k in flatten(patch):
        if k not in changed:
            print(f"  {k}: already {after[k]}")

    if a.dry_run:
        print("\ndry run. Re-run without --dry-run to write.")
        return 0

    if not a.no_backup:
        shutil.copy2(cfg_path, cfg_path.with_suffix(cfg_path.suffix + ".bak"))
        print(f"\nbacked up to {cfg_path}.bak")
    cfg_path.write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True))
    print(f"wrote {cfg_path}")
    print("\nnext: dry-run the rebuild to read the new content hash before "
          "spending the geometry:\n"
          f"  python -m geomherd_ext.rebuild_cli --config {cfg_path} --seeds 160")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


