#!/usr/bin/env python3
"""
diagnose_bundle_layout.py — figure out why fig8/fig9 fall back to schematic.

Both fig8_ricci_flow_snapshots.py and fig9_money_trace.py have specific
schema expectations:

  fig8 expects, per bundle:
       seed_<NNN>_kappa_<X.XX>/graphs.npz   (keys: adj, weights)
       seed_<NNN>_kappa_<X.XX>/kappa_or.npz (keys: kappa_or, snap_times)
       seed_<NNN>_kappa_<X.XX>/events.npz   (keys: event_t)

  fig9 expects, in a single trace cache:
       MAGeomHerd/results/v34d_traces_cache/<some>.{json,npz}
       with per-trajectory action stream + price + κ̄_OR^+ + V_a

When any of these are missing or live under different names, the figure
falls back to BINDING / DATA_SHEET, which is what the rendered PDF still
shows on pages 9 and 14.

This script scans the user's actual result tree, lists what it found,
and prints a verdict per figure. Paste the output back so we can
write a precise loader patch if needed.

Usage:
    python scripts/diagnose_bundle_layout.py [--repo-root .]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for _ in range(6):
        if (cur / "MAGeomHerd").is_dir():
            return cur
        cur = cur.parent
    return start.resolve()


def _inspect_npz(path: Path) -> str:
    try:
        import numpy as np
        d = np.load(path, allow_pickle=False)
        keys = list(d.files)
        shapes = []
        for k in keys[:6]:
            arr = d[k]
            shapes.append(f"{k}={tuple(arr.shape)}{arr.dtype}")
        suffix = " ..." if len(keys) > 6 else ""
        return f"npz keys: [{', '.join(shapes)}{suffix}]"
    except Exception as ex:
        return f"npz load error: {ex}"


def _inspect_json(path: Path) -> str:
    try:
        d = json.loads(path.read_text())
    except Exception as ex:
        return f"json parse error: {ex}"
    if isinstance(d, dict):
        keys = list(d.keys())[:8]
        return f"json top-level keys: {keys}{'...' if len(d) > 8 else ''}"
    if isinstance(d, list):
        return f"json list of {len(d)} items"
    return f"json scalar: {type(d).__name__}"


def diagnose_fig8(repo: Path) -> None:
    print("=" * 60)
    print("  fig8_ricci_flow_snapshots — what does each bundle have?")
    print("=" * 60)
    e1 = repo / "MAGeomHerd" / "results" / "E1_v34c_cws_scale2"
    if not e1.is_dir():
        print(f"  E1 dir not found: {e1}")
        print(f"  → fig8 will stay BINDING")
        return
    bundles = sorted(p for p in e1.iterdir()
                     if p.is_dir() and p.name.startswith("seed_"))
    if not bundles:
        print(f"  no seed_* bundles in {e1}")
        return

    sample = bundles[0]
    print(f"  inspecting sample bundle: {sample.relative_to(repo)}")
    print(f"  files in bundle:")
    for f in sorted(sample.iterdir()):
        if f.is_file():
            size = f.stat().st_size
            tag = ""
            if f.suffix == ".npz":
                tag = "  " + _inspect_npz(f)
            elif f.suffix == ".json":
                tag = "  " + _inspect_json(f)
            print(f"    {f.name}  ({size:,} bytes){tag}")

    needed = ["graphs.npz", "kappa_or.npz", "events.npz"]
    missing = [n for n in needed if not (sample / n).exists()]
    if not missing:
        print(f"  ✓ canonical schema present — fig8 should render REALIZED")
    else:
        print(f"  ✗ missing files for canonical schema: {missing}")
        # Show what we DO have, to inform the loader patch
        all_files = sorted(p.name for p in sample.iterdir() if p.is_file())
        print(f"  bundle contains instead: {all_files}")
        print(f"  → fig8 needs a loader patch matching this schema")


def diagnose_fig9(repo: Path) -> None:
    print()
    print("=" * 60)
    print("  fig9_money_trace — what's in v34d_traces_cache?")
    print("=" * 60)
    cache = repo / "MAGeomHerd" / "results" / "v34d_traces_cache"
    if not cache.is_dir():
        # Try alt locations
        alts = [
            repo / "MAGeomHerd" / "results" / "E1_v34d_cws_binary" / "traces_cache",
            repo / "MAGeomHerd" / "results" / "E1_v34d_cws_binary",
        ]
        for alt in alts:
            if alt.is_dir():
                cache = alt
                print(f"  using alt cache location: {alt.relative_to(repo)}")
                break
        else:
            print(f"  no cache dir found at any of:")
            for c in [repo / "MAGeomHerd" / "results" / "v34d_traces_cache",
                      *alts]:
                print(f"    {c.relative_to(repo)}")
            return

    files = sorted(p for p in cache.iterdir() if p.is_file())[:10]
    print(f"  cache contents (first 10):")
    for f in files:
        size = f.stat().st_size
        tag = ""
        if f.suffix == ".npz":
            tag = "  " + _inspect_npz(f)
        elif f.suffix == ".json":
            tag = "  " + _inspect_json(f)
        print(f"    {f.name}  ({size:,} bytes){tag}")

    n = sum(1 for _ in cache.iterdir() if _.is_file())
    if n > 10:
        print(f"  ... and {n - 10} more files")


def diagnose_fig1(repo: Path) -> None:
    print()
    print("=" * 60)
    print("  fig1_delta_violins — sprint_2 substrates")
    print("=" * 60)
    for label, task in [("CTZ", "v35_ctz_path_a"), ("LLM", "v35_llm_agent")]:
        base = repo / "MAGeomHerd" / "results" / "sprint_2" / task
        if not base.is_dir():
            print(f"  [{label}] no dir at {base.relative_to(repo)}")
            continue
        print(f"  [{label}] {base.relative_to(repo)}")
        for f in sorted(p for p in base.iterdir() if p.is_file()):
            size = f.stat().st_size
            tag = ""
            if f.suffix == ".json":
                tag = "  " + _inspect_json(f)
            elif f.suffix == ".npz":
                tag = "  " + _inspect_npz(f)
            print(f"    {f.name}  ({size:,} bytes){tag}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    args = ap.parse_args()

    repo = _find_repo_root(args.repo_root)
    print(f"  repo root: {repo}")
    if not (repo / "MAGeomHerd").is_dir():
        print(f"  ERROR: {repo} doesn't look like the geom-herd-traders-1 repo",
              file=sys.stderr)
        return 2
    print()
    diagnose_fig8(repo)
    diagnose_fig9(repo)
    diagnose_fig1(repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
