#!/usr/bin/env python3
"""The rb2 run: does curvature carry information where the network has structure?

    python scripts/rebuild_rb2.py --lock            # once, on a clean committed tree
    git add prereg/rb2.lock && git commit -m "lock rb2 pre-registration"
    python scripts/rebuild_rb2.py --dry-run
    python scripts/rebuild_rb2.py --workers 8       # resumable; freezes results_rb2/

Same guards as rb1 (lock, clean tree, configs equal to the declared design), plus:
rb1's results must be FROZEN, because rb1 is the mean-field null case of this
study and is not re-run. Stages:

  design_confirm  re-score the locked design on seeds never used before
  probe           label-free identifiability, sign reading and network recovery,
                  modular design against its mean-field twin
  E23             build the contagion tranche and score every signal on the
                  `spread` event (herding reaching a second community)
  rb2_gate        held-out matched-FAR frontier and sufficiency, rb1's gate run
                  under the rb2 pre-registration
  adjudicate      verdict.md, with the reading declared in advance for each outcome
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rebuild_rb1 import (ROOT, _log, _stage, check_lock, design_diff, git,  # noqa: E402
                         sha256, tree_is_clean, write_lock)


def preflight(pr, prereg: Path, lock: Path, rb1_root: Path) -> list[str]:
    errs = check_lock(prereg, lock)
    df = ROOT / pr["design_file"]
    if lock.exists():
        rec = json.loads(lock.read_text())
        if rec.get("design_sha256") and rec["design_sha256"] != sha256(df):
            errs.append(f"{pr['design_file']} changed after the lock")
    if not tree_is_clean():
        errs.append("working tree has uncommitted changes")
    if not (rb1_root / "FROZEN").exists():
        errs.append(f"{rb1_root} is not FROZEN: rb1 must be finished before rb2 runs")
    for exp_id, dname in pr["experiments"].items():
        for e in design_diff(ROOT / "experiments" / exp_id / "config.yaml",
                             pr["designs"][dname]):
            errs.append(f"{exp_id}: {e}")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prereg", default="prereg/rb2.json")
    ap.add_argument("--lock-file", default="prereg/rb2.lock")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--results", default="results_rb2")
    ap.add_argument("--rb1-results", default="results_rb1")
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)

    prereg, lock = ROOT / a.prereg, ROOT / a.lock_file
    pr = json.loads(prereg.read_text())
    if a.lock:
        rec = write_lock(prereg, lock)
        rec["design_file"] = pr["design_file"]
        rec["design_sha256"] = sha256(ROOT / pr["design_file"])
        lock.write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec, indent=2))
        print(f"now: git add {a.lock_file} && git commit -m 'lock rb2 pre-registration'")
        return 0

    errs = preflight(pr, prereg, lock, ROOT / a.rb1_results)
    if errs:
        print("REFUSED:\n  " + "\n  ".join(errs))
        return 1
    out = ROOT / a.results
    if (out / "FROZEN").exists():
        print(f"REFUSED: {out} is already FROZEN; this run has finished.")
        return 1

    py, ro, W = sys.executable, pr["run_options"], str(a.workers)
    exp_id = next(iter(pr["experiments"]))
    stages = [
        ("design_confirm", [py, "scripts/design_scan.py", "--confirm", pr["design_file"],
                            "--seeds", str(ro["confirm_seeds"]),
                            "--seed-offset", str(ro["confirm_seed_offset"]),
                            "--workers", W, "--out", str(out / "design_confirm")]),
        ("probe", [py, "scripts/logic_probe.py", "--design", pr["design_file"],
                   "--seeds", str(ro["probe_seeds"]), "--window", str(ro["probe_window"]),
                   "--stride", str(ro["probe_stride"]), "--workers", W,
                   "--out", str(out / "probe")]),
        (exp_id, [py, f"experiments/{exp_id}/run.py", "--results", str(out),
                  "--cache", a.cache, "--workers", W]),
    ]
    if a.dry_run:
        print("preflight passed. Plan:")
        for n, c in stages:
            print(f"  {n}: {' '.join(c)}")
        print("  rb2_gate, adjudicate")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    _log(out, "rebuild", "start", prereg_sha256=sha256(prereg), git_head=git("rev-parse", "HEAD"))
    for n, c in stages:
        _stage(out, n, c)
    meta = json.loads((out / exp_id / "run_meta.json").read_text())
    _stage(out, "rb2_gate", [py, "-m", "geomherd_ext.rb1_gate", "--prereg", a.prereg,
                             "--cache", a.cache, "--hash", meta["geometry_hash"],
                             "--out", str(out / "rb2_gate")])
    _stage(out, "adjudicate", [py, "scripts/adjudicate_rb1.py", "--prereg", a.prereg,
                               "--results", str(out)])
    (out / "FROZEN").write_text("rb2 complete; results are read-only\n")
    for d in out.iterdir():
        if d.is_dir() and not d.name.startswith("."):
            (d / "FROZEN").write_text("rb2 complete\n")
    _log(out, "rebuild", "done", utc=datetime.now(timezone.utc).isoformat())
    print(f"done. Verdict: {out / 'verdict.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
