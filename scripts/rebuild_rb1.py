#!/usr/bin/env python3
"""The one consolidated rb1 rebuild, behind the guards the audit showed it needs.

    python scripts/rebuild_rb1.py --lock              # once, on a clean committed tree
    git add prereg/rb1.lock && git commit -m "lock rb1 pre-registration"
    python scripts/rebuild_rb1.py --dry-run           # every check, no compute
    python scripts/rebuild_rb1.py --workers 8         # the run (resumable)

Refuses to start unless all of these hold:

1. `prereg/rb1.lock` exists, is committed, and its hash equals `prereg/rb1.json`
   as it stands now. The lock is written once and never overwritten, so the
   commit that adds it timestamps the predictions before any result exists.
2. The working tree is clean, so every number traces to one commit.
3. The July results are frozen (a FROZEN marker in every experiment folder of
   `--frozen-root`), so nothing here can overwrite what backs the submission.
4. Every experiment's config.yaml matches the design the pre-registration names
   for it, field by field. A mismatch prints the diff and stops.

Then it runs the stages in order into a fresh results root, logging each to
REBUILD_LOG.jsonl, skipping stages already marked done (so a crash resumes), and
finally marks the whole root FROZEN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

EXTRA_ARGS = {
    "E06_ablations": lambda ro: ["--ablation-seeds", str(ro["ablation_seeds"])],
    "E21_negative_control": lambda ro: ["--null-trajectories", str(ro["null_trajectories"])],
    "E22_assets_scaling": lambda ro: ["--n-values", *map(str, ro["e22_n_assets"])],
}


# ------------------------------------------------------------------ helpers
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args, root: Path = ROOT) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True,
                                   stderr=subprocess.DEVNULL).strip()


def tree_is_clean(root: Path = ROOT) -> bool:
    try:
        return git("status", "--porcelain", "--untracked-files=no", root=root) == ""
    except Exception:
        return False


def is_committed_unmodified(path: Path, root: Path = ROOT) -> bool:
    rel = str(Path(path).resolve().relative_to(root.resolve()))
    try:
        tracked = git("ls-files", "--error-unmatch", rel, root=root)
        diff = git("diff", "--name-only", "HEAD", "--", rel, root=root)
        return bool(tracked) and diff == ""
    except Exception:
        return False


def _get(cfg: dict, dotted: str):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    return a == b


def design_diff(config_path: Path, design: dict) -> list[str]:
    """Fields where a config disagrees with the declared design. Empty = match."""
    if not Path(config_path).exists():
        return [f"{config_path}: missing"]
    cfg = yaml.safe_load(Path(config_path).read_text()) or {}
    out = []
    for key, want in design.items():
        if key.startswith("_"):
            continue
        have = _get(cfg, key)
        if not _same(have, want):
            out.append(f"{key}: config has {have!r}, pre-registration declares {want!r}")
    return out


# --------------------------------------------------------------------- lock
def write_lock(prereg: Path, lock: Path, root: Path = ROOT) -> dict:
    if lock.exists():
        raise SystemExit(f"{lock} already exists. A lock is written once; a changed "
                         "pre-registration needs a new id (rb2), not a new lock.")
    if not is_committed_unmodified(prereg, root):
        raise SystemExit(f"commit {prereg} first: the lock must point at a committed file.")
    if not tree_is_clean(root):
        raise SystemExit("working tree has uncommitted changes; commit them first.")
    rec = {"prereg": str(prereg.relative_to(root)), "sha256": sha256(prereg),
           "git_head": git("rev-parse", "HEAD", root=root),
           "utc": datetime.now(timezone.utc).isoformat()}
    lock.write_text(json.dumps(rec, indent=2))
    return rec


def check_lock(prereg: Path, lock: Path, root: Path = ROOT) -> list[str]:
    errs = []
    if not lock.exists():
        return [f"{lock} missing: run --lock and commit it before any rb1 run"]
    rec = json.loads(lock.read_text())
    if rec.get("sha256") != sha256(prereg):
        errs.append(f"{prereg} changed after it was locked (hash mismatch)")
    if not is_committed_unmodified(lock, root):
        errs.append(f"{lock} is not committed; commit it so the lock has a timestamp")
    return errs


def check_frozen(frozen_root: Path) -> list[str]:
    if not frozen_root.exists():
        return [f"{frozen_root} missing: copy results/ there and add FROZEN markers"]
    dirs = [d for d in frozen_root.iterdir() if d.is_dir()]
    bad = [d.name for d in dirs if not (d / "FROZEN").exists()]
    return [f"{frozen_root}/{b} has no FROZEN marker" for b in bad]


# --------------------------------------------------------------------- run
def preflight(pr: dict, prereg: Path, lock: Path, frozen_root: Path,
              root: Path = ROOT, require_clean: bool = True) -> list[str]:
    errs = check_lock(prereg, lock, root)
    if require_clean and not tree_is_clean(root):
        errs.append("working tree has uncommitted changes")
    errs += check_frozen(frozen_root)
    for exp_id, dname in pr["experiments"].items():
        for e in design_diff(root / "experiments" / exp_id / "config.yaml",
                             pr["designs"][dname]):
            errs.append(f"{exp_id}: {e}")
    ba = pr["before_after"]
    for e in design_diff(root / ba["config"], pr["designs"][ba["design"]]):
        errs.append(f"before/after: {e}")
    return errs


def _log(out: Path, stage: str, status: str, **kw):
    rec = {"utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
           "status": status, **kw}
    with open(out / "REBUILD_LOG.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def _stage(out: Path, name: str, cmd: list[str]) -> None:
    done = out / ".stages" / f"{name}.done"
    if done.exists():
        print(f"  [skip] {name} (done)")
        return
    print(f"  [run ] {name}: {' '.join(cmd)}")
    _log(out, name, "start", cmd=cmd)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        _log(out, name, "failed", returncode=r.returncode)
        raise SystemExit(f"stage {name} failed (exit {r.returncode}); fix the crash and "
                         "re-run: finished stages are skipped. Log the reason.")
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(datetime.now(timezone.utc).isoformat())
    _log(out, name, "done")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prereg", default="prereg/rb1.json")
    ap.add_argument("--lock-file", default="prereg/rb1.lock")
    ap.add_argument("--lock", action="store_true", help="write the lock and exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--results", default="results_rb1")
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--frozen-root", default="results_submission_2026-07")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)

    prereg, lock = ROOT / a.prereg, ROOT / a.lock_file
    if a.lock:
        rec = write_lock(prereg, lock)
        print(json.dumps(rec, indent=2))
        print(f"now: git add {a.lock_file} && git commit -m 'lock rb1 pre-registration'")
        return 0

    pr = json.loads(prereg.read_text())
    errs = preflight(pr, prereg, lock, ROOT / a.frozen_root)
    if errs:
        print("REFUSED:\n  " + "\n  ".join(errs))
        return 1
    out = ROOT / a.results
    if (out / "FROZEN").exists():
        print(f"REFUSED: {out} is already FROZEN; this rebuild has finished.")
        return 1

    py = sys.executable
    common = ["--results", str(out), "--cache", a.cache, "--workers", str(a.workers)]
    stages = []
    for exp_id in pr["experiments"]:
        extra = EXTRA_ARGS.get(exp_id, lambda ro: [])(pr["run_options"])
        stages.append((exp_id, [py, f"experiments/{exp_id}/run.py", *common, *extra]))
    ba = pr["before_after"]
    stages.append(("before_after", [py, f"experiments/{ba['experiment']}/run.py",
                                    "--config", ba["config"], "--results",
                                    str(out / "before_after"), "--cache", a.cache,
                                    "--workers", str(a.workers)]))
    if a.dry_run:
        print("preflight passed. Plan:")
        for n, c in stages:
            print(f"  {n}: {' '.join(c)}")
        print("  rb1_gate, emit_paper_macros, check_macros_fresh, adjudicate_rb1")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    _log(out, "rebuild", "start", prereg_sha256=sha256(prereg),
         git_head=git("rev-parse", "HEAD"))
    for n, c in stages:
        _stage(out, n, c)

    meta = json.loads((out / "E02_lead_time_cws_recall" / "run_meta.json").read_text())
    _stage(out, "rb1_gate", [py, "-m", "geomherd_ext.rb1_gate", "--prereg", a.prereg,
                             "--cache", a.cache, "--hash", meta["geometry_hash"],
                             "--out", str(out / "rb1_gate")])
    _stage(out, "macros", [py, "scripts/emit_paper_macros.py", "--results", str(out),
                           "--auto", str(out / "auto")])
    _stage(out, "macros_fresh", [py, "scripts/check_macros_fresh.py",
                                 "--auto", str(out / "auto"), "--results", str(out)])
    _stage(out, "adjudicate", [py, "scripts/adjudicate_rb1.py", "--prereg", a.prereg,
                               "--results", str(out)])
    (out / "FROZEN").write_text("rb1 rebuild complete; results are read-only\n")
    for d in out.iterdir():
        if d.is_dir() and not d.name.startswith("."):
            (d / "FROZEN").write_text("rb1 rebuild complete\n")
    _log(out, "rebuild", "done")
    print(f"done. Verdict: {out / 'verdict.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
