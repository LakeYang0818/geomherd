r"""Sprint 4 S4: camera-ready polish.

Final pre-submission pass once Sprint 2 and the Sprint 4 follow-ons have
all closed. Three jobs:

1. Validate that data.md no longer carries [ASSUMED] markers (or, if it
   does, that they are explicitly flagged as expected leftovers like the
   "ASSUMED [SEED-NEAREST]" entries in App E pseudo rows).
2. Validate that paper/main.tex has no \sprintTwo{} or \pendingMacro{}
   sentinels left.
3. Emit a reproducibility kit: SHA1 of every config + driver, the
   list of realized vs pseudo entries, and a docker-tag stub for
   the camera-ready supplement.

Inputs: paper/main.tex, data.md, results/sprint_{2,3,4}/run.json.
Outputs:
  - results/sprint_4/S4_camera_ready/repro_kit.json
  - results/sprint_4/S4_camera_ready/audit.json   (PASS/FAIL per check)
  - results/sprint_4/S4_camera_ready/summary.json

This task is non-destructive — it only audits and reports. It does NOT
edit data.md or main.tex. The Sprint 2 aggregator (sprint2/05_aggregate)
is the only script that ever rewrites the manuscript.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger("S4")


def sha1_file(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_data_md(data_md: Path) -> Dict:
    """Search for [ASSUMED], [PSEUDO], [PENDING] markers and report counts."""
    if not data_md.exists():
        return {"path": str(data_md), "exists": False, "markers": {}}

    text = data_md.read_text()
    counts = {
        "ASSUMED":  len(re.findall(r"\[ASSUMED\]", text)),
        "PSEUDO":   len(re.findall(r"\[PSEUDO\]", text)),
        "PENDING":  len(re.findall(r"\[PENDING\]", text)),
        "REALIZED": len(re.findall(r"\[REALIZED\]", text)),
    }
    return {"path": str(data_md), "exists": True, "markers": counts}


def audit_main_tex(main_tex: Path) -> Dict:
    r"""Look for the \sprintTwo{} sentinel and pending-macro markers."""
    if not main_tex.exists():
        return {"path": str(main_tex), "exists": False}

    text = main_tex.read_text()
    return {
        "path": str(main_tex),
        "exists": True,
        "sprint_two_blocks":   len(re.findall(r"\\sprintTwo\{", text)),
        "pending_macros":      len(re.findall(r"\\pendingMacro", text)),
        "TODO_comments":       len(re.findall(r"%\s*TODO", text)),
        "FIXME_comments":      len(re.findall(r"%\s*FIXME", text)),
    }


def audit_run_records(results_root: Path) -> Dict:
    """Collect the run.json from each sprint and report overall status."""
    status = {}
    for sprint in ("sprint_2", "sprint_3", "sprint_4"):
        run = results_root / sprint / "run.json"
        if run.exists():
            status[sprint] = json.loads(run.read_text())
        else:
            status[sprint] = {"status": "NOT_RUN"}
    return status


def collect_config_hashes(repo_root: Path) -> Dict[str, str]:
    """SHA1 of every active config and driver — for the repro kit."""
    paths = []
    config_dir = repo_root / "MAGeomHerd/configs"
    if config_dir.exists():
        paths.extend(sorted(config_dir.glob("*.yaml")))
    driver = repo_root / "MAGeomHerd/driver.py"
    if driver.exists():
        paths.append(driver)

    return {str(p.relative_to(repo_root)): sha1_file(p) for p in paths}


def main() -> int:
    parser = argparse.ArgumentParser(description="Sprint 4 S4 camera-ready audit")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "MAGeomHerd/results/sprint_4/S4_camera_ready",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data_md_audit  = audit_data_md(args.repo_root / "data.md")
    main_tex_audit = audit_main_tex(args.repo_root / "paper/main.tex")
    run_audit      = audit_run_records(args.repo_root / "MAGeomHerd" / "results")

    # PASS/FAIL gates — strict, but configurable downstream.
    audit = {
        "data_md_no_assumed":  data_md_audit.get("markers", {}).get("ASSUMED", 99) == 0,
        "data_md_no_pending":  data_md_audit.get("markers", {}).get("PENDING", 99) == 0,
        "main_tex_no_sprint_two_sentinel": main_tex_audit.get("sprint_two_blocks", 99) == 0,
        "main_tex_no_pending_macros":      main_tex_audit.get("pending_macros", 99) == 0,
        "main_tex_no_TODO":                main_tex_audit.get("TODO_comments", 99) == 0,
    }
    audit_pass = all(audit.values())
    (args.out_dir / "audit.json").write_text(json.dumps({
        "checks": audit,
        "pass": audit_pass,
        "data_md": data_md_audit,
        "main_tex": main_tex_audit,
        "run_records": run_audit,
    }, indent=2))

    repro_kit = {
        "task_id": "S4",
        "config_hashes": collect_config_hashes(args.repo_root),
        "python_version": sys.version,
        "platform": sys.platform,
    }
    (args.out_dir / "repro_kit.json").write_text(json.dumps(repro_kit, indent=2))

    summary = {
        "task_id": "S4",
        "audit_pass": audit_pass,
        "audit_failures": [k for k, v in audit.items() if not v],
        "data_md": data_md_audit,
        "main_tex": main_tex_audit,
        "status": "ok" if audit_pass else "audit_failed",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    logger.info("Audit: %s (failures=%s)", "PASS" if audit_pass else "FAIL",
                summary["audit_failures"])
    return 0 if audit_pass else 1


if __name__ == "__main__":
    sys.exit(main())
