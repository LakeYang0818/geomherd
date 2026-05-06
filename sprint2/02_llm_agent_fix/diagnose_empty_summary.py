#!/usr/bin/env python3
"""
diagnose_empty_summary.py — figure out why v35_llm_agent/summary.json is empty.

Run this FIRST before applying any fix. It reads the existing artefacts under
MAGeomHerd/results/sprint_2/v35_llm_agent/ and prints a verdict identifying
which of three failure modes occurred:

  (A) E1 crashed before any seed completed
       - no diagnostics_health.json / lead_times_summary.json on disk
       - e1_v35_llm_agent.log ends with a Python traceback

  (B) E1 ran but produced no fires
       - JSONs exist but all detector fire counts are 0
       - usually: cache miss rate too high (no LLM responses returned)

  (C) E1 ran successfully but the summary writer's substrate key doesn't
      match the JSON's actual key
       - JSONs exist with non-zero data but under e.g. "llm" not "llm_agent"

Usage:
    python -m sprint2.02_llm_agent_fix.diagnose_empty_summary

Verdict codes:
    0  PASS (no problem detected; summary should not be empty)
    A  Failure mode A (E1 crashed)
    B  Failure mode B (no fires; cache likely)
    C  Failure mode C (key mismatch)
    X  Indeterminate (mixed signals, manual inspection required)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "MAGeomHerd/results/sprint_2/v35_llm_agent"
LOG = OUT_DIR / "logs/e1_v35_llm_agent.log"
EXPECTED_SUBSTRATE_KEY = "llm_agent"  # what the runner shell script looks for


def _load(name: str) -> Any:
    p = OUT_DIR / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception as e:
        return f"<unparseable: {e!r}>"


def _tail(path: Path, n_chars: int = 4000) -> str:
    if not path.exists():
        return "<log missing>"
    txt = path.read_text(errors="replace")
    return txt[-n_chars:] if len(txt) > n_chars else txt


def main() -> int:
    print("=" * 70)
    print(f"  diagnose_empty_summary  ::  {OUT_DIR}")
    print("=" * 70)

    if not OUT_DIR.exists():
        print("FATAL: output dir does not exist. Step 3 never started.")
        print(f"       expected: {OUT_DIR}")
        return ord("A")

    files = sorted(p.name for p in OUT_DIR.iterdir() if p.is_file())
    print(f"\nfiles in output dir ({len(files)}):")
    for f in files:
        sz = (OUT_DIR / f).stat().st_size
        print(f"  {sz:>10d}  {f}")

    health = _load("diagnostics_health.json")
    lead = _load("lead_times_summary.json")
    delta = _load("delta_agent_vs_corr.json")
    paired = _load("paired_bootstrap.json")

    have_health = isinstance(health, dict) and len(health) > 0
    have_lead = isinstance(lead, dict) and len(lead) > 0
    have_paired = isinstance(paired, dict) and len(paired) > 0

    print(f"\ndiagnostics_health.json present={have_health}")
    print(f"lead_times_summary.json   present={have_lead}")
    print(f"delta_agent_vs_corr.json  present={delta is not None}")
    print(f"paired_bootstrap.json     present={have_paired}")

    # ----- Failure mode A: nothing on disk --------------------------------
    nothing_present = not (have_health or have_lead or have_paired)
    if nothing_present:
        print("\nVERDICT: failure mode A — E1 crashed before any seed completed.")
        print("         the runner's `||` swallowed the non-zero exit and Step 4")
        print("         wrote a shell summary from missing inputs.")
        print(f"\nlast 4000 chars of {LOG.relative_to(REPO_ROOT)}:")
        print("-" * 70)
        print(_tail(LOG))
        print("-" * 70)
        print("\nNEXT: read the traceback above. Most common causes:")
        print("  - bedrock client init: AWS credentials / endpoint")
        print("  - cache.readonly + on_miss=skip with insufficient cache → no actions")
        print("  - import-time failure of patch_llm_tau_star")
        return ord("A")

    # ----- Determine actual top-level keys of the JSONs -------------------
    health_keys = list(health.keys()) if have_health else []
    lead_keys = list(lead.keys()) if have_lead else []
    print(f"\ntop-level keys in diagnostics_health.json: {health_keys}")
    print(f"top-level keys in lead_times_summary.json:   {lead_keys}")

    # ----- Failure mode C: key mismatch -----------------------------------
    if have_health and EXPECTED_SUBSTRATE_KEY not in health_keys:
        print("\nVERDICT: failure mode C — substrate key mismatch.")
        print(f"         summary writer looks for '{EXPECTED_SUBSTRATE_KEY}' but")
        print(f"         diagnostics_health.json has top-level keys: {health_keys}.")
        print("\nNEXT: in run_sprint_2b_llm_replay.sh Step 4, change `sub` from")
        print(f"      '{EXPECTED_SUBSTRATE_KEY}' to {health_keys[0]!r}, OR")
        print("      rerun with the substrate key fix patched into the E1 driver.")
        return ord("C")

    # ----- Failure mode B: ran but no fires -------------------------------
    if have_health and EXPECTED_SUBSTRATE_KEY in health_keys:
        sub_health = health[EXPECTED_SUBSTRATE_KEY] or {}
        kb = sub_health.get("geomherd_kappa_bar") or {}
        n_super = kb.get("n_super") or kb.get("n_seeds") or "?"
        n_fires = kb.get("n_fires_super", kb.get("fires_super", 0))
        fire_rate = kb.get("fire_rate_supercritical", kb.get("TPR"))
        print(f"\nκ̄_bar on supercritical: {n_fires} fires / {n_super}, rate={fire_rate}")

        if n_fires == 0:
            print("\nVERDICT: failure mode B — E1 ran but no κ̄ fires on supercritical.")
            print("         most common cause: cache miss rate too high")
            print("         (cache.readonly=true + on_miss=skip → no actions emitted)")
            print(f"\nNEXT: 1. count cache hits/misses in the E1 log:")
            print(f"           grep -cE 'cache_(hit|miss)' {LOG.relative_to(REPO_ROOT)}")
            print("      2. for a 1-seed × 1-sweep run only, flip the LLM config:")
            print("           cache.readonly: false")
            print("           cache.on_miss: call")
            print("         to populate the cache, then revert and rerun the full grid.")
            return ord("B")

        # No problem detected, summary should not be empty.
        print("\nVERDICT: PASS — health JSON has data; summary should not be empty.")
        print("         If summary.json is still empty, the bug is in the Step 4")
        print("         writer (run_sprint_2b_llm_replay.sh, lines ~40540-40649).")
        print("         Apply the hardened Step 4 patch (03_run_sprint_2b_llm_replay_step4_patch.sh).")
        return 0

    # ----- Indeterminate --------------------------------------------------
    print("\nVERDICT: X — indeterminate. Mixed signals; manual inspection needed.")
    print(f"         tail of {LOG.relative_to(REPO_ROOT)}:")
    print(_tail(LOG, 2000))
    return ord("X")


if __name__ == "__main__":
    sys.exit(main())
