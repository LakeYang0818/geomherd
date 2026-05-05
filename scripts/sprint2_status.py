#!/usr/bin/env python3
"""
sprint2_status.py — one-screen summary of Sprint 2 substrate gates.

Reads (if present):
  MAGeomHerd/results/sprint_2/v35_ctz_path_a/summary.json
  MAGeomHerd/results/sprint_2/v35_llm_agent/summary.json
  MAGeomHerd/results/sprint_2/v35_realdata/summary.json
  MAGeomHerd/results/sprint_2/v35_vicsek/summary.json
  MAGeomHerd/results/sprint_2/cross_substrate_summary.json

…and prints, per substrate, the three quantities that decide the gate
under both modes:
  fire_rate, marginal_cond_median_lead, headline_delta (median + ci excludes 0).

Plus a one-line verdict that maps to the §8 playbook in MASTERPLAN v3.3.

This script is a reader, not a writer. It mutates nothing and is safe to
run mid-EC2-pull.

Usage:
    python scripts/sprint2_status.py [--repo-root .]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def _try_load(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _fmt_num(x, fmt=".2f", missing="—"):
    if x is None:
        return missing
    try:
        if not (x == x):  # NaN
            return missing
    except Exception:
        return missing
    try:
        return format(x, fmt)
    except Exception:
        return str(x)


def _summarize(label: str, summary: Optional[dict]) -> None:
    print(f"  {label}")
    print(f"  {'-' * len(label)}")
    if summary is None:
        print("    summary.json not found — has the run finished?")
        return
    gate = summary.get("gate", {}) or {}
    dh_raw = summary.get("diagnostic_health") or {}
    if isinstance(dh_raw.get("llm_agent"), dict) and "geomherd_kappa_bar" not in dh_raw:
        health = dh_raw.get("llm_agent", {}).get("geomherd_kappa_bar", {}) or {}
    elif isinstance(dh_raw.get("ctz"), dict) and "geomherd_kappa_bar" not in dh_raw:
        health = dh_raw.get("ctz", {}).get("geomherd_kappa_bar", {}) or {}
    else:
        health = dh_raw.get("geomherd_kappa_bar", {}) or {}
    headline = summary.get("headline_delta", {}) or {}

    mode = gate.get("mode", "(legacy default — no mode field)")
    verdict = gate.get("verdict", "?")
    fire_rate = gate.get("fire_rate", health.get("TPR"))
    n_fires_super = health.get("n_fires_super")
    if n_fires_super is None:
        n_fires_super = health.get("n_fired_supercritical")
    marginal_lead = gate.get("marginal_cond_median_lead")
    delta_med = headline.get("median")
    delta_ci_lo = headline.get("ci_lower")
    delta_ci_hi = headline.get("ci_upper")
    n_paired = headline.get("n_paired")
    ci_ex0 = headline.get("ci_excludes_zero")

    print(f"    mode                                 : {mode}")
    print(f"    verdict                              : {verdict}")
    print(f"    fire_rate (super)                    : "
          f"{_fmt_num(fire_rate, '.3f')}  "
          f"(n_fires_super={n_fires_super})")
    print(f"    marginal cond. median lead           : "
          f"{_fmt_num(marginal_lead, '.1f')}  steps")
    print(f"    headline Δ vs srinivasan2026         : "
          f"{_fmt_num(delta_med, '.1f')}  "
          f"CI=[{_fmt_num(delta_ci_lo, '.1f')}, {_fmt_num(delta_ci_hi, '.1f')}]  "
          f"n_paired={n_paired}  ci_excludes_zero={ci_ex0}")

    # Verdict triage — points at MASTERPLAN.md §8 sub-section
    if verdict == "PASS":
        print("    → PASS. No action needed.")
        return
    if mode == "v34c_legacy":
        if not (delta_med is not None and delta_med >= 5):
            print("    → Δ-side of v34c_legacy gate failing. The paper has pivoted")
            print("      to v34d_sparse for the sparse high-precision detector;")
            print("      add `mode: v34d_sparse` to the YAML's gate block (cf.")
            print("      MASTERPLAN.md §8.1 / §6 v3.3 decision log).")
        elif not bool(ci_ex0):
            print("    → Δ median ≥ 5 but CI includes 0. Same as above:")
            print("      consider gate.mode: v34d_sparse, or add seeds to narrow CI.")
        else:
            print("    → Δ-side OK, fire-rate floor failed. See MASTERPLAN.md §8.1")
            print("      tuning ladder (knn_k → window → k_sigma).")
    elif mode == "v34d_sparse":
        if marginal_lead is None or not (marginal_lead > 0):
            print("    → marginal cond. median lead ≤ 0. Detector fires post-event")
            print("      in median; this is a substrate / event-detection issue.")
            print("      See MASTERPLAN.md §8.1 (CTZ) / §8.2 (LLM-agent).")
        elif fire_rate is None or fire_rate < 0.02:
            print("    → fire_rate < 0.02. Detector almost never fires.")
            print("      See MASTERPLAN.md §8.1 tuning ladder.")
        else:
            print("    → Some other gate field failed; inspect summary.json directly.")
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    args = ap.parse_args()
    base = (args.repo_root / "MAGeomHerd" / "results" / "sprint_2").resolve()
    if not base.exists():
        print(f"[sprint2_status] no Sprint 2 results dir at {base}")
        return 1

    print(f"[sprint2_status] reading {base}\n")
    for label, sub in [
        ("CTZ Path A (v35)", "v35_ctz_path_a"),
        ("LLM-agent (v35)", "v35_llm_agent"),
        ("Vicsek (v35)",    "v35_vicsek"),
        ("13F retrospective (v35)", "v35_realdata"),
    ]:
        _summarize(label, _try_load(base / sub / "summary.json"))

    cross = _try_load(base / "cross_substrate_summary.json")
    if cross:
        print("  Cross-substrate aggregator")
        print("  --------------------------")
        gate = cross.get("gate", {}) or {}
        for k, v in gate.items():
            print(f"    {k:30s} : {v}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
