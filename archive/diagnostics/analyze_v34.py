"""
analyze_v34.py — compute the headline Δ and evaluate G1 from per_trajectory.csv.

The v33b driver's `delta_agent_vs_corr.json` aggregator returned NaN because
n_paired = 1. This script does the same paired-bootstrap computation but
correctly reports *why* it cannot evaluate (n_paired too small, no fires,
event_t broken, etc.) and writes a self-describing decision JSON.

Run:
    python3 analyze_v34.py path/to/per_trajectory.csv \\
        --bootstrap 5000 --gate 5 --tee decision_v34.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


SUP_CRITERION = {
    "cws":       lambda v: float(v) >= 1.0,
    "llm_agent": lambda v: float(v) >= 0.7,
}


# ---------------------------------------------------------------------------
# Paired bootstrap, clustered by seed (matches v33b config:
#   bootstrap.cluster_by = seed, n_boot = 5000, ci = 0.95)
# ---------------------------------------------------------------------------
def paired_bootstrap_delta(
    paired_values: list[float],
    seed_keys: list[int],
    n_boot: int = 5000,
    ci: float = 0.95,
    rng_seed: int = 0,
) -> dict:
    if len(paired_values) == 0:
        return {
            "n_paired": 0, "median_delta": float("nan"),
            "ci_lower": float("nan"), "ci_upper": float("nan"),
            "ci_excludes_zero": False,
        }

    paired = np.asarray(paired_values, dtype=float)
    seeds = np.asarray(seed_keys)

    # Cluster bootstrap: resample seeds with replacement, take all pairs
    # belonging to those seeds. (If multiple pairs share a seed, they move
    # together; this is the correct unit-of-resampling here.)
    by_seed: dict[int, list[float]] = defaultdict(list)
    for s, v in zip(seeds, paired):
        by_seed[int(s)].append(v)
    seed_list = list(by_seed.keys())

    rng = np.random.default_rng(rng_seed)
    medians = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.choice(seed_list, size=len(seed_list), replace=True)
        sample = np.concatenate([by_seed[s] for s in picked])
        medians[b] = float(np.median(sample)) if sample.size else float("nan")

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.nanquantile(medians, [alpha, 1.0 - alpha])
    return {
        "n_paired": int(paired.size),
        "n_seeds":  len(seed_list),
        "median_delta": float(np.median(paired)),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "ci_excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
    }


def _wide_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot per_trajectory.csv to one row per (substrate, sweep_value, seed)
    with one column per diagnostic's lead time."""
    df = df.copy()
    df["lead"] = np.where(
        (df["alarm_t"] >= 0) & (df["event_t"] >= 0),
        df["event_t"] - df["alarm_t"],
        np.nan,
    )
    return df.pivot_table(
        index=["substrate", "sweep_value", "seed", "event_t"],
        columns="diag",
        values="lead",
        aggfunc="first",
    ).reset_index()


def evaluate_one(
    wide: pd.DataFrame,
    substrate: str,
    agent_diag: str,
    corr_diag: str,
    n_boot: int,
    gate_threshold: float,
) -> dict:
    sup_test = SUP_CRITERION[substrate]
    sub = wide[(wide["substrate"] == substrate)
               & (wide["sweep_value"].apply(sup_test))
               & (wide["event_t"] >= 0)].copy()

    n_eligible = len(sub)
    paired = sub.dropna(subset=[agent_diag, corr_diag])
    deltas = (paired[agent_diag] - paired[corr_diag]).tolist()
    seed_keys = paired["seed"].tolist()

    boot = paired_bootstrap_delta(deltas, seed_keys, n_boot=n_boot)

    gate_pass = (
        boot["n_paired"] >= 20
        and not math.isnan(boot["median_delta"])
        and boot["median_delta"] >= gate_threshold
        and boot["ci_excludes_zero"]
    )
    return {
        "substrate": substrate,
        "agent_diag": agent_diag,
        "corr_diag": corr_diag,
        "n_eligible_supercritical": int(n_eligible),
        "agent_diag_n_fired_super": int(sub[agent_diag].notna().sum()),
        "corr_diag_n_fired_super":  int(sub[corr_diag].notna().sum()),
        **boot,
        "gate_threshold": gate_threshold,
        "gate_pass": gate_pass,
        "gate_status": _gate_status(boot, gate_threshold),
    }


def _gate_status(boot: dict, gate_threshold: float) -> str:
    if boot["n_paired"] == 0:
        return "UNDECIDABLE: 0 paired detections — recalibrate baseline thresholds first"
    if boot["n_paired"] < 20:
        return f"UNDECIDABLE: only {boot['n_paired']} paired detections (target >= 20)"
    if math.isnan(boot["median_delta"]):
        return "UNDECIDABLE: bootstrap returned NaN"
    if boot["median_delta"] < gate_threshold:
        return f"FAIL: median Δ = {boot['median_delta']:.1f} < {gate_threshold}"
    if not boot["ci_excludes_zero"]:
        return f"WEAK: median Δ = {boot['median_delta']:.1f} but CI [{boot['ci_lower']:.1f}, {boot['ci_upper']:.1f}] crosses zero"
    return f"PASS: median Δ = {boot['median_delta']:.1f}, CI [{boot['ci_lower']:.1f}, {boot['ci_upper']:.1f}] excludes 0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="per_trajectory.csv")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--gate", type=float, default=5.0,
                    help="G1 threshold (steps). Default 5 per MasterPlan §13.")
    ap.add_argument("--tee", default=None,
                    help="Also write JSON summary to this path.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["sweep_value"] = df["sweep_value"].astype(float)
    df["alarm_t"]     = df["alarm_t"].astype(int)
    df["event_t"]     = df["event_t"].astype(int)
    wide = _wide_table(df)

    summary: dict = {"by_substrate": {}, "decision": {}}

    for substrate in df["substrate"].unique():
        results = []
        # Headline pair: kappa_bar vs srinivasan2026 (the .tex §4.1 head-to-head)
        for agent in ("geomherd_kappa_bar", "geomherd_tau_sing"):
            for corr in ("srinivasan2026", "sandhu2016", "gong2023", "csad_simple"):
                if agent in wide.columns and corr in wide.columns:
                    results.append(evaluate_one(
                        wide, substrate, agent, corr,
                        n_boot=args.bootstrap, gate_threshold=args.gate,
                    ))
        summary["by_substrate"][substrate] = results

        # Headline decision: kappa_bar vs srinivasan2026
        headline = next(
            (r for r in results
             if r["agent_diag"] == "geomherd_kappa_bar"
             and r["corr_diag"]  == "srinivasan2026"),
            None,
        )
        summary["decision"][substrate] = headline

    # ---- print ----
    print("=" * 80)
    print("E1 v34 — Δ_agent_minus_corr  (gate threshold = "
          f"{args.gate} steps, paired-bootstrap n_boot={args.bootstrap})")
    print("=" * 80)
    for substrate, rs in summary["by_substrate"].items():
        print(f"\n--- substrate = {substrate} ---")
        for r in rs:
            print(
                f"  {r['agent_diag']:24s}  vs  {r['corr_diag']:18s}  "
                f"n_paired={r['n_paired']:3d}  "
                f"Δ={r['median_delta']:7.2f}  "
                f"CI=[{r['ci_lower']:6.2f}, {r['ci_upper']:6.2f}]  "
                f"→ {r['gate_status']}"
            )

    print("\n" + "=" * 80)
    print("HEADLINE DECISION (kappa_bar − srinivasan2026)")
    print("=" * 80)
    for substrate, hl in summary["decision"].items():
        if hl is None:
            print(f"  {substrate}: cannot evaluate (kappa_bar or srinivasan2026 missing)")
            continue
        marker = "✓ PASS" if hl["gate_pass"] else "✗"
        print(f"  {substrate}:  {marker}  {hl['gate_status']}")

    # ---- decide framing ----
    cws = summary["decision"].get("cws")
    if cws is not None and cws["gate_pass"]:
        next_step = (
            "G1 PASSES on CWS. Per Decision Rule row 1 (one substrate sufficient "
            "to keep Ricci-headline tone), proceed to fix LLM-agent event "
            "detection then re-run v34_full to consolidate."
        )
    elif cws is not None and (cws["n_paired"] < 20 or math.isnan(cws["median_delta"])):
        next_step = (
            "G1 UNDECIDABLE on CWS. Calibration still incomplete. Run "
            "archive/diagnostics/diagnose_kappa_bar.py on a single supercritical trajectory to "
            "verify the diagnostic actually computes a non-trivial trace."
        )
    elif cws is not None and not cws["ci_excludes_zero"]:
        next_step = (
            "G1 WEAK on CWS (CI crosses zero). Per Decision Rule row 2, keep "
            "Ricci-headline tone but reframe §4.1 as 'co-localized lead time'; "
            "scale to >=50 seeds before final decision."
        )
    elif cws is not None:
        next_step = (
            "G1 FAILS on CWS. Per Decision Rule row 3, switch to Framing 2′ "
            "(joint diagnostic). Rewrite §1 / §3.2 / §4.1; the experiments stay."
        )
    else:
        next_step = "No CWS results found; inspect raw_results.json."

    summary["next_step"] = next_step
    print("\n" + "=" * 80)
    print("NEXT STEP")
    print("=" * 80)
    print(next_step)

    if args.tee:
        Path(args.tee).write_text(json.dumps(summary, indent=2, default=float))
        print(f"\n→ wrote {args.tee}")


if __name__ == "__main__":
    main()
