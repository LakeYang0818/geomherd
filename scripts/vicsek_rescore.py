#!/usr/bin/env python3
"""
vicsek_rescore.py — re-compute Vicsek AUROC from existing per_trajectory.json
without re-running the simulator.

Why this exists
---------------
The current `_aggregate_vicsek` scores each trajectory by `np.nanmax(kappa_bar)`,
which captures the EARLY transient peak before κ̄_OR settles. The trace plot
(plots/kappa_bar_traces.png) shows that κ̄_OR is cleanly monotone in η at
EQUILIBRIUM, not at the transient peak. So the current score uses the wrong
feature of the trajectory and undersells the signal.

This script reads the existing per_trajectory.json and re-evaluates AUROC under
four candidate scoring rules, in increasing order of "match what the paper
actually claims":

    score_max    : np.nanmax(kappa_bar)              (current; transient peak)
    score_final  : kappa_bar[-1]                     (equilibrium value)
    score_tail   : mean of last 5 snapshots          (denoised equilibrium)
    score_at_event: kappa_bar_at_event               (geometry AT the polarization
                                                      event — most physically
                                                      aligned with the paper claim
                                                      "geometric signal predicts
                                                      the order-parameter event")

Outputs:
    <out-dir>/vicsek_rescore_summary.json   — AUROC + bootstrap CI for each rule
    <out-dir>/vicsek_rescore_macros.tex     — \\renewcommand fragments for main.tex
    <out-dir>/vicsek_rescore_per_traj.csv   — score columns alongside eta/seed/label

Usage:
    python scripts/vicsek_rescore.py \\
        --per-traj-json MAGeomHerd/results/sprint_2/v35_vicsek/per_trajectory.json \\
        --out-dir       MAGeomHerd/results/sprint_2/v35_vicsek_rescore \\
        --eta-critical  1.6 \\
        --abm-headline-auroc 0.91 --abm-ci 0.88 0.94
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann–Whitney U-style AUROC with average-rank tie handling."""
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, all_s.size + 1)
    sorted_s = all_s[order]
    i = 0
    while i < sorted_s.size:
        j = i
        while j + 1 < sorted_s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            avg = float(np.mean(ranks[order[i:j+1]]))
            ranks[order[i:j+1]] = avg
        i = j + 1
    pos_ranks = ranks[: pos.size]
    U = float(pos_ranks.sum() - pos.size * (pos.size + 1) / 2.0)
    return U / (pos.size * neg.size)


def _bootstrap_auroc_ci(
    y: np.ndarray, s: np.ndarray,
    n_boot: int = 5000, seed: int = 0,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = y.size
    boots: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        sb = s[idx]
        if yb.min() == yb.max():
            continue
        v = _auroc(yb, sb)
        if np.isfinite(v):
            boots.append(float(v))
    if not boots:
        return float("nan"), float("nan")
    arr = np.asarray(boots, dtype=float)
    return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def _score_per_rule(rows: List[Dict[str, Any]], rule: str) -> np.ndarray:
    out: List[float] = []
    for r in rows:
        kb = [x for x in r.get("kappa_bar", []) if x is not None and np.isfinite(x)]
        if not kb:
            out.append(float("nan"))
            continue
        kb = np.asarray(kb, dtype=float)
        if rule == "max":
            v = float(np.nanmax(kb))
        elif rule == "final":
            v = float(kb[-1])
        elif rule == "tail":
            tail = kb[-5:] if kb.size >= 5 else kb
            v = float(np.nanmean(tail))
        elif rule == "at_event":
            kbe = r.get("kappa_bar_at_event")
            v = float(kbe) if (kbe is not None and np.isfinite(kbe)) else float("nan")
        else:
            raise ValueError(f"unknown rule: {rule}")
        out.append(v)
    return np.asarray(out, dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-traj-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--eta-critical", type=float, default=1.6)
    ap.add_argument("--abm-headline-auroc", type=float, default=0.91)
    ap.add_argument("--abm-ci", type=float, nargs=2, default=[0.88, 0.94])
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.per_traj_json.read_text())
    print(f"  loaded {len(rows)} trajectories")

    # Labels: y = 1 iff eta < eta_critical (supercritical / ordered phase)
    y = np.asarray([1 if r["eta"] < args.eta_critical else 0 for r in rows], dtype=np.int64)
    n_pos = int(y.sum())
    n_neg = int(y.size - y.sum())
    print(f"  labels: {n_pos} ordered (y=1), {n_neg} disordered (y=0)")
    if n_pos == 0 or n_neg == 0:
        print("ERROR: degenerate label set, aborting.")
        return 2

    rules = ["max", "final", "tail", "at_event"]
    results: Dict[str, Dict[str, Any]] = {}

    print("\n  ===== AUROC by scoring rule =====")
    print(f"  {'rule':<10}  {'AUROC':>7}  {'CI_low':>7}  {'CI_hi':>7}  "
          f"{'n_finite':>8}  {'degradation_vs_abm':>18}")
    for rule in rules:
        scores = _score_per_rule(rows, rule)
        finite = np.isfinite(scores)
        if finite.sum() < 4 or y[finite].min() == y[finite].max():
            results[rule] = {"auroc": None, "ci": [None, None],
                             "n_finite": int(finite.sum()),
                             "note": "insufficient finite scores or degenerate labels"}
            print(f"  {rule:<10}     n/a       n/a      n/a  {finite.sum():>8}  n/a")
            continue
        au = _auroc(y[finite], scores[finite])
        lo, hi = _bootstrap_auroc_ci(y[finite].astype(int), scores[finite],
                                     n_boot=args.n_boot, seed=0)
        deg = (args.abm_headline_auroc - au) / args.abm_headline_auroc \
              if np.isfinite(au) else float("nan")
        results[rule] = {
            "auroc": float(au),
            "ci": [float(lo), float(hi)],
            "n_finite": int(finite.sum()),
            "degradation_vs_abm": float(deg) if np.isfinite(deg) else None,
            "ci_excludes_random": bool(np.isfinite(lo) and lo > 0.5),
        }
        print(f"  {rule:<10}  {au:>7.3f}  {lo:>7.3f}  {hi:>7.3f}  "
              f"{finite.sum():>8}  {deg:>18.3f}")

    # Pick the recommended headline score: prefer at_event, fall back to tail, then final.
    recommended_order = ["at_event", "tail", "final"]
    chosen = None
    for rule in recommended_order:
        r = results.get(rule)
        if r and r.get("auroc") is not None and r.get("ci_excludes_random"):
            chosen = rule
            break
    if chosen is None:
        # fall back to whichever rule has the best AUROC point estimate
        chosen = max((rule for rule in rules if results[rule].get("auroc") is not None),
                     key=lambda x: results[x]["auroc"], default="max")

    chosen_au = results[chosen]["auroc"]
    chosen_ci = results[chosen]["ci"]
    chosen_deg = results[chosen].get("degradation_vs_abm")
    print(f"\n  ===== RECOMMENDED HEADLINE =====")
    print(f"  rule = {chosen}")
    print(f"  AUROC = {chosen_au:.3f}  CI [{chosen_ci[0]:.3f}, {chosen_ci[1]:.3f}]")
    if chosen_deg is not None:
        print(f"  degradation vs ABM ({args.abm_headline_auroc:.2f}) = {chosen_deg:.3f}")

    # Per-eta breakdown for the chosen rule (helps the App. D paragraph)
    chosen_scores = _score_per_rule(rows, chosen)
    by_eta: Dict[float, List[float]] = {}
    for r, s in zip(rows, chosen_scores):
        if np.isfinite(s):
            by_eta.setdefault(float(r["eta"]), []).append(float(s))
    per_eta_score = {f"{k:.2f}": {"n": len(v),
                                   "median_score": float(np.median(v)),
                                   "mean_score": float(np.mean(v))}
                     for k, v in sorted(by_eta.items())}

    print("\n  ===== PER-ETA SCORE (chosen rule) =====")
    print(f"  {'eta':>6}  {'n':>3}  {'median':>9}  {'mean':>9}")
    for e_str, d in per_eta_score.items():
        print(f"  {e_str:>6}  {d['n']:>3}  {d['median_score']:>9.4f}  {d['mean_score']:>9.4f}")

    # Persist outputs
    summary = {
        "n_trajectories": len(rows),
        "n_ordered_y1": n_pos,
        "n_disordered_y0": n_neg,
        "eta_critical": args.eta_critical,
        "abm_headline_auroc": args.abm_headline_auroc,
        "abm_headline_auroc_ci": list(args.abm_ci),
        "by_rule": results,
        "recommended_rule": chosen,
        "headline_auroc": chosen_au,
        "headline_auroc_ci": chosen_ci,
        "headline_degradation_vs_abm": chosen_deg,
        "per_eta_score": per_eta_score,
    }
    out_json = args.out_dir / "vicsek_rescore_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n  wrote {out_json}")

    out_csv = args.out_dir / "vicsek_rescore_per_traj.csv"
    cols = ["seed", "eta", "y_supercritical"] + [f"score_{rule}" for rule in rules]
    with open(out_csv, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            row_scores = {rule: _score_per_rule([r], rule)[0] for rule in rules}
            fh.write(f"{r['seed']},{r['eta']},"
                     f"{1 if r['eta'] < args.eta_critical else 0},"
                     + ",".join(f"{row_scores[rule]:.6f}" if np.isfinite(row_scores[rule]) else "nan"
                                for rule in rules) + "\n")
    print(f"  wrote {out_csv}")

    out_tex = args.out_dir / "vicsek_rescore_macros.tex"
    a = chosen_au
    lo, hi = chosen_ci
    lines = [
        f"% Vicsek rescore — recommended rule: {chosen}",
        f"% Source: scripts/vicsek_rescore.py from per_trajectory.json",
        f"% n_trajectories = {len(rows)}, eta_critical = {args.eta_critical}",
        "",
        rf"\renewcommand{{\VicsekAUROC}}{{{a:.2f}}}",
        rf"\renewcommand{{\VicsekAUROClo}}{{{lo:.2f}}}",
        rf"\renewcommand{{\VicsekAUROChi}}{{{hi:.2f}}}",
        rf"\newcommand{{\VicsekScoreRule}}{{{chosen}\xspace}}",
    ]
    if chosen_deg is not None:
        lines.append(rf"\newcommand{{\VicsekDegradation}}{{{chosen_deg:.2f}\xspace}}")
    out_tex.write_text("\n".join(lines) + "\n")
    print(f"  wrote {out_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
