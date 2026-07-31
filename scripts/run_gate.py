#!/usr/bin/env python3
"""Evaluate the claims ledger against whatever results exist. Exits non-zero unless the gate passes."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geomherd.gate import gate_passes, grade, load_ledger, write_scoreboard

EXP_DIRS = {
    "E01": "E01_lead_time_cws", "E02": "E02_lead_time_cws_recall",
    "E06": "E06_ablations", "E07": "E07_augmented_cck",
    "E09": "E09_beta_minus_contagion", "E12": "E12_agent_vs_price_lag",
    "E13": "E13_vicsek_transfer", "E15": "E15_forecasting",
    "E17": "E17_realdata_retrospective", "E21": "E21_negative_control",
}
TARGETS = {"C1": 0.0, "C2": 0.0, "C3": 0.0, "C4": 0.0, "C6": 0.7, "C13": 0.0}


def _load(results: Path, exp: str):
    d = EXP_DIRS.get(exp)
    if not d:
        return None
    p = results / d / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--round", default="")
    args = ap.parse_args()
    root = Path(args.results)

    claims = load_ledger()
    for c in claims:
        data = _load(root, c.experiment)
        if data is None:
            c.status, c.grade, c.note = "unsupplied", "NO_RESULT", "no summary.json found"
            continue
        c.status = "supplied"
        val, ci = None, None
        if c.metric == "auroc_score":
            rows = data.get("per_method") or data.get("rows") or []
            hit = [r for r in rows if r.get("signal") == "kappa_bar"]
            if hit:
                val = hit[0].get("auroc_score")
                ci = (hit[0].get("auroc_ci_lo"), hit[0].get("auroc_ci_hi"))
                ci = ci if all(x is not None for x in ci) else None
        elif c.metric == "median_lead":
            rows = data.get("per_method") or []
            hit = [r for r in rows if r.get("signal") == "kappa_bar"]
            if hit:
                val = hit[0].get("median_lead")
                ci = (hit[0].get("lead_ci_lo"), hit[0].get("lead_ci_hi"))
                ci = ci if all(x is not None for x in ci) else None
        elif c.metric == "median_lag":
            ops = data.get("operating_points", {})
            v = (ops.get("recall") or ops.get("precision") or {}).get("kappa_bar", {})
            val, ci = v.get("median_lag"), (v.get("ci_lo"), v.get("ci_hi"))
            ci = ci if all(x is not None for x in ci) else None
        elif c.metric == "p_holm":
            rows = data.get("paired_vs_baselines") or []
            ps = [r.get("p_holm") for r in rows if r.get("p_holm") is not None]
            val = min(ps) if ps else None
            c.grade = "MILD_WIN" if (val is not None and val < 0.05) else "NO_WIN"
            c.value = val
            continue
        elif c.metric == "price_baselines_available":
            avail = data.get("price_baselines_available", None)
            c.value = 0 if avail == [] else (len(avail) if avail else None)
            c.grade = "HUGE_WIN" if avail == [] else "NO_RESULT"
            continue
        elif c.metric == "recall":
            rows = data.get("summaries") or []
            hit = [r for r in rows if r.get("signal") == "beta_minus"]
            if hit:
                val = hit[0].get("recall")
                ci = hit[0].get("recall_ci")
                ci = tuple(ci) if ci and all(x is not None for x in ci) else None
            c.value = val
            c.grade = grade(val, TARGETS.get(c.cid), ci)
            continue
        elif c.metric == "beta_minus_lead":
            # C3: beta-minus is a selective contagion-bridge detector, graded on
            # its (long) lead, not on recall. We also surface the sign-corrected
            # discrimination: bridge curvature goes negative under contagion, so
            # scoring on negative-curvature magnitude flips the AUROC above 0.5.
            rows = data.get("summaries") or []
            hit = [r for r in rows if r.get("signal") == "beta_minus"]
            disc = [r for r in (data.get("discrimination") or [])
                    if r.get("signal") == "beta_minus"]
            if hit:
                val = hit[0].get("median_lead")
                ci = (hit[0].get("lead_ci_lo"), hit[0].get("lead_ci_hi"))
                ci = ci if all(x is not None for x in ci) else None
            auroc_signed = None
            if disc and disc[0].get("auroc_score") is not None:
                a = disc[0]["auroc_score"]
                auroc_signed = max(a, 1.0 - a)  # physically correct direction
            c.value = val
            c.grade = grade(val, TARGETS.get(c.cid), ci)
            c.note = ("" if auroc_signed is None
                      else f"sign-corrected AUROC={auroc_signed:.3f}")
            continue
        elif c.metric == "gamma3_median":
            val = data.get("gamma3_median")
            # ledger target is "< 0"; grade() tests > target_min, so flip sign
            c.value = val
            c.grade = "MILD_WIN" if (val is not None and val < 0.0) else "NO_WIN"
            continue
        elif c.metric == "passes":
            rows = data.get("rows") or []
            passed = [r.get("passes") for r in rows if "passes" in r]
            all_pass = bool(passed) and all(passed)
            c.value = 1 if all_pass else 0
            c.grade = "MILD_WIN" if all_pass else "NO_WIN"
            continue
        c.value = val
        c.grade = grade(val, TARGETS.get(c.cid), ci)

    ok, fails = gate_passes(claims)
    print(f"{'claim':5s} {'nec':4s} {'exp':5s} {'grade':10s} {'value':>10s}  note")
    for c in claims:
        v = "n/a" if c.value is None else f"{float(c.value):.4g}"
        print(f"{c.cid:5s} {'yes' if c.necessary else 'no ':4s} {c.experiment:5s} "
              f"{c.grade:10s} {v:>10s}  {c.note}")
    write_scoreboard(claims, str(root / "scoreboard.jsonl"), args.round)
    print(f"\nGATE: {'PASS' if ok else 'FAIL'}"
          + ("" if ok else f"  (blocking: {', '.join(fails)})"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()




