
#!/usr/bin/env python3
"""Evaluate the claims ledger against whatever results exist.

Exits non-zero unless the gate passes.

[CHANGED] The runner previously graded three claims in ways that could not fail.

* **C13 compared nothing.** Its target was a floor of 0.0 on the method's own
  AUROC, so "curvature beats graph density" passed at 0.916 while density sat at
  0.973. It is now a comparison against the value the claim names, fetched from
  the same table, and it fails when the control is ahead.
* **Lead claims ignored the runway.** A median lead is a statement about
  anticipation only on a design where anticipation was possible. The runner now
  reads the guards, from `slate.csv` when the experiment emitted one and
  recomputed from `per_trajectory.csv` when it did not, and grades
  `NOT_MEASURABLE` rather than awarding a win to length bias.
* **C3 flipped its own AUROC to win.** `max(a, 1-a)` turns any channel into a
  discriminator. The direction now comes from the single orientation table, and
  a flip is reported as a flip with the mechanism evidence beside it.

Four claims were added for the results the audit produced, including one
recorded as a finding rather than a win, because a ledger that can only hold
wins will keep losing the negative result.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geomherd.evaluation import HIGHER_IS_ALARM, MECHANISM_EVIDENCE  # noqa: E402
from geomherd.evaluation.metrics import lead_summary  # noqa: E402
from geomherd.gate import (  # noqa: E402
    gate_passes,
    grade,
    grade_vs_comparator,
    load_ledger,
    write_scoreboard,
)

EXP_DIRS = {
    "E01": "E01_lead_time_cws", "E02": "E02_lead_time_cws_recall",
    "E06": "E06_ablations", "E07": "E07_augmented_cck",
    "E09": "E09_beta_minus_contagion", "E12": "E12_agent_vs_price_lag",
    "E13": "E13_vicsek_transfer", "E15": "E15_forecasting",
    "E17": "E17_realdata_retrospective", "E21": "E21_negative_control",
    "WO6": "wo6", "WO8E": "wo8e",
}
#: Floors only. Anything that is a comparison lives in the ledger's
#: `comparator` field and is graded by `grade_vs_comparator`.
TARGETS = {"C1": 0.0, "C2": 0.0, "C3": 0.0, "C4": 0.0, "C6": 0.7,
           "C15": 2.5, "C17": 2.5, "C18": 0.90}
METHOD = "kappa_bar"


def _load(results: Path, exp: str):
    d = EXP_DIRS.get(exp)
    if not d:
        return None
    p = results / d / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def _csv(results: Path, exp: str, name: str):
    d = EXP_DIRS.get(exp)
    if not d:
        return None
    p = results / d / name
    return pd.read_csv(p) if p.exists() else None


def _row(data, signal, key="per_method"):
    rows = data.get(key) or data.get("rows") or []
    hit = [r for r in rows if r.get("signal") == signal]
    return hit[0] if hit else {}


def lead_guard(results: Path, exp: str, signal: str = METHOD) -> dict:
    """Reportability for a lead claim, from the slate or recomputed.

    Preferring `slate.csv` and falling back to `per_trajectory.csv` means the
    gate works on results produced before the slate existed, which matters
    because the whole point is to re-grade the archive rather than only future
    runs.
    """
    sl = _csv(results, exp, "slate.csv")
    if sl is not None and signal in set(sl["signal"]):
        r = sl[sl["signal"] == signal].iloc[0].to_dict()
        r["source"] = "slate.csv"
        return r
    pt = _csv(results, exp, "per_trajectory.csv")
    if pt is None:
        return {"source": "none"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = lead_summary(pt, signal, n_boot=200)
    s["source"] = "per_trajectory.csv (recomputed)"
    return s


def _lead_note(g: dict, far=None) -> str:
    """The guards, plus the operating point the lead was measured at.

    A lead is a statement about a detector at a false-alarm rate, and a lead of
    162 steps at FAR 0.956 describes a detector that fires on almost every calm
    trajectory. Printing the two together costs one field and removes the only
    reading of a lead row that is flatly wrong.
    """
    if g.get("source") in (None, "none"):
        base = "no per-trajectory artifact: reportability unchecked"
        return base if far is None else f"far {float(far):.3f}, {base}"
    bits = [] if far is None else [f"far {float(far):.3f}"]
    if g.get("attainable_lead_median_steps") is not None:
        bits.append(f"ceiling {g['attainable_lead_median_steps']:.0f}")
    if g.get("lead_ceiling_ratio") is not None:
        bits.append(f"ratio {g['lead_ceiling_ratio']:.2f}")
    if g.get("lead_vs_event_corr") is not None:
        bits.append(f"r(lead,event) {g['lead_vs_event_corr']:.2f}")
    if g.get("frac_fired_at_earliest_snapshot") is not None:
        bits.append(f"{g['frac_fired_at_earliest_snapshot']:.0%} at first snapshot")
    return ", ".join(bits)


def evaluate(root: Path, claims) -> None:
    for c in claims:
        data = _load(root, c.experiment)

        # ---- claims that read a CSV rather than a summary -----------------
        if c.metric in ("beats_price", "beats_struct"):
            dom = _csv(root, c.experiment, "dominance_by_family.csv")
            if dom is None or c.metric not in dom.columns:
                c.status, c.grade = "unsupplied", "NO_RESULT"
                c.note = "no dominance_by_family.csv"
                continue
            n = int(dom[c.metric].astype(bool).sum())
            c.status, c.value = "supplied", n
            c.note = f"{n} of {len(dom)} budgets"
            if c.expect == "finding":
                c.grade = "FINDING"
                c.note += (" -- curvature is ahead of the free structural family "
                           "nowhere on this design" if n == 0 else
                           " -- curvature is ahead at these budgets")
            else:
                c.grade = grade(n, TARGETS.get(c.cid))
            continue

        if c.metric == "min_sign_consistency":
            mo = _csv(root, c.experiment, "mechanism_orientation.csv")
            declared = [s for s in MECHANISM_EVIDENCE if not s.endswith("_guarded")]
            if mo is None:
                # The evidence block in the orientation table is the fallback,
                # and it is the copy the detector actually reads.
                vals = [MECHANISM_EVIDENCE[s]["sign_consistency"] for s in declared]
            else:
                sub = mo[mo["signal"].isin(declared)]
                vals = sub["within_trajectory_sign_consistency"].tolist()
            c.status = "supplied" if vals else "unsupplied"
            c.value = min(vals) if vals else None
            c.grade = grade(c.value, TARGETS.get(c.cid))
            c.note = f"{len(vals)} re-declared channel(s): " + ", ".join(declared)
            continue

        if c.metric == "n_channels_surviving":
            sb = None
            p = root / EXP_DIRS[c.experiment] / "scoreboard.json"
            if p.exists():
                sb = json.loads(p.read_text())
            if not sb:
                c.status, c.grade = "unsupplied", "NO_RESULT"
                c.note = "WO-8e has not been run"
                continue
            c.status = "supplied"
            c.value = sb.get("n_surviving")
            c.grade = grade(c.value, TARGETS.get(c.cid))
            c.note = f"survivors: {', '.join(sb.get('surviving', []))}"
            continue

        if data is None:
            c.status, c.grade, c.note = "unsupplied", "NO_RESULT", "no summary.json found"
            continue
        c.status = "supplied"
        val, ci = None, None

        # ---- comparison claims --------------------------------------------
        if c.metric == "auroc_vs_comparator":
            rows = data.get("rows") or data.get("per_method") or []
            head = [r for r in rows if r.get("variant", "A00_headline") == "A00_headline"]
            pool = head or rows
            m = [r for r in pool if r.get("signal") == METHOD]
            k = [r for r in pool if r.get("signal") == c.comparator]
            val = m[0].get("auroc_score") if m else None
            c.comparator_value = k[0].get("auroc_score") if k else None
            c.value = val
            c.grade = grade_vs_comparator(val, c.comparator_value)
            if val is not None and c.comparator_value is not None:
                c.note = (f"{METHOD} {val:.3f} vs {c.comparator} "
                          f"{c.comparator_value:.3f}")
            continue

        # ---- lead claims, guarded ------------------------------------------
        if c.metric == "median_lead":
            g = lead_guard(root, c.experiment)
            hit = _row(data, METHOD)
            val = hit.get("median_lead")
            ci = (hit.get("lead_ci_lo"), hit.get("lead_ci_hi"))
            ci = ci if all(x is not None for x in ci) else None
            c.value = val
            if g.get("source") not in (None, "none") and not g.get("lead_reportable", True):
                c.grade = "NOT_MEASURABLE"
                c.note = "lead not reportable (" + _lead_note(g, hit.get("far")) + ")"
            else:
                c.grade = grade(val, TARGETS.get(c.cid), ci)
                c.note = _lead_note(g, hit.get("far"))
            continue

        if c.metric == "median_lag":
            ops = data.get("operating_points", {})
            v = (ops.get("recall") or ops.get("precision") or {}).get(METHOD, {})
            val, ci = v.get("median_lag"), (v.get("ci_lo"), v.get("ci_hi"))
            ci = ci if all(x is not None for x in ci) else None
            c.value = val
            audit = v.get("audit", {})
            reportable = v.get("reportable")
            if reportable is False:
                c.grade = "NOT_MEASURABLE"
                c.note = "paired set built with filters disabled"
            elif audit.get("bound_violated"):
                c.grade = "NOT_MEASURABLE"
                c.note = (f"n_paired {audit.get('n_paired')} exceeds the co-fire "
                          f"bound {audit.get('cofire_bound')}")
            else:
                c.grade = grade(val, TARGETS.get(c.cid), ci)
                c.note = (f"n_paired {audit.get('n_paired')}/"
                          f"{audit.get('cofire_bound')}, "
                          f"first on {v.get('frac_agent_first', float('nan')):.3f}")
            continue

        if c.metric == "auroc_score":
            hit = _row(data, METHOD)
            val = hit.get("auroc_score")
            ci = (hit.get("auroc_ci_lo"), hit.get("auroc_ci_hi"))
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
            hit = _row(data, "beta_minus", key="summaries")
            val = hit.get("recall")
            rc = hit.get("recall_ci")
            ci = tuple(rc) if rc and all(x is not None for x in rc) else None
            c.value = val
            c.grade = grade(val, TARGETS.get(c.cid), ci)
            continue

        elif c.metric == "beta_minus_lead":
            # C3 is graded on its lead. The discrimination is reported beside it
            # in the direction the orientation table declares, never by taking
            # max(a, 1-a), which would turn any channel into a discriminator.
            hit = _row(data, "beta_minus", key="summaries")
            disc = [r for r in (data.get("discrimination") or [])
                    if r.get("signal") == "beta_minus"]
            val = hit.get("median_lead")
            ci = (hit.get("lead_ci_lo"), hit.get("lead_ci_hi"))
            ci = ci if all(x is not None for x in ci) else None
            note = ""
            if disc and disc[0].get("auroc_score") is not None:
                # [FIXED] This used to apply max(a, 1-a), or rather a flip keyed
                # on the orientation table. That was a double flip: the panel
                # already builds each detector with `direction_for(signal)`, so
                # `auroc_score` arrives in the declared direction and flipping
                # it again inverts a correct number. It showed as beta_minus
                # reading 0.038 on a run that measured 0.962. The score is
                # reported as the run produced it; if the declaration changed
                # after the run, re-run rather than adjust the display.
                a = float(disc[0]["auroc_score"])
                higher = HIGHER_IS_ALARM.get("beta_minus", True)
                ev = MECHANISM_EVIDENCE.get("beta_minus", {})
                note = (f"AUROC {a:.3f} as scored, direction "
                        f"{'up' if higher else 'down'}")
                if ev:
                    note += (f"; declared by the calm-pool fit, slope "
                             f"{ev['calm_slope_vs_density']:+.3f}, sign "
                             f"{ev['sign_consistency']:.3f}")
            g = lead_guard(root, "E09" if "E09" in EXP_DIRS else c.experiment,
                           "beta_minus")
            c.value = val
            guards = _lead_note(g, hit.get("far"))
            if g.get("source") not in (None, "none") and not g.get("lead_reportable", True):
                c.grade = "NOT_MEASURABLE"
                c.note = ("lead not reportable (" + guards + ")"
                          + ("; " + note if note else ""))
            else:
                c.grade = grade(val, TARGETS.get(c.cid), ci)
                c.note = "; ".join(x for x in (guards, note) if x)
            continue

        elif c.metric == "gamma3_median":
            val = data.get("gamma3_median")
            frac = data.get("frac_negative")
            c.value = val
            c.grade = "MILD_WIN" if (val is not None and val < 0.0) else "NO_WIN"
            c.note = ("" if frac is None else
                      f"negative in {frac:.3f} of {data.get('n_seeds')} seeds")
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--round", default="")
    ap.add_argument("--no-write", action="store_true",
                    help="grade without appending to the scoreboard")
    args = ap.parse_args(argv)
    root = Path(args.results)

    claims = load_ledger()
    evaluate(root, claims)

    ok, fails = gate_passes(claims)
    print(f"{'claim':5s} {'nec':4s} {'exp':5s} {'grade':15s} {'value':>10s}  note")
    for c in claims:
        v = "n/a" if c.value is None else f"{float(c.value):.4g}"
        print(f"{c.cid:5s} {'yes' if c.necessary else 'no ':4s} {c.experiment:5s} "
              f"{c.grade:15s} {v:>10s}  {c.note}")
    if not args.no_write:
        write_scoreboard(claims, str(root / "scoreboard.jsonl"), args.round)
    print(f"\nGATE: {'PASS' if ok else 'FAIL'}"
          + ("" if ok else f"  (blocking: {', '.join(fails)})"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())


