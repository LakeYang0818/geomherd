
"""WO-7 STEP 5, done as a ladder: A6 / A7 / A14 as a function of runway.

    python -m geomherd_ext.ladder --cache cache/traces \
        --point ea157f31545d3223:350 \
        --point ea157f31545d3223:150 \
        --point <new_hash>:150

A **point is a design, not a tranche**. Two designs share one tranche whenever
they differ only in `baseline_steps`, because `geometry_payload` covers the
substrate, the graph kernel and the curvature settings and deliberately not the
detector. So `hash:350` and `hash:150` are two runways for zero geometry, and
the ladder can start before any rebuild finishes.

**Why this module exists.** `wo7_gate --compare X X` passed the old
`len(compare) >= 2` check, wrote two byte-identical rows to
`across_runways.csv`, and printed "the paired advantage stays negative across
every runway tested" over a single runway of three snapshots, which is the
runway A13 had already disqualified. The guards below are the entire point:

* points are deduplicated on `(hash, baseline_steps)`;
* a reading needs at least two DISTINCT median detection windows;
* a reading is taken only over points that clear A13, because every
  pre-registered condition is a statement about an adequate design;
* the paired advantage is reported in steps AND snapshots, since -90 steps at
  stride 20 and -90 steps at stride 5 are not the same claim;
* if a pre-registration is supplied, the verdict is *quoted from it* and the
  gate says out loud whether the pre-registered design is among the points.

Read-only. Nothing here simulates, rebuilds, or writes to the cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import adapter, detect, frontier, mechanism, runway, select

PRIMARY_CANDIDATES = ("kappa_neg_mass", "kappa_neg_mean", "beta_minus",
                      "kappa_pos_frac", "kappa_pos_mass", "kappa_pos_mean",
                      "kappa_bar", "tau_sing", "neck_margin")


def _p(t: str) -> None:
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def _col(df, *names):
    """First column that exists, so a schema rename degrades to NaN not a crash."""
    for n in names:
        if n in getattr(df, "columns", []):
            return df[n]
    return pd.Series(dtype=float)


def parse_point(spec: str, default_baseline: int) -> tuple[str, int]:
    """`HASH` or `HASH:BASELINE_STEPS`."""
    h, _, b = str(spec).partition(":")
    h = h.strip()
    if not h:
        raise ValueError(f"empty hash in --point {spec!r}")
    return h, (int(b) if b.strip() else int(default_baseline))


def _clears_a13(row) -> bool:
    try:
        return bool(row["clears_a13"])
    except Exception:
        return bool(float(row["median_detection_window"]) >= runway.A13_MIN_WINDOW
                    and float(row["recall_ceiling"]) >= runway.A13_MIN_CEILING)


def _paired(sl, ours, cfg, budget, others) -> tuple[float, int]:
    """Median same-event advantage in steps over a comparator family."""
    others = [o for o in others if o in sl.scores]
    if not others:
        return float("nan"), 0
    pa = frontier.paired_at_budget(sl, ours, cfg, budget, others=others)
    if pa is None or not len(pa):
        return float("nan"), 0
    med = _col(pa, "median_advantage_steps", "median_advantage_steps_on_cofire")
    n = _col(pa, "n_paired", "n_cofire")
    med = med.dropna()
    return (float(med.median()) if len(med) else float("nan"),
            int(n.sum()) if len(n) else 0)


def _dominance(dom, paired_budget: float) -> dict:
    out = {"n_budgets": int(len(dom))}
    for fam in ("price", "struct", "flow"):
        c = f"beats_{fam}"
        out[f"beats_{fam}_n"] = int(dom[c].sum()) if c in dom.columns else 0
    at = dom.iloc[0:0]
    if "budget" in dom.columns and len(dom):
        at = dom[np.isclose(dom["budget"].astype(float), float(paired_budget))]
    if len(at):
        r = at.iloc[0]
        for k in ("ours_value", "best_price", "best_struct", "best_flow"):
            out[f"{k}_at_budget"] = float(r.get(k, np.nan))
        out["best_struct_signal"] = str(r.get("best_struct_signal", ""))
        out["struct_margin_at_budget"] = (out.get("best_struct_at_budget", np.nan)
                                          - out.get("ours_value_at_budget", np.nan))
    return out


def evaluate_point(cache: str, h: str, baseline_steps: int, theta: float,
                   budgets, paired_budget: float, orient: bool) -> dict:
    """One design: runway arithmetic, nested selection, dominance, paired test."""
    facts = runway.load_facts(cache, h)
    dp = runway.current_design(facts, baseline_steps, theta)
    row = runway.evaluate_design(facts, dp)

    sl = adapter.load_slate(cache, h, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, baseline_steps)
    cfg = detect.AlarmConfig(baseline_w=bw["baseline_w"])
    if orient:
        mechanism.apply_mechanism_orientation(sl, mechanism.mechanism_table(sl, cfg))

    ns = select.nested_selection(sl, cfg, PRIMARY_CANDIDATES)
    ours = ns.get("full_sample_winner", "kappa_pos_mean")
    ft = frontier.matched_far_frontier(sl, cfg, tuple(budgets))
    dom = select.dominance_by_family(ft, ours)

    price = [o for o in select.PRICE_CONTROLS if o in sl.scores]
    struct = [o for o in select.STRUCTURE_CONTROLS if o in sl.scores]
    med_all, n_all = _paired(sl, ours, cfg, paired_budget, price + struct)
    med_pr, n_pr = _paired(sl, ours, cfg, paired_budget, price)
    med_st, n_st = _paired(sl, ours, cfg, paired_budget, struct)

    stride = int(sl.snap_stride) or 1
    out = {
        "point": f"{h}:{baseline_steps}",
        "hash": h,
        "design": dp.label(),
        "n": int(sl.n),
        "stride": stride,
        "baseline_w": int(bw["baseline_w"]),
        "median_detection_window": float(row["median_detection_window"]),
        "median_detection_window_steps": float(row["median_detection_window_steps"]),
        "recall_ceiling": float(row["recall_ceiling"]),
        "n_eligible": int(row["n_eligible"]),
        "clears_a13": _clears_a13(row),
        "primary": ours,
        "nested_auroc": float(ns.get("nested_auroc", np.nan)),
        "density_auroc": float(ns.get("density_auroc", np.nan)),
        "selection_stability": float(ns.get("selection_stability", np.nan)),
        "paired_median_all_steps": med_all,
        "paired_median_all_snaps": med_all / stride if med_all == med_all else np.nan,
        "n_paired_all": n_all,
        "paired_median_price_steps": med_pr,
        "n_paired_price": n_pr,
        "paired_median_struct_steps": med_st,
        "n_paired_struct": n_st,
    }
    out["curvature_minus_density"] = out["nested_auroc"] - out["density_auroc"]
    out.update(_dominance(dom, paired_budget))
    out["beats_struct_all"] = bool(out.get("beats_struct_n", 0) == out.get("n_budgets", 0)
                                   and out.get("n_budgets", 0) > 0)
    out["beats_price_all"] = bool(out.get("beats_price_n", 0) == out.get("n_budgets", 0)
                                  and out.get("n_budgets", 0) > 0)
    return out


def _load_prereg(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"  no pre-registration at {p}; verdicts will be stated, not quoted.")
        return None
    return json.loads(p.read_text())


def _quote(doc: dict | None, key: str) -> str:
    if not doc:
        return "(no pre-registration supplied)"
    return doc.get("readings_declared_in_advance", {}).get(
        key, f"(pre-registration has no reading named {key!r})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--point", action="append", default=None,
                    metavar="HASH[:BASELINE_STEPS]",
                    help="repeatable; a design, not a tranche")
    ap.add_argument("--out", default="results/wo7")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS,
                    help="default for points that do not name one")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--budgets", type=float, nargs="*",
                    default=[0.05, 0.10, 0.20, 0.25])
    ap.add_argument("--paired-budget", type=float, default=0.25)
    ap.add_argument("--apply-mechanism-orientation", action="store_true")
    ap.add_argument("--preregistration", default="results/wo7/preregistration.json")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = adapter.list_hashes(a.cache)

    # ------------------------------------------------------------ 1. the points
    _p("STEP 1  the points on the ladder")
    if not a.point:
        print("  no --point given. A ladder needs at least two designs, e.g.\n"
              "    --point <hash>:350 --point <hash>:150")
        return 2

    seen, pts = set(), []
    for spec in a.point:
        h, b = parse_point(spec, a.baseline_steps)
        key = (h, b)
        if key in seen:
            print(f"  duplicate point {h}:{b} dropped. A design compared with "
                  "itself is not a ladder, and the old gate read a verdict off "
                  "exactly that.")
            continue
        if h not in counts:
            print(f"  {h}: not in {a.cache}, skipped")
            continue
        seen.add(key)
        pts.append((h, b))
    if len(pts) < 2:
        print(f"\n  {len(pts)} distinct point(s). STOPPING before any verdict: "
              "a runway reading requires at least two designs with different "
              "runways. Nothing here is a failure of the instrument; it is a "
              "missing experiment.")
        return 3
    for h, b in pts:
        print(f"  {h}  baseline_steps={b}")

    # --------------------------------------------------------- 2. the ladder
    _p("STEP 2  A6 / A7 / A14 as a function of runway")
    rows = [evaluate_point(a.cache, h, b, a.theta, a.budgets, a.paired_budget,
                           a.apply_mechanism_orientation) for h, b in pts]
    df = pd.DataFrame(rows).sort_values("median_detection_window").reset_index(drop=True)

    show = ["design", "n", "stride", "baseline_w", "median_detection_window",
            "median_detection_window_steps", "recall_ceiling", "clears_a13",
            "primary", "nested_auroc", "density_auroc", "curvature_minus_density",
            "beats_price_n", "beats_struct_n", "n_budgets",
            "paired_median_all_steps", "paired_median_all_snaps", "n_paired_all"]
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(df[[c for c in show if c in df.columns]].to_string(index=False))
    df.to_csv(out / "ladder.csv", index=False)

    if a.apply_mechanism_orientation:
        print("\n  mechanism orientation APPLIED to every point (disclosed change). "
              "Grading one runway with it and another without would not be a "
              "comparison.")
    else:
        print("\n  WARNING: orientation NOT applied. Six channels were re-declared "
              "in WO-5; without --apply-mechanism-orientation three of them are "
              "scored backwards and this table is not comparable to WO-6.")

    # ------------------------------------------------------- 3. the guards
    _p("STEP 3  is this ladder allowed to answer the question?")
    n_windows = int(df["median_detection_window"].nunique())
    adequate = df[df["clears_a13"]]
    print(f"  points                       : {len(df)}")
    print(f"  distinct detection windows   : {n_windows}")
    print(f"  points clearing A13          : {len(adequate)} "
          f"(window >= {runway.A13_MIN_WINDOW} snapshots AND "
          f"ceiling >= {runway.A13_MIN_CEILING})")

    doc = _load_prereg(a.preregistration)
    prereg_design = None
    if doc:
        d = doc.get("design", {})
        prereg_design = runway.DesignPoint(
            int(d["window"]), int(d["snap_every"]),
            int(d["baseline_steps"]), float(d["theta_event"])).label()
        present = prereg_design in set(df["design"])
        print(f"  pre-registered design        : {prereg_design} "
              f"{'PRESENT' if present else 'NOT BUILT YET'}")
        if not present:
            print("  DISCLOSURE: the reading below is taken off designs other "
                  "than the pre-registered one. That is legitimate as a "
                  "sensitivity point and must be reported as one. It does not "
                  "retire the pre-registered run.")

    verdict: dict = {"n_points": len(df), "n_distinct_windows": n_windows,
                     "n_clearing_a13": int(len(adequate)),
                     "preregistered_design": prereg_design}

    if n_windows < 2:
        print("\n  DEGENERATE LADDER: every point has the same runway. No "
              "pre-registered reading is taken.")
        verdict["reading"] = "none: degenerate ladder"
    elif adequate.empty:
        print("\n  NO ADEQUATE POINT: nothing on this ladder clears A13, so A13 "
              "still gates A6, A8 and A14. No pre-registered reading is taken.")
        verdict["reading"] = "none: no point clears A13"
    else:
        _p("STEP 4  the reading, as declared in advance")
        adq = adequate.sort_values("median_detection_window")
        neg = adq["paired_median_all_steps"] < 0
        longest = adq.iloc[-1]

        if bool(neg.all()):
            key = "paired_advantage_stays_negative"
        elif bool(longest["paired_median_all_steps"] >= 0):
            key = "paired_advantage_turns_positive"
        else:
            key = "paired_advantage_mixed"
        print(f"  L2 / A6, over {len(adq)} adequate point(s):")
        print(f"    {key}")
        print(f"    {_quote(doc, key)}")
        verdict["l2_reading"] = key

        beats = adq["beats_struct_all"]
        key14 = ("curvature_beats_free_structure_statistics" if bool(beats.all())
                 else "curvature_still_loses_to_free_structure_statistics")
        worst = adq["beats_struct_n"].min()
        print(f"\n  A14, over {len(adq)} adequate point(s) "
              f"(best case {int(adq['beats_struct_n'].max())} of "
              f"{int(adq['n_budgets'].max())} budgets, worst case {int(worst)}):")
        print(f"    {key14}")
        print(f"    {_quote(doc, key14)}")
        verdict["a14_reading"] = key14

        d_auroc = adq["curvature_minus_density"]
        print(f"\n  A7 sanity, nested minus density over the same points: "
              f"{', '.join(f'{v:+.4f}' for v in d_auroc)}")
        if bool((d_auroc <= 0).any()):
            print("    At least one adequate design has curvature at or below "
                  "density on discrimination too. A7 and A14 are then failing "
                  "together, which is one finding and not two.")
        verdict["curvature_minus_density"] = [float(v) for v in d_auroc]
        verdict["reading"] = key

    (out / "ladder_verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
    print(f"\n  wrote {out}/ladder.csv and {out}/ladder_verdict.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


