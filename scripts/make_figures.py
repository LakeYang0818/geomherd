
#!/usr/bin/env python3
"""Rebuild every paper figure from `results/` in one pass.

One entry point, so no figure can be older than the numbers it draws. Each
builder is skipped with a printed reason when its input is missing, and the exit
code is non-zero when a figure the caller asked for could not be built, so this
is usable as a release check rather than only as a convenience.

    python scripts/make_figures.py                       # everything available
    python scripts/make_figures.py --only frontier lead  # a subset
    python scripts/make_figures.py --check               # also run the compliance audit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geomherd.figures import paper_figures as pf  # noqa: E402
from geomherd.figures import style as gfs  # noqa: E402

#: name -> (builder, required inputs relative to --results, optional inputs)
#: Placed widths are the LaTeX slot each figure occupies, used by the audit.
SPECS = {
    "frontier": {
        "fn": lambda r, o, **k: pf.fig_frontier(r / "wo6" / "frontier.csv", o),
        "needs": ["wo6/frontier.csv"],
        "placed_pt": 497.0,
        "claim": "coverage win at matched false-alarm budget against the price "
                 "family, and the loss against the free structural family",
    },
    "lead": {
        "fn": lambda r, o, **k: pf.fig_lead_is_event_time(
            r / "E12_agent_vs_price_lag" / "per_trajectory_recall.csv", o),
        "needs": ["E12_agent_vs_price_lag/per_trajectory_recall.csv"],
        "placed_pt": 497.0,
        "claim": "the conditional lead is a re-description of the event time",
    },
    "mechanism": {
        "fn": lambda r, o, **k: pf.fig_mechanism_reversal(
            r / "wo6" / "mechanism_orientation.csv", o),
        "needs": ["wo6/mechanism_orientation.csv"],
        "placed_pt": 497.0,
        "claim": "coordination dissolves bridge structure; three channels are "
                 "declared in the direction the calm-pool fit measured",
    },
    "incremental": {
        "fn": lambda r, o, **k: pf.fig_incremental(
            r / "wo8b" / "incremental_auroc.csv", o,
            null_csv=r / "wo8c" / "ladder_vs_null.csv",
            separation_csv=r / "wo8b" / "separation_ci.csv"),
        "needs": ["wo8b/incremental_auroc.csv"],
        "placed_pt": 497.0,
        "claim": "curvature adds a small out-of-fold increment over the free "
                 "family, above a calibrated null",
    },
    "refinement": {
        "fn": lambda r, o, **k: pf.fig_refinement(r / "wo8b", o),
        "needs": ["wo8b"],
        "placed_pt": 497.0,
        "claim": "conditional separation as the control strata refine",
    },
    "ablation": {
        "fn": lambda r, o, **k: pf.fig_ablation(
            r / "E06_ablations" / "ablations.csv", o),
        "needs": ["E06_ablations/ablations.csv"],
        "placed_pt": 497.0,
        "claim": "the control is unmoved on the variants that destroy the method",
    },
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", type=Path)
    ap.add_argument("--out", default="figures", type=Path)
    ap.add_argument("--only", nargs="*", default=None, choices=sorted(SPECS))
    ap.add_argument("--check", action="store_true",
                    help="run the camera-ready compliance audit on each png")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero when any requested figure is missing "
                         "its input or fails the audit")
    args = ap.parse_args(argv)

    gfs.use()
    names = args.only or sorted(SPECS)
    built, skipped, failed = {}, {}, {}

    for name in names:
        spec = SPECS[name]
        missing = [n for n in spec["needs"] if not (args.results / n).exists()]
        if missing:
            skipped[name] = f"missing input: {', '.join(missing)}"
            print(f"  skip  {name:<12} {skipped[name]}")
            continue
        stem = args.out / f"fig_{name}"
        try:
            res = spec["fn"](args.results, stem)
        except Exception as exc:  # a broken builder must not hide the others
            failed[name] = f"{type(exc).__name__}: {exc}"
            print(f"  FAIL  {name:<12} {failed[name]}")
            continue
        built[name] = res
        print(f"  ok    {name:<12} -> {res['pdf']}")
        if args.check:
            rep = gfs.check(res["png"], placed_width_pt=spec["placed_pt"])
            flag = "PASS" if rep["PASS"] else "FAIL"
            print(f"        audit {flag}  ppi={rep['effective_ppi']} "
                  f"text={rep['min_font_requested_pt'] or rep['smallest_text_pt_measured']}pt"
                  f"({rep['text_source']}) "
                  f"tones={rep['tone_levels_present']}@{rep['tone_ladder_spread']}")
            if not rep["PASS"]:
                failed.setdefault(name, "compliance audit failed")
            (Path(res["png"]).with_suffix("")
             .with_name(Path(res["png"]).stem + ".audit.json")
             ).write_text(json.dumps(rep, indent=2))

    manifest = {
        "results_dir": str(args.results),
        "built": {k: v["pdf"] for k, v in built.items()},
        "claims": {k: SPECS[k]["claim"] for k in built},
        "skipped": skipped,
        "failed": failed,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n{len(built)} built, {len(skipped)} skipped, {len(failed)} failed "
          f"-> {args.out / 'manifest.json'}")
    if args.strict and (skipped or failed):
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


