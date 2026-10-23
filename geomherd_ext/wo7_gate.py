
"""WO-7 -- the runway sweep. A13.

    python -m geomherd_ext.wo7_gate --cache cache/traces --out results/wo7
    python -m geomherd_ext.wo7_gate --cache cache/traces --thetas 0.5 0.6 0.7
    python -m geomherd_ext.wo7_gate --cache cache/traces --compare ea157f31545d3223 <new>

Read-only, and cheap: the whole grid is arithmetic on order parameters that are
already cached, so hundreds of designs cost about a second. Only the two or three
that clear A13 need geometry, and each is roughly seven minutes.

**Step 1 is a self-check, not decoration.** The grid recomputes tau* from the
step-space event time and the snapshot formula. Evaluated at the design the cache
was actually built under it must reproduce WO-6's measured numbers -- median
detection window 3 snapshots, recall ceiling 0.573. If it does not, the grid
arithmetic is wrong and every candidate below it is wrong in the same way, so the
gate stops rather than recommending a design from broken arithmetic.

**Step 4 writes the reading down before the runs.** The current paired result is
negative, and it may be an artifact of a three-snapshot runway. If the rebuilt
design turns it positive, that is a design correction discovered this way -- not
a lead that was always there. Declaring both readings in advance is what makes
the difference checkable afterwards.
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


def _p(t):
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def _runway_of_tranche(cache, h, baseline_steps, theta):
    facts = runway.load_facts(cache, h)
    dp = runway.current_design(facts, baseline_steps, theta)
    return facts, dp, runway.evaluate_design(facts, dp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default=None)
    ap.add_argument("--out", default="results/wo7")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS)
    ap.add_argument("--theta", type=float, default=0.5,
                    help="the theta the cache was built under, for the self-check")
    ap.add_argument("--windows", type=int, nargs="*", default=[25, 50, 100])
    ap.add_argument("--snap-everys", type=int, nargs="*", default=[5, 10, 20])
    ap.add_argument("--baselines", type=int, nargs="*", default=[150, 250, 350])
    ap.add_argument("--thetas", type=float, nargs="*", default=[0.5],
                    help="a SWEEP to publish, never a knob to turn once")
    ap.add_argument("--top", type=int, default=3, help="designs to emit configs for")
    ap.add_argument("--compare", nargs="*", default=None,
                    help="two or more DISTINCT wo4.1 tranches: A6/A7/A14 vs "
                         "runway. For a ladder that also varies baseline_steps "
                         "within one tranche, use geomherd_ext.ladder instead")
    ap.add_argument("--apply-mechanism-orientation", action="store_true")
    ap.add_argument("--paired-budget", type=float, default=0.25)
    ap.add_argument("--config-path",
                    default="experiments/E01_lead_time_cws/config.yaml")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    board: dict = {"config": vars(a)}

    # --------------------------------------------------------- 1. self-check
    _p("STEP 1  does the grid reproduce the design the cache was built under?")
    counts = adapter.list_hashes(a.cache)
    if not counts:
        print("no tranche under " + a.cache)
        return 2
    if a.hash:
        h = a.hash
    else:
        # Two tranches can tie on trace count while one of them predates the
        # signals the study is about: the WO-4 run had 943b3ec (pre-wo4, 16
        # signals) and ea157f3 (wo4.1, 33 signals) both at 800, and max() broke
        # the tie in sorted() order, so STEP 1 silently read the stale one.
        h = adapter.select_tranche(a.cache, verbose=True)
    facts, dp_now, row_now = _runway_of_tranche(a.cache, h, a.baseline_steps, a.theta)
    print(f"tranche {h}: {facts.n} traces, horizon {facts.horizon} steps, "
          f"built at window={facts.source_window} snap_every={facts.source_snap_every}")
    print(f"\ncurrent design {dp_now.label()}")
    for k in ("dead_time_steps", "n_snapshots", "baseline_w", "n_eligible",
              "tau_star_median_snap", "n_before_baseline", "recall_ceiling",
              "median_detection_window", "median_detection_window_steps"):
        print(f"  {k:32s} {row_now[k]}")
    board["current_design"] = row_now

    ok = True
    try:
        sl = adapter.load_slate(a.cache, h, strict_length=False)
        bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps)
        meas = select.tau_star_timing(sl, bw["baseline_w"])
        d_win = abs(meas["median_detection_window_snapshots"]
                    - row_now["median_detection_window"])
        d_ceil = abs(meas["reachable_fraction"] - row_now["recall_ceiling"])
        print(f"\n  measured from the Slate : window "
              f"{meas['median_detection_window_snapshots']:.1f}, ceiling "
              f"{meas['reachable_fraction']:.3f}")
        print(f"  predicted by the grid   : window "
              f"{row_now['median_detection_window']:.1f}, ceiling "
              f"{row_now['recall_ceiling']:.3f}")
        ok = bool(d_win <= 1.0 and d_ceil <= 0.02)
        print(f"  agreement: {'OK' if ok else 'MISMATCH'} "
              f"(window {d_win:.2f}, ceiling {d_ceil:.4f})")
    except Exception as exc:
        ok = False
        print(f"  self-check could not run: {type(exc).__name__}: {exc}")
    board["self_check_passed"] = ok
    if not ok:
        print("\n  STOPPING. The grid does not reproduce the design it was built "
              "from, so every candidate below would be wrong in the same way. "
              "Fix the projection before reading a recommendation from it.")
        json.dump(board, open(out / "scoreboard.json", "w"), indent=2, default=str)
        return 3

    # ---------------------------------------------------------- 2. the scan
    _p("STEP 2  the design grid")
    df = runway.scan(facts, tuple(a.windows), tuple(a.snap_everys),
                     tuple(a.baselines), tuple(a.thetas))
    show = ["design", "dead_time_steps", "n_snapshots", "baseline_w",
            "n_eligible", "tau_star_median_snap", "recall_ceiling",
            "median_detection_window", "median_detection_window_steps",
            "clears_a13"]
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(df[show].to_string(index=False))
    df.to_csv(out / "runway_grid.csv", index=False)
    board["n_designs"] = int(len(df))
    board["n_clearing"] = int(df["clears_a13"].sum()) if len(df) else 0
    print(f"\n  {board['n_clearing']} of {len(df)} designs clear A13 "
          f"(median window >= {runway.A13_MIN_WINDOW} snapshots AND "
          f"recall ceiling >= {runway.A13_MIN_CEILING})")

    if len(a.thetas) > 1:
        piv = df.groupby("theta_event").agg(
            n_eligible=("n_eligible", "max"),
            best_window=("median_detection_window", "max"),
            best_ceiling=("recall_ceiling", "max")).reset_index()
        print("\n  theta sweep -- BOTH movements, together:")
        print(piv.to_string(index=False))
        print("  A higher theta buys runway by redefining the event: later, "
              "easier to see coming, less useful as early warning, and fewer "
              "trajectories eligible. Publish the curve; do not pick a point.")
        piv.to_csv(out / "theta_sweep.csv", index=False)
        board["theta_sweep"] = piv.to_dict(orient="records")

    if not board["n_clearing"]:
        print("\n  NOTHING CLEARS A13 on this grid. Widen it "
              "(--windows 10 25 --baselines 100 150) or accept that this "
              "substrate reaches its transition too fast to support an "
              "anticipation claim at all -- which is itself a reportable "
              "property of CWS, not a failure of the instrument.")

    # ------------------------------------------------------ 3. what to build
    _p("STEP 3  the designs worth spending geometry on")
    top = df[df["clears_a13"]].head(a.top) if board["n_clearing"] else df.head(a.top)
    cmds = []
    for i, r in top.iterrows():
        dp = runway.DesignPoint(int(r["window"]), int(r["snap_every"]),
                                int(r["baseline_steps"]), float(r["theta_event"]))
        tag = f"design_{i + 1}_{dp.label().replace('/', '_')}"
        (out / f"{tag}.yaml").write_text(runway.config_patch(dp))
        print(f"\n--- {dp.label()}  "
              f"(window {r['median_detection_window']:.0f} snapshots, "
              f"ceiling {r['recall_ceiling']:.3f}, "
              f"{int(r['n_eligible'])} eligible) ---")
        print(runway.config_patch(dp))
        # Three things the first version of this emitter got wrong, each of
        # which corrupts the comparison silently rather than failing:
        # no --hash (after a rebuild two tranches tie on 33 signals and 800
        # traces), no --apply-mechanism-orientation (the WO-5 re-declaration
        # would be dropped and three channels would run backwards against a
        # runway that was graded with it), and no --out on rebuild_cli (which
        # defaults to results/wo4 and overwrites the WO-4 plan).
        cmds.append(
            f"# {dp.label()}\n"
            f"mkdir -p results/wo7/{tag}\n"
            f"cp {a.config_path} {a.config_path}.bak\n"
            f"python scripts/apply_design.py {out}/{tag}.yaml "
            f"--config {a.config_path}\n"
            f"# dry run first: it prints the tranche this config will write to\n"
            f"NEW=$(python -m geomherd_ext.rebuild_cli --config {a.config_path} "
            f"--seeds 160 --out results/wo7/{tag} "
            f"| sed -n 's#.*target tranche *: *{a.cache}/\\([0-9a-f]\\{{6,\\}}\\)/.*#\\1#p' "
            f"| head -1)\n"
            f"python -m geomherd_ext.rebuild_cli --config {a.config_path} "
            f"--seeds 160 --run --workers 8 --out results/wo7/{tag}\n"
            f"python -m geomherd_ext.wo6_gate --cache {a.cache} --hash \"$NEW\" "
            f"--baseline-steps {dp.baseline_steps} "
            f"--apply-mechanism-orientation --out results/wo7/{tag}\n"
            f"cp {a.config_path}.bak {a.config_path}\n")
    (out / "rebuild_commands.sh").write_text("\n".join(cmds))
    print(f"  wrote {out}/rebuild_commands.sh and one .yaml per design")
    print("  Each rebuild writes a NEW content hash and leaves every existing "
          "tranche untouched, so the comparison across runways is free.")

    # ------------------------------------------------------ 4. preregistration
    _p("STEP 4  the reading, declared before the runs")
    if len(top):
        r = top.iloc[0]
        dp = runway.DesignPoint(int(r["window"]), int(r["snap_every"]),
                                int(r["baseline_steps"]), float(r["theta_event"]))
        pre = runway.write_preregistration(
            out / "preregistration.json", dp, r.to_dict(),
            primary="selected by nested selection in wo6_gate STEP 2",
            comparators=list(select.PRICE_CONTROLS + select.STRUCTURE_CONTROLS))
        doc = json.loads(Path(pre).read_text())
        for k, v in doc["readings_declared_in_advance"].items():
            print(f"  IF {k}:\n     {v}")
        print("\n  not permitted:")
        for n in doc["not_permitted"]:
            print(f"    - {n}")
        print(f"\n  wrote {pre}")
        board["preregistration"] = str(pre)

    # ------------------------------------------------------- 5. across runways
    if a.compare:
        seen, uniq = set(), []
        for hh in a.compare:
            if hh in seen:
                continue
            seen.add(hh)
            uniq.append(hh)
        if len(uniq) < len(a.compare):
            print(f"\n  --compare listed {len(a.compare)} hashes, {len(uniq)} "
                  "distinct. Duplicates dropped: a tranche compared with itself "
                  "is not a runway ladder, and the old code read a verdict off "
                  "exactly that.")
        a.compare = uniq
    if a.compare and len(a.compare) >= 2:
        _p("STEP 5  A6 / A7 / A14 as a function of runway")
        rows = []
        for hh in a.compare:
            if hh not in counts:
                print(f"  {hh}: not in the cache, skipped")
                continue
            f2, dp2, r2 = _runway_of_tranche(a.cache, hh, a.baseline_steps, a.theta)
            s2 = adapter.load_slate(a.cache, hh, strict_length=False)
            bw2 = detect.resolve_baseline_w(s2.horizon, s2.snap_stride,
                                            a.baseline_steps)
            cfg2 = detect.AlarmConfig(baseline_w=bw2["baseline_w"])
            if a.apply_mechanism_orientation:
                mechanism.apply_mechanism_orientation(
                    s2, mechanism.mechanism_table(s2, cfg2))
            ns = select.nested_selection(s2, cfg2, PRIMARY_CANDIDATES)
            ours = ns.get("full_sample_winner", "kappa_pos_mean")
            ft = frontier.matched_far_frontier(s2, cfg2, (a.paired_budget,))
            dom = select.dominance_by_family(ft, ours)
            pa = frontier.paired_at_budget(
                s2, ours, cfg2, a.paired_budget,
                others=[o for o in select.PRICE_CONTROLS if o in s2.scores])
            med = float(pa["median_advantage_steps"].median()) if len(pa) else np.nan
            nn = int(pa["n_paired"].sum()) if len(pa) else 0
            rows.append({
                "hash": hh, "n": s2.n, "stride": s2.snap_stride,
                "median_detection_window": r2["median_detection_window"],
                "recall_ceiling": r2["recall_ceiling"],
                "primary": ours,
                "nested_auroc": ns.get("nested_auroc", np.nan),
                "density_auroc": ns.get("density_auroc", np.nan),
                "beats_price": bool(dom["beats_price"].all()) if len(dom) else None,
                "beats_struct": bool(dom["beats_struct"].all()) if len(dom) else None,
                "median_paired_advantage_steps": med,
                "total_n_paired": nn,
            })
        cmp_df = pd.DataFrame(rows).sort_values("median_detection_window")
        with pd.option_context("display.width", 250):
            print(cmp_df.to_string(index=False))
        cmp_df.to_csv(out / "across_runways.csv", index=False)
        board["across_runways"] = rows
        # Every pre-registered condition is a statement about an ADEQUATE
        # design. A 3-snapshot runway cannot adjudicate any of them, which is
        # the entire reason WO-7 exists, so the verdict is read over the rows
        # that clear A13 and over nothing else.
        cmp_df["clears_a13"] = (
            (cmp_df["median_detection_window"] >= runway.A13_MIN_WINDOW)
            & (cmp_df["recall_ceiling"] >= runway.A13_MIN_CEILING))
        adq = cmp_df[cmp_df["clears_a13"]]
        n_windows = int(cmp_df["median_detection_window"].nunique())
        print(f"\n  {len(adq)} of {len(cmp_df)} runways clear A13; "
              f"{n_windows} distinct detection windows")
        if len(cmp_df) < 2 or n_windows < 2:
            print("  DEGENERATE LADDER: fewer than two distinct runways. No "
                  "pre-registered reading is taken. This is a missing "
                  "experiment, not a result.")
        elif adq.empty:
            print("  NO ADEQUATE POINT: nothing compared clears A13, so A13 "
                  "still gates A6, A8 and A14. No reading is taken.")
        else:
            neg = adq["median_paired_advantage_steps"] < 0
            if neg.all():
                print("\n  The paired advantage stays negative across every "
                      "adequate runway tested. Per the pre-registration: L2 is "
                      "dead, 'before' comes out of the abstract, and the claim "
                      "is coverage at matched FAR.")
            elif neg.iloc[0] and not neg.iloc[-1]:
                print("\n  The paired advantage turns positive as runway grows. "
                      "Per the pre-registration: report the lead AND report that "
                      "the earlier negative was a design artifact, with the "
                      "3-snapshot configuration shown alongside.")
            if "beats_struct" in adq and not adq["beats_struct"].any():
                print("  A14 fails at every ADEQUATE runway tested, so it is not "
                      "a runway artifact. Next question is whether there is any "
                      "geometry in this graph to find at all: "
                      "python -m geomherd_ext.wo8_gate")

    json.dump(board, open(out / "scoreboard.json", "w"), indent=2, default=str)
    print(f"\n  wrote {out}/ (runway_grid, theta_sweep, design_*.yaml, "
          "rebuild_commands.sh, preregistration, across_runways, scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


