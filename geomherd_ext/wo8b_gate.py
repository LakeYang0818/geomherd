
"""WO-8b -- do the two conditional channels survive the whole free family?

    python -m geomherd_ext.wo8b_gate --cache cache/traces --hash ea157f31545d3223 \
        --baseline-steps 150 --bootstrap 300 --out results/wo8b

WO-8 conditioned on **density alone** and found `kappa_neg_mass` and
`kappa_neg_mean` clearing the pre-registered chance band -- by 0.0021 and 0.0026.
Three things follow, and this gate is all three:

**1. The control family has two degrees of freedom, not one and not five.**
The WO-8 collinearity matrix put the four component statistics at |rho| = 1.000
with each other and 0.38 to 0.51 against density. The scalar effective rank
returned 1.542 against a 1.5 cutoff and printed "genuinely distinct statistics",
which is a threshold accident, not a reading. `collinear_blocks` reports the
block structure the scalar rounds away.

**2. Conditioning on density is therefore not conditioning on the family.**
A channel can separate the label at matched density and still be nothing more
than the component statistic. On synthetic data built exactly that way, the
density-only test returns separation 0.399 -- indistinguishable from a real
increment -- while the full-family test correctly returns nothing.

**3. A point estimate 0.002 past a band is not a result until it has an interval.**

Two statistics, read together, because neither is sufficient alone:

* the **refinement curve** given density is sensitive but conditions on one
  control;
* the **out-of-fold incremental AUROC** over the full family conditions
  correctly but is ceiling-limited: when the controls already reach 0.97 a real
  increment can only be small, so it is read through its fold-level t rather
  than its magnitude.

A channel is CONDITIONAL here only if it clears both. Validated on four
synthetic worlds with known answers, including the one designed to fool the
density-only test.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import adapter, detect, exchangeability as ex, select

GEOMETRY_CHANNELS = ("kappa_bar", "kappa_pos_mean", "kappa_pos_mass",
                     "kappa_pos_frac", "kappa_neg_mean", "kappa_neg_mass",
                     "beta_minus", "tau_sing", "neck_margin")

#: Extended ladder. WO-8's own verdict rule prescribes extending it for any
#: channel returned UNDETERMINED ("still shrinking under refinement"), so this
#: is the rule being followed, not a bin count chosen after seeing a result.
#: It is extended for EVERY channel, not only the three, for the same reason.
EXTENDED_BINS = (4, 8, 16, 32, 64, 128, 256, 512)

#: A real increment is small when the controls already sit near 0.97, so the
#: fold-level t carries the decision. 3.0 on synthetic data separated a genuine
#: increment (t = 5.7) from one fully explained by the controls (t = 0.3).
MIN_DELTA_T = 3.0

READINGS = {
    "survives_full_family":
        "The channel adds out-of-fold discrimination over EVERY free statistic of "
        "the graph, not just over density. This is A14 in its correct form: a "
        "decomposition claim. Report the channel, the increment, its interval, "
        "and the fact that the increment is small because the controls are "
        "already near ceiling.",
    "explained_by_the_component_statistic":
        "The channel separates the label at matched density but adds nothing over "
        "the family. It is the component statistic in different units. C3 stands "
        "in full: density plus component structure is sufficient, and the "
        "curvature result in WO-8 was conditioning on too little.",
    "separation_interval_crosses_the_band":
        "The point estimate cleared the pre-registered band by less than the "
        "width of its own interval. Report it as on the threshold, never as a "
        "positive, and let the full-family test carry the verdict.",
    "separation_interval_clears_the_band":
        "The conditional separation given density is bounded away from the band. "
        "Whatever the full-family test says, the density-only statement is solid.",
}

NOT_PERMITTED = [
    "reading the incremental AUROC's magnitude without its fold-level t "
    "(the controls are near ceiling, so a real increment is necessarily small)",
    "declaring a channel CONDITIONAL on the density-only test alone once the "
    "family is known to have more than one degree of freedom",
    "dropping controls from the family to make an increment larger",
    "extending the bin ladder for some channels and not others",
]


def _p(t: str) -> None:
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default="ea157f31545d3223")
    ap.add_argument("--out", default="results/wo8b")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS)
    ap.add_argument("--control", default="density")
    ap.add_argument("--label", default="event", choices=["event", "parameter"])
    ap.add_argument("--bins", type=int, nargs="*", default=list(EXTENDED_BINS))
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=300,
                    help="trajectory bootstrap replicates for the separation CI; 0 to skip")
    ap.add_argument("--block-threshold", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    board: dict = {"config": vars(a)}

    sl = adapter.load_slate(a.cache, a.hash, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps)
    cfg = detect.AlarmConfig(baseline_w=bw["baseline_w"])
    y = sl.label(a.label).astype(int)
    D = sl.raw[a.control]
    mask = ex.pre_event_mask(sl.tau_star, D.shape[1], bw["baseline_w"])
    board["tranche"] = {"hash": a.hash, "n": sl.n, "stride": sl.snap_stride,
                        "baseline_w": bw["baseline_w"],
                        "pre_event_points": int(mask.sum())}

    # ------------------------------------------------- 1. what the family is
    _p("STEP 1  how many statistics is the free family, really?")
    coll = ex.control_collinearity(sl, families=("struct",), upto=bw["baseline_w"])
    M = coll["matrix"]
    blocks = ex.collinear_blocks(M, a.block_threshold) if len(M) else []
    print(f"tranche {a.hash}: {sl.n} traces, baseline_w {bw['baseline_w']}, "
          f"{int(mask.sum())} pre-event snapshots")
    print(f"\n  scalar effective rank : {coll['effective_rank']:.3f}")
    print(f"  collinear blocks at |rho| >= {a.block_threshold}:")
    for b in blocks:
        print(f"    {'  ==  '.join(b)}")
    print(f"\n  -> the family has {len(blocks)} degree(s) of freedom, not "
          f"{coll['n_live']}.")
    if len(blocks) > 1:
        print("  Conditioning on density alone therefore does NOT condition on the "
              "family, which is what WO-8 did and what STEP 4 corrects.")
    reps = [b[0] for b in blocks]
    controls = [sl.raw[r] for r in reps if r in sl.raw]
    print(f"  representatives used as the control family: {reps}")
    board["collinear_blocks"] = blocks
    board["family_dof"] = len(blocks)
    board["control_representatives"] = reps

    # -------------------------------------------- 2. the extended bin ladder
    _p("STEP 2  the refinement ladder, extended as the WO-8 rule prescribes")
    chans = [c for c in GEOMETRY_CHANNELS if c in sl.raw]
    rows = []
    curves = {}
    for c in chans:
        K = sl.raw[c]
        if not np.isfinite(K).any() or float(np.nanstd(K)) < 1e-15:
            continue
        cur = ex.refinement_curve(K, y, D, mask, tuple(a.bins))
        curves[c] = cur
        v = ex.curve_verdict(cur)
        thin = cur[cur["n_strata"] == 0]
        rows.append({"channel": c, "direction": v["direction"],
                     "sep_128": float(abs(cur["auroc"].iloc[5] - 0.5))
                     if len(cur) > 5 and np.isfinite(cur["auroc"].iloc[5]) else np.nan,
                     "sep_finest": v["separation"], "finest_bins": v["finest_bins"],
                     "slope": v["slope"], "verdict": v["verdict"],
                     "n_strata_finest": int(cur["n_strata"].iloc[-1]),
                     "unusable_settings": int(len(thin))})
    lad = pd.DataFrame(rows).sort_values("sep_finest", ascending=False)
    with pd.option_context("display.width", 220):
        print(lad.round(4).to_string(index=False))
    lad.to_csv(out / "extended_ladder.csv", index=False)
    for c, cur in curves.items():
        cur.assign(channel=c).to_csv(out / f"curve_{c}.csv", index=False)
    print(f"\n  bins {tuple(a.bins)}. Watch n_strata_finest: once strata thin below "
          f"the minimum the ladder has run out, and the last usable rung is the answer.")
    board["ladder"] = lad.to_dict(orient="records")

    # ------------------------------- 3. interval on the density-only statistic
    _p("STEP 3  an interval on the separation, at last")
    boot_rows = []
    if a.bootstrap:
        nb = int(lad["finest_bins"].max()) if len(lad) else 128
        for c in chans:
            if c not in curves:
                continue
            r = ex.bootstrap_separation(sl.raw[c], y, D, nb, mask,
                                        n_boot=a.bootstrap, seed=a.seed)
            band = ex.CHANCE_BAND - 0.5
            r.update({"channel": c, "bins": nb,
                      "clears_band": bool(np.isfinite(r["lo"]) and r["lo"] > band)})
            boot_rows.append(r)
        bt = pd.DataFrame(boot_rows)[["channel", "bins", "separation", "lo",
                                      "median", "hi", "clears_band"]]
        bt = bt.sort_values("separation", ascending=False)
        print(f"  trajectory bootstrap, {a.bootstrap} replicates, 95% interval on "
              f"|AUROC - 0.5| at {nb} bins")
        print(f"  the pre-registered band is {ex.CHANCE_BAND - 0.5:.3f}\n")
        print(bt.round(4).to_string(index=False))
        bt.to_csv(out / "separation_ci.csv", index=False)
        board["separation_ci"] = bt.to_dict(orient="records")
    else:
        bt = pd.DataFrame()
        print("  skipped (--bootstrap 0)")

    # ------------------------------------- 4. the full-family incremental test
    _p("STEP 4  does the channel add over the WHOLE free family?")
    if len(controls) < 1:
        print("  no controls available")
        return 2
    inc_rows = []
    for c in chans:
        if c not in curves:
            continue
        r = ex.incremental_auroc(sl.raw[c], y, controls, mask,
                                 n_folds=a.n_folds, seed=a.seed)
        inc_rows.append({"channel": c,
                         "auroc_family": r["auroc_controls"],
                         "auroc_family_plus": r["auroc_with_channel"],
                         "delta": r["delta_auroc"],
                         "delta_t": r["delta_t"],
                         "sign_consistency": r["delta_fold_sign_consistency"],
                         "n_folds": r["n_folds_used"]})
    inc = pd.DataFrame(inc_rows).sort_values("delta_t", ascending=False)
    inc["adds"] = (inc["delta"] > 0) & (inc["delta_t"] > MIN_DELTA_T)
    with pd.option_context("display.width", 220):
        print(inc.round(4).to_string(index=False))
    inc.to_csv(out / "incremental_auroc.csv", index=False)
    print(f"\n  controls: {reps}. Folds are blocked by trajectory. The increment "
          f"is small by construction when the family already reaches "
          f"{inc['auroc_family'].iloc[0]:.3f}, so the decision is the fold-level "
          f"t against {MIN_DELTA_T}, not the magnitude.")
    board["incremental"] = inc.to_dict(orient="records")

    # ------------------------------------------------------- 5. the reading
    _p("STEP 5  the reading, declared in advance")
    pre = out / "preregistration.json"
    if pre.exists():
        doc = json.loads(pre.read_text())
        print(f"  reading the pre-registration written at {doc.get('written_utc')}")
    else:
        doc = {"written_utc": datetime.now(timezone.utc).isoformat(),
               "readings_declared_in_advance": READINGS,
               "not_permitted": NOT_PERMITTED,
               "bins": list(a.bins), "min_delta_t": MIN_DELTA_T,
               "chance_band": ex.CHANCE_BAND, "controls": reps}
        pre.write_text(json.dumps(doc, indent=2))
        print(f"  wrote {pre}")
    R = doc["readings_declared_in_advance"]

    survivors = sorted(inc.loc[inc["adds"], "channel"]) if len(inc) else []
    k1 = "survives_full_family" if survivors else "explained_by_the_component_statistic"
    print(f"\n  FULL FAMILY: {k1}")
    print(f"     {R[k1]}")
    if survivors:
        print(f"     channels: {survivors}")

    if len(bt):
        prev = ["kappa_neg_mass", "kappa_neg_mean"]
        sub = bt[bt["channel"].isin(prev)]
        crossing = sub.loc[~sub["clears_band"], "channel"].tolist()
        k2 = ("separation_interval_crosses_the_band" if crossing
              else "separation_interval_clears_the_band")
        print(f"\n  DENSITY-ONLY INTERVAL: {k2}")
        print(f"     {R[k2]}")
        if crossing:
            print(f"     on the threshold: {crossing}")
        board["reading_interval"] = k2
    board["reading_full_family"] = k1
    board["survivors"] = survivors

    print("\n  not permitted:")
    for n in doc.get("not_permitted", []):
        print(f"    - {n}")

    (out / "scoreboard.json").write_text(json.dumps(board, indent=2, default=str))
    print(f"\n  wrote {out}/ (extended_ladder, curve_*, separation_ci, "
          "incremental_auroc, preregistration, scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


