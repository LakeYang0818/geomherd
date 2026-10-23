
"""WO-8d -- the pre-event mask is a collider, and it was mine.

    python -m geomherd_ext.wo8d_gate --cache cache/traces --hash ea157f31545d3223 \
        --baseline-steps 150 --out results/wo8d

WO-8c cleared two threats to the WO-8b positive: the ladder's tail is outside a
calibrated null, and the increment survives a flexible control basis. Both hold.
Neither touches the one that matters most.

**The sample's time support depends on the label.** `pre_event_mask` keeps
snapshots in [baseline_w, tau*). A trajectory with an event contributes a short
early window; one without contributes the whole run. On this cache:

    419 event trajectories    x ~13 snapshots  (index  8..20)
    381 no-event trajectories x  48 snapshots  (index  8..55)
    -> 77% of all points come from no-event runs, and the two classes sit in
       different ranges of the snapshot index

The mask is defined by the outcome, so being in the sample already encodes the
label. Any channel with a time trend then separates the classes through
selection alone, knowing nothing about the label whatsoever. This is a collider,
not a covariate, and every conditional and incremental number in WO-8, WO-8b and
WO-8c was computed on it.

Measured on synthetic data reproducing this cache's geometry (23,623 points,
77.4% from no-event runs), for a channel equal to f(density) plus a pure time
trend and nothing else:

    pre_event_mask,    controls [density]        delta = +0.235,   t = 16.2
    pre_event_mask,    controls [density, index] delta = -0.00003, t = -1.4
    time_matched_mask, controls [density]        delta = -0.00009, t = -1.7

and the snapshot index alone lifted the control model from AUROC 0.645 to 0.893.

Two independent repairs, both applied here and reported separately, because a
result that needs both is weaker than one that survives either:

1. **`time_matched_mask`** gives every trajectory a window drawn from the same
   distribution -- event runs keep [baseline_w, tau*), the rest are assigned a
   pseudo-tau* resampled from the observed ones. On the synthetic reproduction
   this moved the mean-index gap from +17.1 to -0.1 and the class share from
   77.4% to 47.1%.
2. **The snapshot index as an explicit control**, so the model can absorb any
   remaining time dependence.

A channel that survives BOTH is carrying information about the label. A channel
that survives neither was reading the clock.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import adapter, detect, exchangeability as ex

GEOMETRY_CHANNELS = ("kappa_bar", "kappa_pos_mean", "kappa_pos_mass",
                     "kappa_pos_frac", "kappa_neg_mean", "kappa_neg_mass",
                     "beta_minus", "tau_sing", "neck_margin")

MIN_DELTA_T = 3.0

READINGS = {
    "survives_the_time_matched_sample":
        "The increment is not selection on the pre-event window. Curvature carries "
        "snapshot-level information about the label that no free statistic of the "
        "graph carries, on a sample whose time support does not depend on the "
        "label. This is the geometry claim, and it is a snapshot-level "
        "decomposition result -- never a lead, recall or matched-FAR claim.",
    "was_selection_on_the_pre_event_window":
        "The increment collapses once the sample stops encoding the label in its "
        "time support. WO-8b and WO-8c measured a collider. C3 stands in full and "
        "WO-11's structural target is the only remaining route to a geometry "
        "contribution.",
    "survives_one_repair_only":
        "The increment survives one repair and not the other. That is not a "
        "result. Report both numbers, state that they disagree, and treat the "
        "channel as unresolved until a design without the collider is run.",
}

NOT_PERMITTED = [
    "reporting the pre_event_mask numbers without the time-matched ones beside them",
    "choosing whichever of the two repairs gives the larger increment",
    "restating a snapshot-level increment as a lead, a recall or a matched-FAR result",
    "reading a channel as surviving when only one of the two repairs holds",
]


def _p(t: str) -> None:
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default="ea157f31545d3223")
    ap.add_argument("--out", default="results/wo8d")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS)
    ap.add_argument("--controls", nargs="*", default=["density", "n_components"])
    ap.add_argument("--label", default="event", choices=["event", "parameter"])
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--n-knots", type=int, default=8)
    ap.add_argument("--n-mask-draws", type=int, default=5,
                    help="pseudo-tau* resamples; the increment is reported across them")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    board: dict = {"config": vars(a)}

    sl = adapter.load_slate(a.cache, a.hash, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps)
    y = sl.label(a.label).astype(int)
    T = sl.raw[a.controls[0]].shape[1]
    ctrl_names = [c for c in a.controls if c in sl.raw]
    controls = [sl.raw[c] for c in ctrl_names]
    idx = ex.snapshot_index_control((sl.n, T))
    chans = [c for c in GEOMETRY_CHANNELS
             if c in sl.raw and np.isfinite(sl.raw[c]).any()
             and float(np.nanstd(sl.raw[c])) > 1e-15]

    m_old = ex.pre_event_mask(sl.tau_star, T, bw["baseline_w"])

    # ------------------------------------------------------- 1. audit the sample
    _p("STEP 1  does the sample's time support depend on the label?")
    au = ex.mask_audit(m_old, y)
    print(f"  pre_event_mask     : {au['n_points']} points, "
          f"{au['share_from_negative']:.1%} from no-event runs")
    print(f"                       mean snapshot index  event {au['mean_index_positive']:.1f}  "
          f"no-event {au['mean_index_negative']:.1f}   gap {au['index_gap']:+.1f}")
    print(f"                       points per trajectory  event "
          f"{au['points_per_positive_trajectory']:.1f}  no-event "
          f"{au['points_per_negative_trajectory']:.1f}")
    masks = {}
    for d in range(int(a.n_mask_draws)):
        masks[d] = ex.time_matched_mask(sl.tau_star, T, bw["baseline_w"], seed=a.seed + d)
    a0 = ex.mask_audit(masks[0], y)
    print(f"\n  time_matched_mask  : {a0['n_points']} points, "
          f"{a0['share_from_negative']:.1%} from no-event runs")
    print(f"                       mean snapshot index  event {a0['mean_index_positive']:.1f}  "
          f"no-event {a0['mean_index_negative']:.1f}   gap {a0['index_gap']:+.1f}")
    if abs(au["index_gap"]) > 2.0:
        print(f"\n  The gap of {au['index_gap']:+.1f} snapshots is the collider. Every "
              "conditional and incremental number in WO-8, WO-8b and WO-8c was\n"
              "  computed on the top sample. STEP 2 recomputes them on the bottom one.")
    board["mask_audit"] = {"pre_event": au, "time_matched": a0}

    # --------------------------------------------- 2. the increment, four ways
    _p("STEP 2  the increment under each repair")
    rows = []
    for c in chans:
        K = sl.raw[c]
        base = ex.incremental_auroc(K, y, controls, m_old, n_folds=a.n_folds,
                                    seed=a.seed, basis="spline", n_knots=a.n_knots)
        with_idx = ex.incremental_auroc(K, y, controls + [idx], m_old,
                                        n_folds=a.n_folds, seed=a.seed,
                                        basis="spline", n_knots=a.n_knots)
        tm = [ex.incremental_auroc(K, y, controls, masks[d], n_folds=a.n_folds,
                                   seed=a.seed, basis="spline", n_knots=a.n_knots)
              for d in masks]
        tmd = np.array([r["delta_auroc"] for r in tm])
        tmt = np.array([r["delta_t"] for r in tm])
        both = ex.incremental_auroc(K, y, controls + [idx], masks[0],
                                    n_folds=a.n_folds, seed=a.seed,
                                    basis="spline", n_knots=a.n_knots)
        rows.append({
            "channel": c,
            "delta_original": base["delta_auroc"], "t_original": base["delta_t"],
            "delta_idx_control": with_idx["delta_auroc"], "t_idx_control": with_idx["delta_t"],
            "delta_timematched": float(np.median(tmd)),
            "t_timematched": float(np.median(tmt)),
            "t_timematched_min": float(np.min(tmt)),
            "delta_both": both["delta_auroc"], "t_both": both["delta_t"],
            "family_original": base["auroc_controls"],
            "family_idx_control": with_idx["auroc_controls"],
        })
    df = pd.DataFrame(rows)
    df["survives_idx"] = (df["delta_idx_control"] > 0) & (df["t_idx_control"] > MIN_DELTA_T)
    df["survives_tm"] = (df["delta_timematched"] > 0) & (df["t_timematched_min"] > MIN_DELTA_T)
    df["survives_both"] = df["survives_idx"] & df["survives_tm"]
    df = df.sort_values("t_both", ascending=False)
    show = ["channel", "delta_original", "t_original", "delta_idx_control",
            "t_idx_control", "delta_timematched", "t_timematched",
            "t_timematched_min", "delta_both", "t_both",
            "survives_idx", "survives_tm", "survives_both"]
    with pd.option_context("display.width", 260, "display.max_columns", 30):
        print(df[show].round(4).to_string(index=False))
    df.to_csv(out / "collider_repair.csv", index=False)
    print(f"\n  family AUROC: {df['family_original'].iloc[0]:.4f} on the original "
          f"sample, {df['family_idx_control'].iloc[0]:.4f} once the snapshot index "
          f"is a control.")
    print(f"  If that second number is much larger, the index was predicting the "
          f"label through the mask and not through the graph.")
    print(f"  time-matched increments are the MEDIAN over {a.n_mask_draws} "
          f"pseudo-tau* resamples; t_timematched_min is the worst draw, and it is "
          f"what the verdict uses.")
    board["repair"] = df.to_dict(orient="records")

    # ------------------------------------------------------------ 3. the reading
    _p("STEP 3  the reading, declared in advance")
    pre = out / "preregistration.json"
    if pre.exists():
        doc = json.loads(pre.read_text())
        print(f"  reading the pre-registration written at {doc.get('written_utc')}")
    else:
        doc = {"written_utc": datetime.now(timezone.utc).isoformat(),
               "readings_declared_in_advance": READINGS,
               "not_permitted": NOT_PERMITTED, "min_delta_t": MIN_DELTA_T,
               "n_knots": a.n_knots, "controls": ctrl_names,
               "n_mask_draws": a.n_mask_draws}
        pre.write_text(json.dumps(doc, indent=2))
        print(f"  wrote {pre}")
    R = doc["readings_declared_in_advance"]

    both_ok = sorted(df.loc[df["survives_both"], "channel"])
    one_ok = sorted(df.loc[(df["survives_idx"] ^ df["survives_tm"]), "channel"])
    if both_ok:
        k = "survives_the_time_matched_sample"
    elif one_ok:
        k = "survives_one_repair_only"
    else:
        k = "was_selection_on_the_pre_event_window"
    print(f"\n  VERDICT: {k}\n     {R[k]}")
    if both_ok:
        print(f"     survives both repairs: {both_ok}")
    if one_ok:
        print(f"     survives one repair only, unresolved: {one_ok}")
    board["survives_both"] = both_ok
    board["survives_one_only"] = one_ok
    board["reading"] = k

    print("\n  not permitted:")
    for n in doc.get("not_permitted", []):
        print(f"    - {n}")
    (out / "scoreboard.json").write_text(json.dumps(board, indent=2, default=str))
    print(f"\n  wrote {out}/ (collider_repair, preregistration, scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


