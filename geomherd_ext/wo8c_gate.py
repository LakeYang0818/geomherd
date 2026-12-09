
"""WO-8c -- two threats to the WO-8b positive, tested rather than argued.

    python -m geomherd_ext.wo8c_gate --cache cache/traces --hash ea157f31545d3223 \
        --baseline-steps 150 --null-draws 20 --out results/wo8c

WO-8b returned six of nine curvature channels adding out-of-fold discrimination
over the full free family, with fold-level t up to 11 and sign consistency 1.0.
That is a positive result and it is the first one in this project. Before it is
written down, two things it could be instead:

**Threat 1 -- the ladder's rising tail.** Every separation fell from 4 to 64
bins and then rose again from 64 to 512. That is a U, not a convergence. The
rise begins exactly where strata start being dropped: 100% of strata usable up
to 64 bins, 98% at 128, 75% at 256, **49% at 512**, with pooled pair weight down
3.5-fold. Either confounding is finally being removed, or the estimate is
concentrating on a shrinking, non-random subset of strata.

`calibrated_null_channel` settles it. It replaces each value with another value
drawn from the SAME control stratum, so the marginal, the control relationship
and the noise scale all survive while every scrap of conditional information is
destroyed. Its true conditional AUROC is 0.5 at every bin count, and it drops
strata in exactly the same places the real channel does. Any rung where the real
separation sits inside the null band measured nothing at that resolution.

**Threat 2 -- the increment may be nonlinearity, not information.** WO-8b's
control model was logistic and LINEAR in (density, n_components). A linear model
cannot represent a smooth monotone function of density, and curvature is exactly
such a function. So a channel can raise held-out AUROC purely by handing the
model a nonlinear basis in a control it already has: no new information, a real
increment.

This is not hypothetical. On synthetic data at the family AUROC the real cache
actually has (0.59 there, 0.81 here -- both far from saturation), a channel that
is a *pure deterministic function of the controls* produced

    linear controls : delta = +0.0096, t = 2.32
    spline controls : delta = -0.0008, t = -1.31

+0.0096 is the same order as every increment in the WO-8b table (+0.003 to
+0.007). The confound is exactly the right size to be the whole result.

STEP 2 therefore runs both bases side by side. An increment that survives an
expanded basis is information; one that does not was the control model's
inflexibility, reported as a discovery.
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
    "increment_survives_a_flexible_control":
        "The increment is not the control model's inflexibility. Curvature carries "
        "snapshot-level information about the label that no free statistic of the "
        "graph carries. This is A14 in its correct form and it is the geometry "
        "claim. Report it as a snapshot-level decomposition result and do NOT "
        "restate it as a detection or lead claim -- the frontier is trajectory-"
        "level and is unaffected.",
    "increment_is_nonlinearity":
        "The increment collapses once the control model can bend. It was a basis "
        "artifact, and C3 stands in full: density plus component structure is "
        "sufficient and curvature adds nothing. WO-11's structural target is then "
        "the only remaining route to a geometry contribution.",
    "tail_is_real":
        "The conditional separation at fine strata is outside the calibrated null "
        "band. The refinement curve's rise is confounding being removed, and the "
        "finest usable rung is the estimate.",
    "tail_is_stratum_thinning":
        "The fine-bin separations sit inside the band a no-information channel "
        "produces on the same strata. Report the ladder up to the last rung with "
        "full stratum coverage and treat everything beyond it as unresolved.",
}

NOT_PERMITTED = [
    "reporting the spline-basis increment only when it is the larger of the two",
    "reading a rung of the ladder that sits inside its own null band",
    "restating a snapshot-level increment as a lead, a recall or a matched-FAR result",
    "raising n_knots until an increment appears",
]


def _p(t: str) -> None:
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default="ea157f31545d3223")
    ap.add_argument("--out", default="results/wo8c")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS)
    ap.add_argument("--control", default="density")
    ap.add_argument("--controls", nargs="*", default=["density", "n_components"],
                    help="the family representatives, one per collinear block")
    ap.add_argument("--label", default="event", choices=["event", "parameter"])
    ap.add_argument("--bins", type=int, nargs="*",
                    default=[4, 8, 16, 32, 64, 128, 256, 512])
    ap.add_argument("--null-draws", type=int, default=20)
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--n-knots", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    board: dict = {"config": vars(a)}

    sl = adapter.load_slate(a.cache, a.hash, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps)
    y = sl.label(a.label).astype(int)
    D = sl.raw[a.control]
    mask = ex.pre_event_mask(sl.tau_star, D.shape[1], bw["baseline_w"])
    ctrl_names = [c for c in a.controls if c in sl.raw]
    controls = [sl.raw[c] for c in ctrl_names]
    chans = [c for c in GEOMETRY_CHANNELS
             if c in sl.raw and np.isfinite(sl.raw[c]).any()
             and float(np.nanstd(sl.raw[c])) > 1e-15]
    board["tranche"] = {"hash": a.hash, "n": sl.n, "baseline_w": bw["baseline_w"],
                        "pre_event_points": int(mask.sum()),
                        "controls": ctrl_names}

    # ------------------------------------------------- 1. the ladder vs its null
    _p("STEP 1  the refinement ladder against a calibrated null")
    print(f"tranche {a.hash}: {sl.n} traces, baseline_w {bw['baseline_w']}, "
          f"{int(mask.sum())} pre-event snapshots")
    print(f"  null channels: {a.null_draws} draws, values reshuffled WITHIN control "
          f"strata so the marginal and the control relationship survive and the\n"
          f"  conditional information does not. True conditional AUROC of a null "
          f"draw is 0.5 at every rung, and it thins strata exactly where the real "
          f"channel does.\n")
    rows = []
    for c in chans:
        K = sl.raw[c]
        cur = ex.refinement_curve(K, y, D, mask, tuple(a.bins))
        nb = ex.null_band(K, y, D, mask, tuple(a.bins), n_draws=a.null_draws,
                          seed=a.seed)
        m = cur.merge(nb, on="n_bins", how="left")
        m["channel"] = c
        m["separation"] = (m["auroc"] - 0.5).abs()
        m["above_null"] = m["separation"] > m["null_p95"]
        m["coverage"] = m["n_strata"] / m["n_bins"]
        rows.append(m)
        best = m[m["above_null"]]
        last_full = m[m["coverage"] >= 0.99]
        print(f"  {c:16s} sep@64 {float(m.loc[m.n_bins == 64, 'separation'].iloc[0]):.4f}"
              f"  sep@512 {float(m.loc[m.n_bins == 512, 'separation'].iloc[0]):.4f}"
              f"  null_p95@512 {float(m.loc[m.n_bins == 512, 'null_p95'].iloc[0]):.4f}"
              f"  rungs above null: {int(m['above_null'].sum())}/{len(m)}"
              f"  last full-coverage rung: {int(last_full['n_bins'].max()) if len(last_full) else 0}")
    lad = pd.concat(rows, ignore_index=True)
    lad.to_csv(out / "ladder_vs_null.csv", index=False)
    cov = lad.groupby("n_bins")["coverage"].first()
    full = int(cov[cov >= 0.99].index.max()) if (cov >= 0.99).any() else int(min(a.bins))
    print(f"\n  full stratum coverage holds up to {full} bins; beyond that the "
          f"estimate is on a shrinking subset.")
    board["last_full_coverage_bins"] = full

    # --------------------------------------- 2. linear vs flexible control basis
    _p("STEP 2  is the increment information, or the control model's inflexibility?")
    inc = []
    for c in chans:
        lin = ex.incremental_auroc(sl.raw[c], y, controls, mask,
                                   n_folds=a.n_folds, seed=a.seed, basis="linear")
        spl = ex.incremental_auroc(sl.raw[c], y, controls, mask,
                                   n_folds=a.n_folds, seed=a.seed,
                                   basis="spline", n_knots=a.n_knots)
        inc.append({"channel": c,
                    "family_linear": lin["auroc_controls"],
                    "delta_linear": lin["delta_auroc"], "t_linear": lin["delta_t"],
                    "family_spline": spl["auroc_controls"],
                    "delta_spline": spl["delta_auroc"], "t_spline": spl["delta_t"],
                    "sign_consistency_spline": spl["delta_fold_sign_consistency"]})
    ic = pd.DataFrame(inc)
    ic["survives"] = (ic["delta_spline"] > 0) & (ic["t_spline"] > MIN_DELTA_T)
    ic["shrinkage"] = 1.0 - (ic["delta_spline"] / ic["delta_linear"].replace(0, np.nan))
    ic = ic.sort_values("t_spline", ascending=False)
    with pd.option_context("display.width", 240):
        print(ic.round(4).to_string(index=False))
    ic.to_csv(out / "basis_comparison.csv", index=False)
    print(f"\n  controls {ctrl_names}, {a.n_knots} knots. The family model gains "
          f"{float(ic['family_spline'].iloc[0] - ic['family_linear'].iloc[0]):+.4f} "
          f"AUROC from the expanded basis alone -- that gain belongs to the "
          f"controls,\n  and any increment it absorbs was never the channel's.")
    board["incremental"] = ic.to_dict(orient="records")

    # ------------------------------------------------------------ 3. the reading
    _p("STEP 3  the reading, declared in advance")
    pre = out / "preregistration.json"
    if pre.exists():
        doc = json.loads(pre.read_text())
        print(f"  reading the pre-registration written at {doc.get('written_utc')}")
    else:
        doc = {"written_utc": datetime.now(timezone.utc).isoformat(),
               "readings_declared_in_advance": READINGS,
               "not_permitted": NOT_PERMITTED, "bins": list(a.bins),
               "min_delta_t": MIN_DELTA_T, "n_knots": a.n_knots,
               "controls": ctrl_names}
        pre.write_text(json.dumps(doc, indent=2))
        print(f"  wrote {pre}")
    R = doc["readings_declared_in_advance"]

    survivors = sorted(ic.loc[ic["survives"], "channel"])
    k1 = ("increment_survives_a_flexible_control" if survivors
          else "increment_is_nonlinearity")
    print(f"\n  INCREMENT: {k1}\n     {R[k1]}")
    if survivors:
        print(f"     channels: {survivors}")

    fine = lad[lad["n_bins"] > full]
    k2 = "tail_is_real" if bool(fine["above_null"].any()) else "tail_is_stratum_thinning"
    print(f"\n  LADDER TAIL: {k2}\n     {R[k2]}")

    board["survivors"] = survivors
    board["reading_increment"] = k1
    board["reading_tail"] = k2
    print("\n  not permitted:")
    for n in doc.get("not_permitted", []):
        print(f"    - {n}")

    (out / "scoreboard.json").write_text(json.dumps(board, indent=2, default=str))
    print(f"\n  wrote {out}/ (ladder_vs_null, basis_comparison, preregistration, "
          "scoreboard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


