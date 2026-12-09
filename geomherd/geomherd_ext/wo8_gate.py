
"""WO-8 -- the exchangeability audit. Why A7 and A14 fail, or why they do not.

    python -m geomherd_ext.wo8_gate --cache cache/traces --hash ea157f31545d3223 \
        --baseline-steps 150 --er-null --out results/wo8

WO-7 established that A14's failure is not a runway artifact: curvature loses to
the free structure statistics of its own graph at a 3-snapshot runway and at a
13-snapshot runway alike. That closes one explanation and opens the real
question, which WO-8 answers:

    is there any geometry in this agent graph to find?

`geomherd/substrates/cws.py` couples every noise trader to the population mean
and to nothing else. Under that coupling the agents are exchangeable, the
agreement graph is conditionally Erdos-Renyi, and every graph functional --
density, components, dyad shares, mean curvature -- is the same scalar in
different units. If the audit says that is what is happening, then A7 and A14
were never winnable on this substrate and the fix is a substrate with a network,
not a better detector.

Four steps, all read-only, all off the existing cache:

  STEP 1  what the control family actually contains (effective rank)
  STEP 2  conditional-on-density tests with the refinement curve
  STEP 3  the Erdos-Renyi null for mean curvature   (optional, --er-null)
  STEP 4  the reading, declared in advance

The declared readings are in the module constant `READINGS` and are written to
`results/wo8/preregistration.json` on the first run. Later runs compare against
that file rather than the constant, so editing the constant after seeing a
result changes nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import adapter, detect, exchangeability as ex, select

GEOMETRY_CHANNELS = ("kappa_bar", "kappa_pos_mean", "kappa_pos_mass",
                     "kappa_pos_frac", "kappa_neg_mean", "kappa_neg_mass",
                     "beta_minus", "tau_sing", "neck_margin")

READINGS = {
    "all_geometry_is_reparametrisation":
        "The agent graph on this substrate carries one degree of freedom. A7 and "
        "A14 were not winnable here and their failure is explained rather than "
        "merely observed. The contribution is the substrate pivot plus the "
        "exchangeability result; the geometry claim moves to a substrate whose "
        "agents have a network. WO-10 becomes the headline experiment.",
    "some_geometry_is_conditional":
        "At least one curvature channel separates the label at matched density. "
        "That is the A14 claim in its correct form -- a decomposition claim, not "
        "a horse race -- and it is what the paper should report instead of the "
        "censored-lead comparison. Name the channels and carry them forward.",
    "control_family_is_one_statistic":
        "The structure family has effective rank near one. 'Loses to five free "
        "statistics' must be restated as 'ties with one statistic reported five "
        "times', in the abstract and in the dominance table.",
    "control_family_is_several_statistics":
        "The structure controls are genuinely distinct, so the 0-of-4 dominance "
        "result stands as written and is not an artifact of counting one control "
        "five times.",
}

NOT_PERMITTED = [
    "reading a residual's AUROC as evidence of conditional information "
    "(nonlinearity and the peak statistic both manufacture it)",
    "choosing the bin count after seeing which one helps",
    "declaring a channel CONDITIONAL on the coarse end of the refinement curve",
    "treating a non-zero kappa_excess as structure while the ER null is "
    "binary-weight and the observed graph is not",
]


def _p(t: str) -> None:
    print("\n" + "=" * 92 + f"\n{t}\n" + "=" * 92)


def _pick_hash(cache: str, given: str | None) -> str:
    if given:
        return given
    counts = adapter.list_hashes(cache)
    return adapter.select_tranche(cache, verbose=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default=None)
    ap.add_argument("--out", default="results/wo8")
    ap.add_argument("--baseline-steps", type=int, default=detect.D2_BASELINE_STEPS)
    ap.add_argument("--control", default="density")
    ap.add_argument("--label", default="event", choices=["event", "parameter"])
    ap.add_argument("--bins", type=int, nargs="*", default=list(ex.DEFAULT_BINS))
    ap.add_argument("--n-perm", type=int, default=200,
                    help="0 to skip the permutation null")
    ap.add_argument("--er-null", action="store_true",
                    help="build kappa_ER(q); costs one ORC pass over synthetic graphs")
    ap.add_argument("--er-nodes", type=int, default=None,
                    help="N for the ER null; defaults to the substrate's n_agents")
    ap.add_argument("--er-points", type=int, default=21)
    ap.add_argument("--er-samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    board: dict = {"config": vars(a)}

    h = _pick_hash(a.cache, a.hash)
    sl = adapter.load_slate(a.cache, h, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps)
    cfg = detect.AlarmConfig(baseline_w=bw["baseline_w"])
    board["tranche"] = {"hash": h, "n": sl.n, "stride": sl.snap_stride,
                        "baseline_w": bw["baseline_w"], "horizon": sl.horizon}

    # ------------------------------------------------- 1. the control family
    _p("STEP 1  what the control family actually contains")
    print(f"tranche {h}: {sl.n} traces, stride {sl.snap_stride}, "
          f"baseline_w {bw['baseline_w']} snapshots")
    coll = ex.control_collinearity(sl, families=("struct",), upto=bw["baseline_w"])
    if len(coll["matrix"]):
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print("\n  median within-trajectory |Spearman| on the baseline window:")
            print(coll["matrix"].round(3).to_string())
        coll["matrix"].to_csv(out / "control_collinearity.csv")
        er = coll["effective_rank"]
        print(f"\n  effective rank: {er:.3f} of {coll['n_live']} live controls")
        if coll["degenerate"]:
            print(f"  degenerate (constant or all-NaN, never beaten because never "
                  f"computed): {coll['degenerate']}")
        one_stat = bool(np.isfinite(er) and er < 1.5)
        print("  " + ("This family is ONE statistic reported several times."
                      if one_stat else
                      "This family contains genuinely distinct statistics."))
    else:
        er, one_stat = float("nan"), False
        print("  fewer than two live controls; nothing to correlate")
    board["control_effective_rank"] = float(er) if np.isfinite(er) else None
    board["control_live"] = coll.get("live", [])
    board["control_degenerate"] = coll.get("degenerate", [])

    # --------------------------------------- 2. conditional-on-density tests
    _p("STEP 2  does any channel separate the label at matched density?")
    chans = [c for c in GEOMETRY_CHANNELS if c in sl.raw]
    chans += [c for c in select.STRUCTURE_CONTROLS
              if c in sl.raw and c != a.control and c not in chans]
    rep = ex.channel_report(sl, cfg, chans, control=a.control, label=a.label,
                            bins=tuple(a.bins), n_perm=a.n_perm, seed=a.seed)
    if len(rep):
        cols = [c for c in ["channel", "direction", "cond_auroc_coarse",
                            "cond_auroc_fine", "separation_fine",
                            "refinement_slope", "control_r2_median",
                            "perm_z", "perm_p", "class"] if c in rep.columns]
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(rep[cols].round(4).to_string(index=False))
        rep.to_csv(out / "channel_report.csv", index=False)
        print(f"\n  the refinement curve runs over bins {tuple(a.bins)}. A channel "
              "whose conditional separation SHRINKS as bins refine was riding "
              "within-bin confounding; one whose separation HOLDS is carrying "
              "information the control does not have.")
        conditional = sorted(rep.loc[rep["verdict"] == "CONDITIONAL", "channel"])
        repar = sorted(rep.loc[rep["verdict"] == "REPARAMETRISATION", "channel"])
        undet = sorted(rep.loc[rep["verdict"] == "UNDETERMINED", "channel"])
        print(f"\n  CONDITIONAL      : {conditional or 'none'}")
        print(f"  REPARAMETRISATION: {repar or 'none'}")
        print(f"  UNDETERMINED     : {undet or 'none'}")
    else:
        conditional, repar, undet = [], [], []
        print("  no usable channels")
    board["conditional_channels"] = conditional
    board["reparametrisation_channels"] = repar
    board["undetermined_channels"] = undet

    # ------------------------------------------------------- 3. the ER null
    if a.er_null:
        _p("STEP 3  the Erdos-Renyi null for mean curvature")
        try:
            from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
            n_nodes = int(a.er_nodes or sl.meta.get("n_agents") or 66)
            qs = np.linspace(0.02, 0.98, int(a.er_points))
            print(f"  building kappa_ER(q) on G({n_nodes}, q), {a.er_points} points, "
                  f"{a.er_samples} samples each")
            curve = ex.er_null_curve(n_nodes, qs,
                                     OllivierRicciCurvature(alpha=0.5).compute,
                                     n_samples=a.er_samples, seed=a.seed)
            curve.to_csv(out / "er_null_curve.csv", index=False)
            print(curve.round(4).to_string(index=False))
            if "kappa_bar" in sl.raw and a.control in sl.raw:
                exc = ex.kappa_excess(sl.raw["kappa_bar"], sl.raw[a.control], curve)
                mask = ex.pre_event_mask(sl.tau_star, exc.shape[1], bw["baseline_w"])
                v = exc[mask & np.isfinite(exc)]
                sd_obs = float(np.nanstd(sl.raw["kappa_bar"]))
                print(f"\n  kappa_excess over pre-event snapshots: "
                      f"median {np.nanmedian(v):+.4f}, IQR "
                      f"{np.nanpercentile(v, 25):+.4f} to {np.nanpercentile(v, 75):+.4f}")
                print(f"  for scale, sd(kappa_bar) = {sd_obs:.4f}")
                board["kappa_excess_median"] = float(np.nanmedian(v))
                board["kappa_bar_sd"] = sd_obs
                print("  NOTE: this null is binary-weight. A near-zero excess is "
                      "evidence for exchangeability; a non-zero excess is not yet "
                      "evidence of structure. See GOLDEN_GUIDE section 5, WO-9.")
        except Exception as exc_err:
            print(f"  ER null could not run: {type(exc_err).__name__}: {exc_err}")

    # ------------------------------------------------- 4. the declared reading
    _p("STEP 4  the reading, declared in advance")
    pre_path = out / "preregistration.json"
    if pre_path.exists():
        doc = json.loads(pre_path.read_text())
        print(f"  reading the pre-registration written at {doc.get('written_utc')}")
    else:
        from datetime import datetime, timezone
        doc = {"written_utc": datetime.now(timezone.utc).isoformat(),
               "readings_declared_in_advance": READINGS,
               "not_permitted": NOT_PERMITTED,
               "bins": list(a.bins), "chance_band": ex.CHANCE_BAND,
               "control": a.control, "label": a.label}
        pre_path.write_text(json.dumps(doc, indent=2))
        print(f"  wrote {pre_path}")
    R = doc["readings_declared_in_advance"]

    key = ("some_geometry_is_conditional" if conditional
           else "all_geometry_is_reparametrisation")
    print(f"\n  GEOMETRY: {key}\n     {R.get(key, '(not declared)')}")
    key2 = ("control_family_is_one_statistic" if one_stat
            else "control_family_is_several_statistics")
    print(f"\n  CONTROLS: {key2}\n     {R.get(key2, '(not declared)')}")
    print("\n  not permitted:")
    for n in doc.get("not_permitted", []):
        print(f"    - {n}")
    board["reading_geometry"] = key
    board["reading_controls"] = key2

    (out / "scoreboard.json").write_text(json.dumps(board, indent=2, default=str))
    print(f"\n  wrote {out}/ (control_collinearity, channel_report, "
          "preregistration, scoreboard"
          + (", er_null_curve)" if a.er_null else ")"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


