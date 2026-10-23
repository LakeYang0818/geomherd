
"""WO-8e -- the last statistical guard: an interval and a family-wise correction.

    python -m geomherd_ext.wo8e_gate --cache cache/traces --hash ea157f31545d3223 \\
        --baseline-steps 150 --bootstrap 300 --out results/wo8e

    python -m geomherd_ext.wo8e_gate --self-test        # no cache needed

WO-8b established that several curvature channels add out-of-fold discrimination
over the free structural family, by 0.001 to 0.009, and read the decision through
the fold-level t because the increment is ceiling-limited. Two things were still
owed and this gate is both.

**An interval on the increment itself.** The fold-level t is a statement about
the spread across ten folds of one dataset. It is not an interval on the
quantity, and a point estimate of 0.006 with no interval is not reportable
however clean its t. The bootstrap here resamples TRAJECTORIES and recomputes
the whole incremental fit inside each replicate, so channel, controls, label and
mask move together and nothing can come apart. Resampling snapshots would return
an interval several times too tight, since snapshots inside a run are heavily
dependent.

**A correction across the family.** Nine channels were tested. Reading the best
of nine against an uncorrected threshold is the multiple-comparison error that
the paired-baseline tables already correct for, and applying it to the baselines
while skipping it here would be indefensible. Holm is used rather than
Bonferroni because the channels are heavily dependent and Bonferroni would be
needlessly conservative, and because Holm is what the rest of the repository
already applies.

A channel survives only on all three of: a bootstrap interval bounded away from
zero, a Holm-adjusted p below alpha, and a fold-level t at or above the WO-8b
threshold. Any one of the three alone is a way to be wrong that this project has
already been wrong in.

**The decision rule is fixed before the run.** `preregistration.json` is written
before any bootstrap replicate is drawn, and the scoreboard records whether the
rule was met. The rule is the one carried in the current state document: if the
lower bound holds and three or more channels survive correction, stop testing.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.statistics import holm_bonferroni

from . import exchangeability as ex

#: Where each helper was found, printed by `main` so an import surprise is
#: visible in the log rather than three frames deep in a traceback.
_RESOLVED: dict[str, str] = {}


def _need(name: str, *modules: str):
    """Resolve a helper whether or not the package re-exports it.

    `geomherd_ext.exchangeability` was split out of a single 908-line module and
    re-exports its contents through a four-deep chain of star imports. That chain
    is fragile in a way that has already cost this project twice: a stale
    relative import left `control_collinearity` raising on every call, and on at
    least one checkout the chain does not carry `pre_event_mask` to the package
    at all. Both failures surface as an AttributeError inside a long run, after
    the pre-registration has been written.

    Binding each helper at import time, from the module that defines it when the
    package does not offer it, turns that class of failure into a clear message
    before any work starts. It also records where each name came from, which is
    the information you need to fix the chain itself.
    """
    fn = getattr(ex, name, None)
    if fn is not None:
        _RESOLVED[name] = "exchangeability (package)"
        return fn
    import importlib
    for mod in modules:
        try:
            m = importlib.import_module(f".exchangeability.{mod}", __package__)
        except ImportError:
            continue
        fn = getattr(m, name, None)
        if fn is not None:
            _RESOLVED[name] = f"exchangeability.{mod}"
            return fn
    raise ImportError(
        f"cannot resolve {name!r}: it is not on geomherd_ext.exchangeability and "
        f"not in any of {modules}. The star-import chain "
        f"(__init__ -> incremental -> reports -> controls -> conditional) is "
        f"broken; run the import diagnostic in APPLY.md.")


pre_event_mask = _need("pre_event_mask", "conditional", "controls", "reports",
                       "incremental")
control_collinearity = _need("control_collinearity", "reports", "incremental")
collinear_blocks = _need("collinear_blocks", "incremental", "reports")
incremental_auroc = _need("incremental_auroc", "incremental")

__all__ = ["bootstrap_increment", "main"]

GEOMETRY_CHANNELS = ("kappa_bar", "kappa_pos_mean", "kappa_pos_mass",
                     "kappa_pos_frac", "kappa_neg_mean", "kappa_neg_mass",
                     "beta_minus", "tau_sing", "neck_margin")

#: Carried over from WO-8b unchanged. Changing a threshold between gates is how
#: a result becomes a function of the gate that measured it.
MIN_DELTA_T = 3.0
ALPHA = 0.05
#: The pre-registered stopping rule from the state document.
MIN_SURVIVORS = 3

NOT_PERMITTED = [
    "reporting the bootstrap interval without the Holm correction, or the "
    "correction without the interval",
    "resampling snapshots instead of trajectories, which tightens every "
    "interval in the table by a factor with no interpretation",
    "dropping channels from the family after seeing their p-values, which is "
    "the correction running backwards",
    "re-running with a different fold count until a channel clears",
]


def bootstrap_increment(channel, label, controls, mask=None, *,
                        n_boot: int = 300, n_folds: int = 5, seed: int = 0,
                        basis: str = "spline") -> dict:
    """Trajectory bootstrap on the out-of-fold incremental AUROC.

    Returns the observed increment, a percentile interval, and a one-sided
    bootstrap p for the hypothesis that the increment is at most zero. The p
    uses the (1 + count) / (1 + n) convention so it can never be reported as
    exactly zero, which would be a claim no finite resample can support.
    """
    K = np.atleast_2d(np.asarray(channel, dtype=float))
    y = np.asarray(label).astype(int)
    C = [np.atleast_2d(np.asarray(c, dtype=float)) for c in controls]
    M = np.asarray(mask, dtype=bool) if mask is not None else None
    n = K.shape[0]
    rng = np.random.default_rng(seed)

    def one(idx, fold_seed):
        return incremental_auroc(
            K[idx], y[idx], [c[idx] for c in C],
            None if M is None else M[idx],
            n_folds=n_folds, seed=fold_seed, basis=basis)

    obs = one(np.arange(n), seed)
    deltas = []
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:      # a replicate with one class is void
            continue
        try:
            r = one(idx, seed + b + 1)
        except Exception:
            continue
        d = r.get("delta_auroc")
        if d is not None and np.isfinite(d):
            deltas.append(float(d))

    if not deltas:
        return {"delta": obs.get("delta_auroc"), "lo": np.nan, "hi": np.nan,
                "p_boot": np.nan, "n_boot_used": 0,
                "delta_t": obs.get("delta_t"),
                "sign_consistency": obs.get("delta_fold_sign_consistency"),
                "auroc_controls": obs.get("auroc_controls"),
                "auroc_with_channel": obs.get("auroc_with_channel")}

    v = np.asarray(deltas, dtype=float)
    n_le0 = int((v <= 0.0).sum())
    return {
        "delta": float(obs["delta_auroc"]),
        "lo": float(np.percentile(v, 2.5)),
        "hi": float(np.percentile(v, 97.5)),
        "boot_median": float(np.median(v)),
        "p_boot": float((1 + n_le0) / (1 + v.size)),
        "n_boot_used": int(v.size),
        "delta_t": obs.get("delta_t"),
        "sign_consistency": obs.get("delta_fold_sign_consistency"),
        "auroc_controls": obs.get("auroc_controls"),
        "auroc_with_channel": obs.get("auroc_with_channel"),
    }


def adjudicate(rows: list[dict], alpha: float = ALPHA,
               min_delta_t: float = MIN_DELTA_T) -> pd.DataFrame:
    """Holm across the channel family, then the three-part survival rule."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    p = df["p_boot"].to_numpy(dtype=float)
    p = np.where(np.isfinite(p), p, 1.0)
    h = holm_bonferroni(p, alpha=alpha)
    df["p_holm"] = h["p_adjusted"]
    df["reject_holm"] = h["reject"]
    # The bootstrap p has a floor of 1/(B+1), so with too few replicates no
    # channel can clear Holm across the family however large its increment. The
    # floor is printed on every row for the same reason the frontier prints its
    # sign-flip floor: a non-significant row must be readable as underpowered
    # rather than as absent.
    nb = df["n_boot_used"].to_numpy(dtype=float)
    df["p_floor"] = 1.0 / (nb + 1.0)
    df["reachable"] = df["p_floor"] * len(df) < alpha
    df["ci_excludes_zero"] = df["lo"] > 0.0
    df["t_ok"] = df["delta_t"].astype(float) >= min_delta_t
    df["survives"] = df["ci_excludes_zero"] & df["reject_holm"] & df["t_ok"]
    df["why_not"] = [
        "" if s else ", ".join(
            x for x, ok in (("interval crosses zero", ci),
                            ("fails Holm", rj),
                            (f"fold t below {min_delta_t}", t)) if not ok)
        for s, ci, rj, t in zip(df["survives"], df["ci_excludes_zero"],
                                df["reject_holm"], df["t_ok"])]
    return df.sort_values("delta", ascending=False).reset_index(drop=True)


def _synthetic(n_traj=240, n_snap=40, seed=0):
    """Two channels with known answers: one that adds, one that cannot.

    The null channel is a monotone function of the control plus noise, so any
    method that credits it is crediting the control. The real channel carries a
    label-linked component the control does not see.
    """
    rng = np.random.default_rng(seed)
    y = (rng.random(n_traj) < 0.5).astype(int)
    drift = np.linspace(0.0, 1.0, n_snap)[None, :]
    control = 0.6 * y[:, None] + drift + 0.30 * rng.normal(size=(n_traj, n_snap))
    real = control + 0.55 * y[:, None] + 0.30 * rng.normal(size=(n_traj, n_snap))
    null = 1.7 * control + 0.30 * rng.normal(size=(n_traj, n_snap))
    mask = np.ones((n_traj, n_snap), dtype=bool)
    return y, control, {"adds_real_signal": real, "control_in_disguise": null}, mask


def self_test(n_boot: int = 60, seed: int = 0) -> int:
    """Run the machinery on data with a known answer. No cache required."""
    y, control, chans, mask = _synthetic(seed=seed)
    rows = []
    for name, K in chans.items():
        r = bootstrap_increment(K, y, [control], mask, n_boot=n_boot,
                                n_folds=5, seed=seed)
        rows.append({"channel": name, **r})
    df = adjudicate(rows)
    with pd.option_context("display.width", 200):
        print(df[["channel", "delta", "lo", "hi", "p_boot", "p_holm", "p_floor",
                  "delta_t", "survives", "why_not"]].round(4).to_string(index=False))

    got = dict(zip(df["channel"], df["survives"]))
    ok = bool(got.get("adds_real_signal")) and not bool(got.get("control_in_disguise"))
    print(f"\nself-test: {'PASS' if ok else 'FAIL'}  "
          f"(expected the real channel to survive and the disguised control not to)")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", default="ea157f31545d3223")
    ap.add_argument("--out", default="results/wo8e")
    ap.add_argument("--baseline-steps", type=int, default=150)
    ap.add_argument("--label", default="event", choices=["event", "parameter"])
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--n-folds", type=int, default=10,
                    help="folds for the observed estimate")
    ap.add_argument("--boot-folds", type=int, default=5,
                    help="folds inside each bootstrap replicate; fewer keeps the "
                         "run tractable and does not change the estimand")
    ap.add_argument("--block-threshold", type=float, default=0.95)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--min-delta-t", type=float, default=MIN_DELTA_T)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true",
                    help="validate the machinery on synthetic data and exit")
    a = ap.parse_args(argv)

    for k, v in _RESOLVED.items():
        if not v.endswith("(package)"):
            print(f"  [import] {k} resolved from {v}, not from the package")

    if a.self_test:
        return self_test(n_boot=max(40, min(a.bootstrap, 120)), seed=a.seed)

    # Imported here so --self-test runs without a cache on disk.
    from . import adapter, detect

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    prereg = {
        "gate": "WO-8e",
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "rule": {
            "survives": "bootstrap CI lower bound > 0 AND Holm-adjusted "
                        f"p < {a.alpha} AND fold-level t >= {a.min_delta_t}",
            "stop_testing_if": f"at least {MIN_SURVIVORS} channels survive",
            "family": list(GEOMETRY_CHANNELS),
            "correction": "Holm-Bonferroni across the channel family",
            "resampling_unit": "trajectory",
        },
        "not_permitted": NOT_PERMITTED,
        "config": vars(a),
    }
    (out / "preregistration.json").write_text(json.dumps(prereg, indent=2))
    print(f"pre-registration written to {out / 'preregistration.json'} "
          f"before any replicate was drawn\n")

    sl = adapter.load_slate(a.cache, a.hash, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, a.baseline_steps)
    y = sl.label(a.label).astype(int)
    mask = pre_event_mask(sl.tau_star, sl.raw["density"].shape[1],
                             bw["baseline_w"])

    coll = control_collinearity(sl, families=("struct",), upto=bw["baseline_w"])
    blocks = collinear_blocks(coll["matrix"], a.block_threshold) if len(coll["matrix"]) else []
    reps = [b[0] for b in blocks]
    controls = [sl.raw[r] for r in reps if r in sl.raw]
    print(f"tranche {a.hash}: {sl.n} traces, baseline_w {bw['baseline_w']}, "
          f"{int(mask.sum())} pre-event snapshots")
    print(f"control family ({len(controls)} d.o.f.): {reps}\n")

    rows = []
    chans = [c for c in GEOMETRY_CHANNELS if c in sl.raw]
    for c in chans:
        K = sl.raw[c]
        if not np.isfinite(K).any() or float(np.nanstd(K)) < 1e-15:
            print(f"  skip {c}: degenerate")
            continue
        r = bootstrap_increment(K, y, controls, mask, n_boot=a.bootstrap,
                                n_folds=a.boot_folds, seed=a.seed)
        # The observed point estimate uses the fuller fold count.
        obs = incremental_auroc(K, y, controls, mask, n_folds=a.n_folds,
                                   seed=a.seed)
        r["delta"] = float(obs["delta_auroc"])
        r["delta_t"] = obs.get("delta_t")
        r["sign_consistency"] = obs.get("delta_fold_sign_consistency")
        rows.append({"channel": c, **r})
        print(f"  {c:16s} delta {r['delta']:+.4f}  "
              f"CI [{r['lo']:+.4f}, {r['hi']:+.4f}]  "
              f"p {r['p_boot']:.4f}  t {float(r['delta_t'] or float('nan')):.2f}")

    df = adjudicate(rows, alpha=a.alpha, min_delta_t=a.min_delta_t)
    df.to_csv(out / "bootstrap_increment.csv", index=False)
    if len(df) and not df["reachable"].all():
        need = int(np.ceil(len(df) / a.alpha))
        print(f"\n  [power] the bootstrap p floor is 1/(B+1) and Holm divides by "
              f"{len(df)}: at least B = {need} replicates are needed for any "
              f"channel to be able to clear alpha = {a.alpha}. Rows marked "
              f"reachable=False are underpowered, not negative.")
    print("\n" + "=" * 92)
    with pd.option_context("display.width", 220):
        print(df[["channel", "delta", "lo", "hi", "p_boot", "p_holm", "delta_t",
                  "sign_consistency", "reachable", "survives", "why_not"]].round(4)
              .to_string(index=False))

    surviving = df.loc[df["survives"], "channel"].tolist() if len(df) else []
    board = {
        "gate": "WO-8e",
        "utc": datetime.now(timezone.utc).isoformat(),
        "tranche": {"hash": a.hash, "n": int(sl.n),
                    "baseline_w": int(bw["baseline_w"])},
        "control_representatives": reps,
        "n_channels_tested": int(len(df)),
        "n_surviving": int(len(surviving)),
        "surviving": surviving,
        "rule_met": bool(len(surviving) >= MIN_SURVIVORS),
        "alpha": a.alpha, "min_delta_t": a.min_delta_t,
        "n_boot": int(a.bootstrap),
        "all_reachable": bool(df["reachable"].all()) if len(df) else False,
    }
    (out / "scoreboard.json").write_text(json.dumps(board, indent=2))
    print(f"\n{len(surviving)} of {len(df)} channels survive: "
          f"{', '.join(surviving) if surviving else 'none'}")
    print(f"pre-registered rule ({MIN_SURVIVORS}+ survivors): "
          f"{'MET, stop testing and write' if board['rule_met'] else 'NOT MET'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


