"""Gate rb1: compute everything the rb1 pre-registration adjudicates, on one tranche.

    python -m geomherd_ext.rb1_gate --prereg prereg/rb1.json \\
        --cache cache/traces --hash <primary-design hash> --out results_rb1/rb1_gate

Reuses the audit layer's own statistics rather than re-deriving them, and adds
the three things the AAAI audit showed were missing:

* **Held-out operating points.** Every threshold is set on the calibration seeds
  (seed % 2 == 0) and scored on the others. The submitted paper estimated the
  subcritical false-alarm rate on the same runs it scored.
* **The oracle row.** The order parameter itself, run through the same detector
  at the same budget, so a lead can be read against what any monotone readout of
  the latent variable gets for free.
* **A graph-free control family.** Out-of-fold incremental AUROC of each
  curvature channel over the action-marginal statistics, as well as over the
  free graph statistics (WO-8e) and over both. On an exchangeable population the
  graph is a functional of the action marginal, so the second family is the test
  that can tell geometry from the histogram.

Outputs, all under --out: frontier_heldout.csv, sufficiency_{struct,action,union}.csv,
d1.json, mechanism.json, gate_meta.json. Nothing here decides a hypothesis;
scripts/adjudicate_rb1.py reads these files against the locked pre-registration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import adapter, detect, frontier, mechanism
from .exchangeability.controls import collinearity_matrix, within_trajectory_spearman
from .exchangeability.incremental import (
    collinear_blocks,
    incremental_auroc,
    snapshot_index_control,
    time_matched_mask,
)
from .wo8e_gate import adjudicate, bootstrap_increment


# ----------------------------------------------------------------- frontier
def heldout_frontier(sl, cfg: detect.AlarmConfig, signals, budgets, calib: np.ndarray,
                     label: str = "event") -> pd.DataFrame:
    """Matched-FAR frontier with thresholds set on `calib`, scored on `~calib`.

    `far_realised` is measured on the held-out negatives against the threshold
    the calibration set chose, so it can differ from the budget; that difference
    is the honest generalisation gap and is reported, not hidden.
    """
    y = sl.label(label).astype(bool)
    ev = ~calib
    rows = []
    for name in signals:
        if name not in sl.scores:
            continue
        X = sl.scores[name]
        if not np.isfinite(X).any():
            continue
        S = detect.statistic_matrix(X, cfg)
        peaks = detect.peak_statistic(X, cfg, stat=S)
        cal_neg = peaks[calib & ~y]
        ev_neg = peaks[ev & ~y]
        if cal_neg.size == 0 or ev_neg.size == 0:
            continue
        for b in budgets:
            thr = detect.threshold_for_far(cal_neg, b)
            if not np.isfinite(thr):
                continue
            alarm = detect.alarm_from_threshold(X[ev], cfg, thr, stat=S[ev])
            tau = np.where(y[ev], sl.tau_star[ev], -1)
            summ = detect.lead_summary(alarm, tau, sl.horizon, sl.snap_stride)
            rows.append({"signal": name, "budget": float(b), "threshold": float(thr),
                         "far_realised": float(np.mean(ev_neg[np.isfinite(ev_neg)] > thr)),
                         "n_calibration_negatives": int(cal_neg.size),
                         "n_evaluation_negatives": int(ev_neg.size), **summ})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- sufficiency
def _block_representatives(series: dict, upto: int, threshold: float) -> list[str]:
    """One control per collinear block, so a family is not counted twice."""
    names = [k for k, v in series.items() if np.isfinite(v).any() and np.nanstd(v) > 1e-15]
    if not names:
        return []
    if len(names) == 1:
        return names
    M = collinearity_matrix({k: series[k] for k in names}, upto=upto)
    return [b[0] for b in collinear_blocks(M, threshold)]


def sufficiency(sl, channels, control_names, mask, y, ev, *, n_boot, n_folds,
                boot_folds, seed, upto, block_threshold, alpha, min_delta_t) -> pd.DataFrame:
    """WO-8e's survival rule for each channel against one control family.

    Scored on the evaluation seeds only. The snapshot index is always added as a
    control: with a time-matched mask it should be inert, and if it is not, the
    mask is leaking the label through time support (the WO-8d collider).
    """
    m = np.asarray(mask)[ev]
    yy = np.asarray(y)[ev]
    used = m.any(axis=1) if m.ndim == 2 else m
    if m.sum() < 20 or len(set(yy[used].tolist())) < 2:
        # Too few scorable snapshots, or one class only among the scored runs:
        # report that, rather than letting a basis expansion crash on nothing.
        return pd.DataFrame(columns=["channel", "survives", "why_not"])
    # A control with no finite value inside the mask carries nothing and breaks
    # the spline basis, so it is dropped (and named) rather than imputed.
    cand = {c: sl.raw[c][ev] for c in control_names if c in sl.raw}
    cand = {c: v for c, v in cand.items() if np.isfinite(v[m]).sum() >= 10}
    reps = _block_representatives(cand, upto, block_threshold)
    controls = [sl.raw[c][ev] for c in reps]
    controls.append(snapshot_index_control(sl.raw[channels[0]][ev].shape).astype(float))
    rows = []
    for ch in channels:
        if ch not in sl.raw:
            continue
        K = sl.raw[ch][ev]
        if not np.isfinite(K[m]).any() or float(np.nanstd(K[m])) < 1e-15:
            continue
        r = bootstrap_increment(K, y[ev], controls, mask[ev], n_boot=n_boot,
                                n_folds=boot_folds, seed=seed)
        obs = incremental_auroc(K, y[ev], controls, mask[ev], n_folds=n_folds, seed=seed)
        r["delta"] = float(obs["delta_auroc"])
        r["delta_t"] = obs.get("delta_t")
        r["sign_consistency"] = obs.get("delta_fold_sign_consistency")
        r["channel"] = ch
        r["control_representatives"] = ",".join(reps) + ",snapshot_index"
        rows.append(r)
    return adjudicate(rows, alpha=alpha, min_delta_t=min_delta_t)


# ---------------------------------------------------------------------- D1
def d1_report(sl, cfg, upto: int | None) -> dict:
    """Does the non-metric d = w convention change anything?"""
    if "kappa_bar" not in sl.raw or "kappa_bar_hop" not in sl.raw:
        return {"available": False}
    r = within_trajectory_spearman(sl.raw["kappa_bar"], sl.raw["kappa_bar_hop"], upto)
    y = sl.label("event").astype(int)
    from geomherd.statistics import auroc_with_bootstrap_ci
    a = auroc_with_bootstrap_ci(detect.peak_statistic(sl.scores["kappa_bar"], cfg), y, n_boot=500)
    b = auroc_with_bootstrap_ci(detect.peak_statistic(sl.scores["kappa_bar_hop"], cfg), y, n_boot=500)
    return {"available": True,
            "median_within_trajectory_spearman": float(np.nanmedian(r)),
            "auroc_similarity": float(a["auroc"]), "auroc_hop": float(b["auroc"]),
            "abs_auroc_gap": float(abs(a["auroc"] - b["auroc"]))}


# --------------------------------------------------------------------- main
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(prereg: dict, cache, content_hash, out: Path, *, prereg_sha: str | None = None,
        n_boot: int | None = None) -> dict:
    ev_cfg = prereg["evaluation"]
    fam = prereg["families"]
    out.mkdir(parents=True, exist_ok=True)

    sl = adapter.load_slate(cache, content_hash, strict_length=False)
    bw = detect.resolve_baseline_w(sl.horizon, sl.snap_stride, ev_cfg["baseline_steps"])
    cfg = detect.AlarmConfig(statistic=ev_cfg["alarm_statistic"], k_sigma=ev_cfg["k_sigma"],
                             baseline_w=bw["baseline_w"])
    calib = (np.asarray(sl.seeds) % 2 == 0)
    y = sl.label(ev_cfg["label"]).astype(int)

    sigs = sorted(set(fam["agent_layer"]) | set(fam["price_graph"]) | {fam["oracle"]})
    fr = heldout_frontier(sl, cfg, sigs, ev_cfg["far_budgets"], calib, ev_cfg["label"])
    fr.to_csv(out / "frontier_heldout.csv", index=False)

    mask = time_matched_mask(sl.tau_star, sl.horizon, bw["baseline_w"], seed=ev_cfg["seed"])
    nb = int(n_boot if n_boot is not None else ev_cfg["bootstrap"])
    common = dict(n_boot=nb, n_folds=ev_cfg["n_folds"], boot_folds=ev_cfg["boot_folds"],
                  seed=ev_cfg["seed"], upto=bw["baseline_w"],
                  block_threshold=ev_cfg["block_threshold"], alpha=ev_cfg["alpha"],
                  min_delta_t=ev_cfg["min_delta_t"])
    chans = [c for c in fam["curvature_channels"] if c in sl.raw]
    families = {"struct": fam["controls_struct"], "action": fam["controls_action"],
                "union": fam["controls_struct"] + fam["controls_action"]}
    surv = {}
    for name, ctrl in families.items():
        try:
            df = sufficiency(sl, chans, ctrl, mask, y, ~calib, **common)
        except Exception as exc:  # recorded, never silent
            df = pd.DataFrame([{"channel": "*", "survives": False,
                                "why_not": f"error: {type(exc).__name__}: {exc}"[:200]}])
        df.to_csv(out / f"sufficiency_{name}.csv", index=False)
        surv[name] = int(df["survives"].astype(bool).sum()) if len(df) else 0

    d1 = d1_report(sl, cfg, None)
    (out / "d1.json").write_text(json.dumps(d1, indent=2))

    mv = mechanism.mechanism_orientation(sl, "beta_minus", bw["baseline_w"])
    mech = {"signal": "beta_minus", "slope": float(mv.slope), "r2": float(mv.r2),
            "sign_consistency": float(mv.sign_consistency), "n_points": int(mv.n_points),
            "determined": bool(mv.determined),
            "implied_higher_is_alarm": mv.implied_higher_is_alarm, "verdict": mv.verdict}
    (out / "mechanism.json").write_text(json.dumps(mech, indent=2, default=str))

    meta = {"gate": "rb1", "utc": datetime.now(timezone.utc).isoformat(),
            "prereg_sha256": prereg_sha, "content_hash": sl.content_hash,
            "n_traces": sl.n, "n_calibration": int(calib.sum()),
            "n_evaluation": int((~calib).sum()), "baseline": bw,
            "bootstrap_used": nb, "survivors": surv}
    (out / "gate_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prereg", default="prereg/rb1.json")
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--hash", required=True, help="pin the tranche; never auto-select")
    ap.add_argument("--out", default="results_rb1/rb1_gate")
    ap.add_argument("--bootstrap", type=int, default=None,
                    help="override for smoke runs ONLY; a locked run uses the prereg value")
    a = ap.parse_args(argv)
    pr_path = Path(a.prereg)
    prereg = json.loads(pr_path.read_text())
    meta = run(prereg, a.cache, a.hash, Path(a.out), prereg_sha=sha256(pr_path),
               n_boot=a.bootstrap)
    print(json.dumps(meta, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
