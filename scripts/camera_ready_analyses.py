#!/usr/bin/env python3
"""Camera-ready analyses promised in the AAAI-27 rebuttal, from frozen results only.

Nothing here simulates or recomputes geometry. Every number is a function of the
frozen per-trajectory panels, so the script runs in seconds and anyone can check it.

Sources
  --ba    results_rb1/before_after/E02_lead_time_cws_recall
          The submission design (w0 = 0.25, window 100, stride 10, CUSUM baseline
          10 snapshots, recall operating point k = 0.5, h = 2.0) rerun with the
          corrected code. The headline numbers of the camera-ready come from here.
  --e12   results_submission_2026-07/E12_agent_vs_price_lag
          The frozen run behind the rebuttal's same-event result (n = 108). Its
          design differs (kappa grid 0.6-1.8, stride 20) and is stated in the paper.
  --rb1   results_rb1/rb1_gate  (optional) the pre-registered per-snapshot
          sufficiency test, quoted with its own design.

Outputs (--out, default results_camera_ready/)
  discrimination.csv     whole-run and pre-event AUROC, AUPRC, precision, recall, F1, FAR
  matched_far.csv        held-out recall at matched false-alarm budgets
  density_control.json   density-residualised and incremental pre-event AUROC
  paired_timing.csv      same-event lags: agent vs price, density, order parameter
  paired_by_coupling.csv the same-event agent-vs-price lag split by kappa / kappa_c
  shewhart_vs_cusum.csv  detection delay of the two alarm maps at matched FAR
  summary.json           everything the macro emitter reads
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.detectors.cusum import OneSidedCUSUM  # noqa: E402
from geomherd.detectors.zscore import ZScoreThreshold  # noqa: E402
from geomherd.evaluation.metrics import agent_vs_price_lag  # noqa: E402
from geomherd.statistics import wilson_ci  # noqa: E402

PRICE_GRAPH = ["srinivasan", "sandhu", "lap_csad", "jiang"]
#: Signals reported in the camera-ready, with what they actually compute.
SIGNALS = {
    "kappa_bar": "all-edge mean of the signed statistic (headline)",
    "kappa_pos_mean": "mean over positive edges",
    "kappa_pos_mass": "positive-edge mass",
    "beta_minus": "negative-edge fraction",
    "kappa_bar_hop": "all-edge mean, hop (shortest-path) metric",
    "density": "graph density (control)",
    "act_collision": "action collision probability (graph-free control)",
    "order_param": "order-parameter oracle (control)",
    "aa_mi": "AA-MI (control)",
    "srinivasan": "price graph: Ricci flow with surgery",
    "sandhu": "price graph: Ollivier-Ricci on correlation distance",
    "lap_csad": "price graph: Laplacian-energy-like measure",
    "jiang": "co-exceedance proxy",
    "samal_forman": "price graph: Forman (submitted 'Sandhu')",
    "orc_corr_mean": "price graph: ORC mean (submitted 'Srinivasan')",
    "csad_cck": "CSAD (CCK)",
    "lsv": "LSV",
    "scheffer": "Scheffer CSD",
}
BUDGETS = (0.05, 0.10, 0.20)


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def _ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


# ----------------------------------------------------------------- discrimination
def discrimination(panel: pd.DataFrame, summary: dict) -> pd.DataFrame:
    by = {r["signal"]: r for r in summary["per_method"]}
    rows = []
    for sig, what in SIGNALS.items():
        if sig not in by:
            continue
        r = by[sig]
        d = panel[panel.signal == sig]
        ev = d[d.has_event.astype(bool)]
        sub = d[~d.supercritical.astype(bool)]
        tp = int((ev.lead_positive > 0).sum())       # alarm strictly before the event
        fp = int(sub.fired.astype(bool).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / len(ev) if len(ev) else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
        y = d.supercritical.astype(int).to_numpy()
        s = d.score.fillna(0).to_numpy()
        pre = d.dropna(subset=["score_pre"])
        rows.append({
            "signal": sig, "what": what, "direction": d.direction.iloc[0],
            "auroc_whole_run": r["auroc_score"], "auroc_whole_run_lo": r["auroc_ci_lo"],
            "auroc_whole_run_hi": r["auroc_ci_hi"],
            "auroc_pre_event": r.get("auroc_pre_event"),
            "auroc_pre_event_lo": r.get("auroc_pre_event_ci_lo"),
            "auroc_pre_event_hi": r.get("auroc_pre_event_ci_hi"),
            "auprc_whole_run": _ap(y, s),
            "auprc_pre_event": _ap(pre.supercritical.astype(int), pre.score_pre),  # regime label, as captioned
            "prevalence": float(y.mean()),
            "recall": rec, "far": r["far"], "precision": prec, "f1": f1,
            "balanced_accuracy": (rec + 1 - r["far"]) / 2,
            "median_lead": r.get("median_lead"), "lead_lo": r.get("lead_ci_lo"),
            "lead_hi": r.get("lead_ci_hi"), "lead_reportable": r.get("lead_reportable"),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------- matched FAR
def _pre_scores(panel, sig):
    d = panel[panel.signal == sig].dropna(subset=["score_pre"])
    pos = d[d.has_event.astype(bool)]
    neg = d[~d.supercritical.astype(bool)]
    return pos, neg


def matched_far(panel: pd.DataFrame) -> pd.DataFrame:
    """Recall at a false-alarm budget set on held-out runs.

    An alarm fires before the cut exactly when the pre-cut excursion score exceeds
    the threshold, so recall at a budget is read off ``score_pre``. Thresholds come
    from the subcritical runs with even seeds; recall and the realised FAR are
    scored on odd seeds only. Lead at a matched budget needs the alarm time under
    the new threshold, i.e. the traces, and is produced by the frontier on the
    geometry cache (see README).
    """
    rows = []
    combos = {s: [s] for s in SIGNALS if s in set(panel.signal)}
    combos["density+kappa_bar"] = ["density", "kappa_bar"]
    for name, parts in combos.items():
        frames = []
        for s in parts:
            pos, neg = _pre_scores(panel, s)
            frames.append((pos.set_index(["sweep_value", "seed"]).score_pre.rename(s),
                           neg.set_index(["sweep_value", "seed"]).score_pre.rename(s)))
        P = pd.concat([f[0] for f in frames], axis=1).dropna()
        N = pd.concat([f[1] for f in frames], axis=1).dropna()
        if len(parts) > 1:
            # fit the combination on the calibration half (even seeds) only
            from sklearn.linear_model import LogisticRegression
            ev = lambda X: X[X.index.get_level_values("seed") % 2 == 0]  # noqa: E731
            Xtr = np.log1p(pd.concat([ev(P), ev(N)]).clip(lower=0))
            ytr = np.r_[np.ones(len(ev(P))), np.zeros(len(ev(N)))]
            m = LogisticRegression().fit(Xtr, ytr)
            p_s = pd.Series(m.decision_function(np.log1p(P.clip(lower=0))), index=P.index)
            n_s = pd.Series(m.decision_function(np.log1p(N.clip(lower=0))), index=N.index)
        else:
            p_s, n_s = P.iloc[:, 0], N.iloc[:, 0]
        cal = n_s[n_s.index.get_level_values("seed") % 2 == 0]
        n_ev = n_s[n_s.index.get_level_values("seed") % 2 == 1]
        p_ev = p_s[p_s.index.get_level_values("seed") % 2 == 1]
        for b in BUDGETS:
            h = float(np.quantile(cal, 1 - b))
            k = int((p_ev > h).sum())
            lo, hi = wilson_ci(k, len(p_ev))
            rows.append({"signal": name, "budget": b, "threshold": h,
                         "far_realised": float((n_ev > h).mean()),
                         "recall": k / len(p_ev), "recall_lo": lo, "recall_hi": hi,
                         "n_eval_events": len(p_ev), "n_eval_negatives": len(n_ev),
                         "n_calibration_negatives": len(cal)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------- density control
def density_control(panel: pd.DataFrame, rb1_gate: Path | None) -> dict:
    """Does the curvature score carry anything beyond graph density?

    Trajectory level, on the same run: (i) AUROC of the curvature pre-event score
    after regressing out the density pre-event score, (ii) held-out AUROC of
    density alone against density plus curvature. The per-snapshot test with the
    pre-registered survival rule lives in the rb1 gate and is quoted beside it.
    """
    from sklearn.linear_model import LinearRegression, LogisticRegression
    out = {}
    for sig in ("kappa_bar", "kappa_pos_mean", "kappa_bar_hop"):
        parts = {}
        for s in (sig, "density"):
            d = panel[panel.signal == s].dropna(subset=["score_pre"])
            d = d[d.has_event.astype(bool) | ~d.supercritical.astype(bool)]
            parts[s] = d.set_index(["sweep_value", "seed"])[["score_pre"]].rename(columns={"score_pre": s})
            lab = d.set_index(["sweep_value", "seed"]).has_event.astype(int).rename("y")
        X = pd.concat([parts[sig], parts["density"], lab], axis=1).dropna()
        x = np.log1p(X[[sig, "density"]].clip(lower=0))
        resid = x[sig] - LinearRegression().fit(x[["density"]], x[sig]).predict(x[["density"]])
        even = X.index.get_level_values("seed") % 2 == 0
        a_d = LogisticRegression().fit(x.loc[even, ["density"]], X.y[even])
        a_b = LogisticRegression().fit(x.loc[even, ["density", sig]], X.y[even])
        auc_d = _auc(X.y[~even], a_d.decision_function(x.loc[~even, ["density"]]))
        auc_b = _auc(X.y[~even], a_b.decision_function(x.loc[~even, ["density", sig]]))
        out[sig] = {"auroc_pre_event": _auc(X.y, x[sig]),
                    "auroc_pre_event_density": _auc(X.y, x["density"]),
                    "auroc_residual_on_density": _auc(X.y, resid),
                    "heldout_auroc_density_only": auc_d,
                    "heldout_auroc_density_plus_signal": auc_b,
                    "heldout_increment": auc_b - auc_d,
                    "corr_with_density": float(np.corrcoef(x[sig], x["density"])[0, 1]),
                    "n": int(len(X))}
    if rb1_gate and (rb1_gate / "sufficiency_struct.csv").exists():
        s = pd.read_csv(rb1_gate / "sufficiency_struct.csv")
        s = s[s.channel.isin(["kappa_bar", "kappa_pos_mean", "kappa_bar_hop"])]
        out["rb1_per_snapshot"] = s[["channel", "delta", "lo", "hi", "p_holm", "survives",
                                     "control_representatives"]].to_dict(orient="records")
        a = pd.read_csv(rb1_gate / "sufficiency_action.csv")
        a = a[a.channel.isin(["kappa_bar", "kappa_pos_mean", "kappa_bar_hop"])]
        out["rb1_per_snapshot_action"] = a[["channel", "delta", "lo", "hi", "p_holm", "survives",
                                            "control_representatives"]].to_dict(orient="records")
    return out


# ---------------------------------------------------------- paired timing
def _lag(panel, agent, others, label, source):
    r = agent_vs_price_lag(panel, agent, others, n_boot=10000)
    return {"source": source, "agent": agent, "comparator": label,
            "comparator_signals": "+".join(others), "n_paired": r["n_paired"],
            "median_lag": r["median_lag"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
            "frac_agent_first": r["frac_agent_first"], "p_value": r["p_value"],
            **{f"audit_{k}": v for k, v in r["audit"].items()}}


def paired_timing(ba: pd.DataFrame, e12: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    if e12 is not None:
        rows.append(_lag(e12, "kappa_bar", PRICE_GRAPH, "earliest price-side alarm", "E12 (rebuttal)"))
    rows.append(_lag(ba, "kappa_bar", PRICE_GRAPH, "earliest price-side alarm", "before_after"))
    rows.append(_lag(ba, "kappa_bar", ["density"], "graph density", "before_after"))
    rows.append(_lag(ba, "kappa_bar", ["order_param"], "order-parameter oracle", "before_after"))
    rows.append(_lag(ba, "density", PRICE_GRAPH, "earliest price-side alarm", "before_after"))
    by = []
    for src, p in (("E12 (rebuttal)", e12), ("before_after", ba)):
        if p is None:
            continue
        for v, g in p.groupby("sweep_value"):
            if not g.supercritical.astype(bool).any():
                continue
            r = _lag(g, "kappa_bar", PRICE_GRAPH, "earliest price-side alarm", src)
            r["kappa_over_kc"] = v
            by.append(r)
    return pd.DataFrame(rows), pd.DataFrame(by)


# --------------------------------------------------- CUSUM vs Shewhart (synthetic)
def shewhart_vs_cusum(n_paths=2000, T=200, cp=100, slope=0.02, bw=20, far=0.10, seed=0):
    """Textbook scalar benchmark: unit Gaussian noise, linear mean drift after cp.

    Both alarm maps use the repository's detectors with a ``bw``-sample baseline.
    Each threshold is set so that ``far`` of the null paths alarm, then the median
    delay after the change point is read on the drift paths.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    null = rng.standard_normal((n_paths, T))
    drift = rng.standard_normal((n_paths, T)) + np.where(t >= cp, slope * (t - cp), 0.0)

    def stats(det, X):
        return np.vstack([det.__class__(**det.kw).detect(x).statistic_trace for x in X])

    cus = OneSidedCUSUM(direction="up", baseline_window=bw, k_sigma=0.5, h_sigma=1e9)
    cus.kw = dict(direction="up", baseline_window=bw, k_sigma=0.5, h_sigma=1e9)
    zs = ZScoreThreshold(direction="up", baseline_window=bw, z_thresh=1e9)
    zs.kw = dict(direction="up", baseline_window=bw, z_thresh=1e9)
    rows = []
    for name, det in (("CUSUM (k=0.5)", cus), ("Shewhart z-score", zs)):
        S0, S1 = stats(det, null), stats(det, drift)
        peak0 = S0[:, bw:].max(axis=1)
        h = float(np.quantile(peak0, 1 - far))
        first = np.where((S1[:, bw:] > h).any(axis=1), (S1[:, bw:] > h).argmax(axis=1) + bw, -1)
        hit = first >= cp
        rows.append({"detector": name, "threshold": h, "far_realised": float((peak0 > h).mean()),
                     "detected_after_cp": float(hit.mean()),
                     "false_alarm_before_cp": float(((first >= 0) & (first < cp)).mean()),
                     "median_delay": float(np.median(first[hit] - cp)) if hit.any() else float("nan"),
                     "n_paths": n_paths, "slope_per_step": slope, "baseline_window": bw})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ba", default="results_rb1/before_after/E02_lead_time_cws_recall")
    ap.add_argument("--e12", default="results_submission_2026-07/E12_agent_vs_price_lag")
    ap.add_argument("--rb1", default="results_rb1/rb1_gate")
    ap.add_argument("--out", default="results_camera_ready")
    a = ap.parse_args(argv)
    ba_dir, out = ROOT / a.ba, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    summary = json.loads((ba_dir / "summary.json").read_text())
    panel = pd.read_csv(ba_dir / "per_trajectory.csv")
    e12p = ROOT / a.e12 / "per_trajectory_recall.csv"
    e12 = pd.read_csv(e12p) if e12p.exists() else None

    disc = discrimination(panel, summary)
    mfar = matched_far(panel)
    dens = density_control(panel, ROOT / a.rb1)
    pt, pbc = paired_timing(panel, e12)
    sw = shewhart_vs_cusum()

    disc.to_csv(out / "discrimination.csv", index=False)
    mfar.to_csv(out / "matched_far.csv", index=False)
    (out / "density_control.json").write_text(json.dumps(dens, indent=2))
    pt.to_csv(out / "paired_timing.csv", index=False)
    pbc.to_csv(out / "paired_by_coupling.csv", index=False)
    sw.to_csv(out / "shewhart_vs_cusum.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "sources": {"before_after": a.ba, "e12": a.e12, "rb1_gate": a.rb1},
        "runway": summary.get("runway"), "operating_point": summary.get("operating_point"),
        "discrimination": disc.to_dict(orient="records"),
        "matched_far": mfar.to_dict(orient="records"),
        "density_control": dens,
        "paired_timing": pt.to_dict(orient="records"),
        "paired_by_coupling": pbc.to_dict(orient="records"),
        "shewhart_vs_cusum": sw.to_dict(orient="records"),
    }, indent=2, default=float))
    print(f"wrote {out}/: discrimination, matched_far, density_control, paired_timing, "
          f"paired_by_coupling, shewhart_vs_cusum, summary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
