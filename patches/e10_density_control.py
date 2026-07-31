"""E10 -- density-confound control for the headline curvature signal.

Answers the single strongest reviewer objection: the `density` control reaches
AUROC 0.974 while kappa_bar reaches 0.894-0.916, so "is curvature anything more
than a co-activity counter?"

Four analyses, all computed on the ALREADY-CACHED panel (geometry_payload()
excludes detector settings, so nothing is recomputed):

  1. residual AUROC   -- OLS kappa_bar ~ density, score the residual
  2. stratified AUROC -- AUROC inside density quartiles
  3. incremental fit  -- logistic(super ~ density) vs (~ density + kappa_bar)
  4. mechanism split  -- density is a scalar and cannot separate the herding
                         channel from the contagion channel; (kappa_pos, beta_minus)
                         can. This is the claim curvature should actually be making.

Drop into geomherdrepo/scripts/ and run from the repo root.

    python scripts/e10_density_control.py --cache cache/traces --op recall

Wall clock: ~15-30 min at n_boot=5000, dominated by the bootstrap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.evaluation import build_panel, score_discrimination
from geomherd.experiments.common import (
    OP_PRECISION,
    OP_RECALL,
    default_signals,
    ensure_cache,
    results_dir,
    write_json,
)
from geomherd.pipelines import ExperimentConfig
from geomherd.statistics.auroc import auroc_with_bootstrap_ci


# --------------------------------------------------------------------------- utils
def _wide(panel: pd.DataFrame, value: str = "score") -> pd.DataFrame:
    """One row per trajectory, one column per signal."""
    w = panel.pivot_table(index=["sweep_value", "seed"], columns="signal",
                          values=value, aggfunc="first")
    lab = panel.pivot_table(index=["sweep_value", "seed"], columns="signal",
                            values="supercritical", aggfunc="first")
    w["_y"] = lab.iloc[:, 0].astype(int)
    return w.dropna(subset=["_y"])


def _auroc(score, y, n_boot=5000):
    r = auroc_with_bootstrap_ci(np.asarray(score, float), np.asarray(y, int), n_boot=n_boot)
    return float(r["auroc"]), [float(c) for c in r["ci"]]


def _zscore(x):
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-12 else 1.0)


def _logistic(X, y, iters=200, lr=0.1, l2=1e-3):
    """Plain IRLS-free gradient fit -- no sklearn dependency."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (y - p) - l2 * np.r_[0.0, b[1:]]
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(X.shape[1])
        b += np.linalg.solve(H + 1e-8 * np.eye(X.shape[1]), g)
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
    ll = float(np.sum(y * np.log(np.clip(p, 1e-12, 1)) +
                      (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))))
    return b, p, ll


# ------------------------------------------------------------------- 1. residual
def residual_auroc(w, sig="kappa_bar", ctrl="density", n_boot=5000):
    """Discriminative power of the part of `sig` that density cannot explain."""
    x, d, y = w[sig].to_numpy(float), w[ctrl].to_numpy(float), w["_y"].to_numpy(int)
    A = np.column_stack([np.ones(len(d)), _zscore(d)])
    beta, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = x - A @ beta
    a_raw, ci_raw = _auroc(x, y, n_boot)
    a_res, ci_res = _auroc(resid, y, n_boot)
    a_ctl, ci_ctl = _auroc(d, y, n_boot)
    return {
        "signal": sig, "control": ctrl,
        "auroc_raw": a_raw, "auroc_raw_ci": ci_raw,
        "auroc_control": a_ctl, "auroc_control_ci": ci_ctl,
        "auroc_residual": a_res, "auroc_residual_ci": ci_res,
        "r2_signal_on_control": float(1 - resid.var() / max(x.var(), 1e-12)),
        "PASS": bool(a_res >= 0.75),
    }


# ----------------------------------------------------------------- 2. stratified
def stratified_auroc(w, sig="kappa_bar", ctrl="density", q=4, n_boot=2000):
    d, y = w[ctrl].to_numpy(float), w["_y"].to_numpy(int)
    edges = np.quantile(d, np.linspace(0, 1, q + 1))
    edges[-1] += 1e-9
    rows = []
    for i in range(q):
        m = (d >= edges[i]) & (d < edges[i + 1])
        yy = y[m]
        if m.sum() < 20 or yy.min() == yy.max():
            rows.append({"stratum": i + 1, "n": int(m.sum()), "auroc": None,
                         "note": "degenerate (single class or too few)"})
            continue
        a, ci = _auroc(w[sig].to_numpy(float)[m], yy, n_boot)
        rows.append({"stratum": i + 1, "n": int(m.sum()),
                     "density_range": [float(edges[i]), float(edges[i + 1])],
                     "n_pos": int(yy.sum()), "auroc": a, "ci": ci})
    ok = [r for r in rows if r.get("auroc") is not None]
    return {"strata": rows,
            "n_strata_above_0.70": sum(r["auroc"] >= 0.70 for r in ok),
            "PASS": bool(sum(r["auroc"] >= 0.70 for r in ok) >= 3)}


# ---------------------------------------------------------------- 3. incremental
def incremental_fit(w, sig="kappa_bar", ctrl="density", n_boot=5000):
    y = w["_y"].to_numpy(int)
    d, x = _zscore(w[ctrl].to_numpy(float)), _zscore(w[sig].to_numpy(float))
    _, p0, ll0 = _logistic(d[:, None], y)
    _, p1, ll1 = _logistic(np.column_stack([d, x]), y)
    a0, _ = _auroc(p0, y, n_boot)
    a1, _ = _auroc(p1, y, n_boot)
    lr = 2.0 * (ll1 - ll0)                       # ~ chi2(1)
    p_lr = float(np.exp(-0.5 * max(lr, 0.0)))    # survival of chi2_1 upper bound
    return {"auroc_density_only": a0, "auroc_density_plus_signal": a1,
            "delta_auc": float(a1 - a0), "LR_stat": float(lr), "p_LR_upper_bound": p_lr,
            "PASS": bool((a1 - a0) >= 0.03 and lr >= 6.63)}


# ------------------------------------------------------------------ 4. mechanism
def mechanism_separation(w, n_boot=5000):
    """The claim curvature should be making: density is one number and cannot tell
    a within-clique cascade from a between-clique bridge; the sign pair can.

    Proxy label: among supercritical trajectories, split on whether the
    contagion channel ever engaged (beta_minus above its own median).
    """
    need = {"kappa_pos_mean", "beta_minus", "density"}
    if not need.issubset(w.columns):
        return {"skipped": f"missing signals {sorted(need - set(w.columns))}"}
    sup = w[w["_y"] == 1]
    if len(sup) < 40:
        return {"skipped": "too few supercritical trajectories"}
    bm = sup["beta_minus"].to_numpy(float)
    lab = (bm > np.median(bm)).astype(int)
    out = {}
    for name, cols in [("density_only", ["density"]),
                       ("kappa_pos_only", ["kappa_pos_mean"]),
                       ("sign_pair", ["kappa_pos_mean", "beta_minus"])]:
        X = np.column_stack([_zscore(sup[c].to_numpy(float)) for c in cols])
        _, p, _ = _logistic(X, lab)
        a, ci = _auroc(p, lab, n_boot)
        out[name] = {"auroc": a, "ci": ci}
    out["PASS"] = bool(out["sign_pair"]["auroc"] - out["density_only"]["auroc"] >= 0.05)
    out["note"] = ("label is a within-supercritical proxy for bridge engagement; "
                   "report as a mechanism-separation check, NOT as regime classification")
    return out


# ----------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--results", default="results/E10_density_control")
    ap.add_argument("--op", choices=["recall", "precision"], default="recall")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--no-build", action="store_true", default=True,
                    help="never rebuild geometry -- this experiment is cache-only")
    args = ap.parse_args()

    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    op = OP_RECALL if args.op == "recall" else OP_PRECISION

    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=False)
    sigs = default_signals(traces)
    bw = cfg.alarm_rule.cusum.baseline_window
    panel = build_panel(traces, sigs, op["k_sigma"], op["h_sigma"], bw)
    w = _wide(panel)

    print(f"[E10] {len(w)} trajectories, signals present: {sorted(set(panel.signal))}")
    if "density" not in w.columns:
        raise SystemExit("density control not in cache -- rebuild with CONTROL_SIGNALS enabled")

    report = {"operating_point": op, "n_trajectories": int(len(w)),
              "signals_present": sorted(set(panel.signal))}
    report["residual"] = residual_auroc(w, n_boot=args.n_boot)
    report["stratified"] = stratified_auroc(w)
    report["incremental"] = incremental_fit(w, n_boot=args.n_boot)
    report["mechanism"] = mechanism_separation(w, n_boot=args.n_boot)

    # Free extra: Ollivier vs Forman, if afr3 was cached. Answers "why Ollivier?"
    if "afr3" in w.columns:
        a, ci = _auroc(w["afr3"].to_numpy(float), w["_y"].to_numpy(int), args.n_boot)
        report["afr3_forman"] = {"auroc": a, "ci": ci,
                                 "note": "curvature-notion ablation, currently unreported in the paper"}

    passes = [report["residual"]["PASS"], report["stratified"]["PASS"],
              report["incremental"]["PASS"]]
    report["VERDICT"] = {
        "any_discrimination_criterion_passed": bool(any(passes)),
        "mechanism_criterion_passed": bool(report["mechanism"].get("PASS", False)),
        "recommendation": (
            "Keep the AUROC claim and add the density-control table."
            if any(passes) else
            "DROP the AUROC headline. Rewrite the contribution around mechanism "
            "separation (sign decomposition), which density cannot do."),
    }

    out = results_dir("E10_density_control", str(Path(args.results).parent)) \
        if Path(args.results).parent.name else Path(args.results)
    Path(out).mkdir(parents=True, exist_ok=True)
    write_json(Path(out) / "summary.json", report)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()

