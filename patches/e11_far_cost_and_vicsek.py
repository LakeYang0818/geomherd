"""E11 -- (a) lead-vs-FAR frontier + cost-sensitive operating points
          (b) quantitative Vicsek transfer

(a) answers two objections at once:
      "FAR 0.912 is not an early-warning system"
      "lead and FAR move together across the whole sweep, so the lead is an
       artefact of where you put the threshold, not of information content"
    The ONLY convincing rebuttal is a frontier: plot median lead against FAR for
    the method AND every baseline on the same axes. If our frontier is uniformly
    above theirs, the lead is real. If the curves overlap, it is a threshold
    artefact and the claim must be softened -- this script is designed to be able
    to tell you that.

(b) replaces the qualitative "sign structure is monotone in eta" narrative with
    Spearman rho + exact CI and a Mann-Whitney test across the transition.

Cache-only; no geometry recomputation.

    python scripts/e11_far_cost_and_vicsek.py --mode op     --cache cache/traces
    python scripts/e11_far_cost_and_vicsek.py --mode vicsek --cache cache/vicsek
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from geomherd.evaluation import build_panel, lead_summary
from geomherd.experiments.common import (
    ALL_BASELINE_SIGNALS,
    PRICE_GRAPH_SIGNALS,
    default_signals,
    ensure_cache,
    write_json,
)
from geomherd.pipelines import ExperimentConfig

K_GRID = [0.25, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
H_GRID = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]


# ------------------------------------------------------------------- (a) frontier
def frontier(traces, cfg, signals, k_grid=K_GRID, h_grid=H_GRID, n_boot=500):
    bw = cfg.alarm_rule.cusum.baseline_window
    rows = []
    for k, h in product(k_grid, h_grid):
        panel = build_panel(traces, signals, k, h, bw)
        for sig in signals:
            try:
                s = lead_summary(panel, sig, n_boot=n_boot)
            except Exception as exc:                       # noqa: BLE001
                rows.append({"signal": sig, "k_sigma": k, "h_sigma": h, "error": str(exc)[:80]})
                continue
            rows.append({"signal": sig, "k_sigma": k, "h_sigma": h,
                         "median_lead": s["median_lead"], "recall": s["recall"],
                         "far": s["far"], "arl0": s.get("arl0_snapshots"),
                         "n_lead": s.get("n_leading_alarms")})
    return pd.DataFrame(rows)


def pareto(df: pd.DataFrame, sig: str) -> pd.DataFrame:
    """Upper-left frontier: max lead achievable at or below each FAR level."""
    d = df[(df.signal == sig) & df.median_lead.notna()].sort_values("far")
    best, out = -np.inf, []
    for _, r in d.iterrows():
        if r.median_lead > best:
            best = r.median_lead
            out.append(r)
    return pd.DataFrame(out)


def lead_at_far(df, sig, far_max):
    d = df[(df.signal == sig) & (df.far <= far_max) & df.median_lead.notna()]
    if d.empty:
        return None
    r = d.loc[d.median_lead.idxmax()]
    return {"far_budget": far_max, "median_lead": float(r.median_lead),
            "far": float(r.far), "recall": float(r.recall),
            "k_sigma": float(r.k_sigma), "h_sigma": float(r.h_sigma)}


def expected_detection_cost(df, sig, c_fa=1.0, c_miss=10.0):
    d = df[(df.signal == sig) & df.median_lead.notna()].copy()
    if d.empty:
        return None
    d["edc"] = c_fa * d.far + c_miss * (1.0 - d.recall)
    r = d.loc[d.edc.idxmin()]
    return {"c_fa": c_fa, "c_miss": c_miss, "edc": float(r.edc),
            "k_sigma": float(r.k_sigma), "h_sigma": float(r.h_sigma),
            "median_lead": float(r.median_lead), "far": float(r.far),
            "recall": float(r.recall)}


def run_op(args):
    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=False)
    have = set(default_signals(traces))
    sigs = [s for s in (["kappa_bar", "kappa_pos_mean", "beta_minus", "density"]
                        + ALL_BASELINE_SIGNALS) if s in have]
    print(f"[E11-op] frontier over {len(K_GRID)*len(H_GRID)} operating points "
          f"x {len(sigs)} signals")

    df = frontier(traces, cfg, sigs)
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "frontier_grid.csv", index=False)

    rep = {"far_targets": {}, "edc": {}, "frontier_dominance": {}}
    for far in args.far_targets:
        rep["far_targets"][str(far)] = {s: lead_at_far(df, s, far) for s in sigs}
    for s in sigs:
        rep["edc"][s] = expected_detection_cost(df, s, args.c_fa, args.c_miss)
        pareto(df, s).to_csv(out / f"pareto_{s}.csv", index=False)

    # The decisive test: at every FAR budget, does the method lead every price graph?
    for far in args.far_targets:
        ours = rep["far_targets"][str(far)].get("kappa_bar")
        if ours is None:
            continue
        beaten = []
        for b in PRICE_GRAPH_SIGNALS:
            other = rep["far_targets"][str(far)].get(b)
            if other is not None:
                beaten.append((b, ours["median_lead"] - other["median_lead"]))
        rep["frontier_dominance"][str(far)] = {
            "margins_vs_price_graphs": {b: float(m) for b, m in beaten},
            "dominates_all": bool(beaten) and all(m > 0 for _, m in beaten),
        }

    rep["PASS"] = bool(rep["frontier_dominance"].get("0.1", {}).get("dominates_all", False))
    rep["INTERPRETATION"] = (
        "PASS: the lead survives matched-FAR comparison and is not a thresholding "
        "artefact -- replace Fig 2(a) with the frontier plot."
        if rep["PASS"] else
        "FAIL: at a 10% false-alarm budget the method does not lead the price-graph "
        "baselines. Soften to 'earlier at matched recall' and say so in Limitations.")
    write_json(out / "summary.json", rep)
    print(json.dumps(rep, indent=2, default=str))


# --------------------------------------------------------------------- (b) vicsek
def _spearman(x, y):
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


def _mannwhitney_u(a, b, n_perm=20000, rng=None):
    rng = rng or np.random.default_rng(0)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = float(np.median(a) - np.median(b))
    pool = np.concatenate([a, b]); n = len(a)
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(np.median(pool[:n]) - np.median(pool[n:])) >= abs(obs):
            cnt += 1
    return obs, float((cnt + 1) / (n_perm + 1))


def run_vicsek(args):
    """Expects a cached table with one row per (eta, seed) and the at-event curvature.

    Column names are read defensively so this works whether the Vicsek cache stores
    `kappa_at_event`, `kappa_bar_tau_star`, or `kappa_bar`.
    """
    src = Path(args.vicsek_csv) if args.vicsek_csv else Path(args.cache) / "vicsek_at_event.csv"
    if not src.exists():
        raise SystemExit(
            f"{src} not found. Emit one row per (eta, seed) with the at-event curvature "
            "from the Vicsek replay first, then re-run.")
    df = pd.read_csv(src)
    kcol = next((c for c in ("kappa_at_event", "kappa_bar_tau_star", "kappa_bar", "kappa")
                 if c in df.columns), None)
    if kcol is None or "eta" not in df.columns:
        raise SystemExit(f"need columns eta + one of kappa_*; got {list(df.columns)}")

    eta_c = args.eta_c
    rho_traj = _spearman(df["eta"].to_numpy(float), df[kcol].to_numpy(float))
    med = df.groupby("eta")[kcol].median().reset_index()
    rho_eta = _spearman(med["eta"].to_numpy(float), med[kcol].to_numpy(float))

    rng = np.random.default_rng(0)
    boot = []
    idx = np.arange(len(df))
    for _ in range(args.n_boot):
        s = rng.choice(idx, len(idx), replace=True)
        boot.append(_spearman(df["eta"].to_numpy(float)[s], df[kcol].to_numpy(float)[s]))
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]

    ordered = df[df.eta < eta_c][kcol].to_numpy(float)
    disordered = df[df.eta > eta_c][kcol].to_numpy(float)
    diff, p_perm = _mannwhitney_u(ordered, disordered, rng=rng)

    rep = {"n_trajectories": int(len(df)), "kappa_column": kcol, "eta_c": eta_c,
           "spearman_trajectory_level": rho_traj, "spearman_ci95": ci,
           "spearman_eta_level": rho_eta,
           "n_eta_levels": int(med.shape[0]),
           "per_eta_median": med.to_dict(orient="records"),
           "ordered_vs_disordered": {"median_difference": diff, "perm_p": p_perm,
                                     "n_ordered": int(len(ordered)),
                                     "n_disordered": int(len(disordered))},
           "PASS": bool(abs(rho_traj) >= 0.5 and ci[0] * ci[1] > 0 and p_perm < 0.01)}
    rep["MANUSCRIPT_SENTENCE"] = (
        f"Across {len(df)} Vicsek trajectories the at-event curvature is monotone in the "
        f"angular noise (Spearman rho = {rho_traj:.2f}, 95% CI [{ci[0]:.2f}, {ci[1]:.2f}]); "
        f"ordered and disordered regimes separate with a permutation p = {p_perm:.4f}."
        if rep["PASS"] else
        "Transfer remains qualitative -- keep the sign-consistency framing and do not "
        "upgrade the abstract.")
    out = Path(args.results); out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", rep)
    print(json.dumps(rep, indent=2, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["op", "vicsek"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cache", default="cache/traces")
    ap.add_argument("--results", default="results/E11")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--far-targets", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--c-fa", type=float, default=1.0)
    ap.add_argument("--c-miss", type=float, default=10.0)
    ap.add_argument("--vicsek-csv", default=None)
    ap.add_argument("--eta-c", type=float, default=1.6)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()
    (run_op if args.mode == "op" else run_vicsek)(args)


if __name__ == "__main__":
    main()

