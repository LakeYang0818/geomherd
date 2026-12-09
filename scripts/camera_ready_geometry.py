#!/usr/bin/env python3
"""Camera-ready numbers that need curvature traces, recomputed without the cache.

Two parts, both on the submission design (400 runs, config_submission.yaml):

lead      Lead time at a matched false-alarm budget. Thresholds are the ones that
          `camera_ready_analyses.py` set on even-seed subcritical runs
          (results_camera_ready/matched_far.csv); this part re-simulates the
          odd-seed runs with an event, rebuilds the series up to the event, checks
          that the pre-event CUSUM peak equals the frozen panel's `score_pre`, and
          records when each detector first crosses its threshold. Signals:
          kappa_bar (d = w), density, order-parameter oracle, and the three
          price-graph detectors.

variants  Pre-event AUROC (events against non-events, same time-matched cuts as
          the panel) for the edge statistic under d = 1 - w and d = -log w
          (geodesic lengths) and on chance-adjusted agreement edges, on all 400
          runs. Graph density on the binary kernel is recomputed as a check
          against the frozen panel.

    python scripts/camera_ready_geometry.py lead --workers 2
    python scripts/camera_ready_geometry.py lead-extra --workers 2
    python scripts/camera_ready_geometry.py variants --workers 2
    python scripts/camera_ready_geometry.py summarise

Per-run arrays go to <out>/lead/ and <out>/variants/ (a rerun skips finished
runs); `summarise` writes <out>/../matched_far_lead.csv and
<out>/../metric_variants.csv. About 10 minutes (lead) and 75 minutes (variants)
on two cores.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.baselines import get as get_baseline  # noqa: E402
from geomherd.evaluation.orientation import direction_for  # noqa: E402
from geomherd.evaluation.panel import cusum_trace  # noqa: E402
from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph  # noqa: E402
from geomherd.geometry.components import structure_scalars  # noqa: E402
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature  # noqa: E402
from geomherd.geometry.sign_decomposition import SignDecompositionConfig, spectrum_scalars  # noqa: E402
from geomherd.pipelines import ExperimentConfig  # noqa: E402
from geomherd.pipelines.trajectory import AGENT_GRAPH_KEYS, oracle_signals, simulate  # noqa: E402
from geomherd.signals.action_marginal import action_marginal_scalars  # noqa: E402
from geomherd.statistics.auroc import auroc_with_bootstrap_ci  # noqa: E402

CFG = ROOT / "experiments/E02_lead_time_cws_recall/config_submission.yaml"
PANEL = ROOT / "results_rb1/before_after/E02_lead_time_cws_recall/per_trajectory.csv"
MATCHED = ROOT / "results_camera_ready/matched_far.csv"
K_SIGMA, BASELINE = 0.5, 10          # recall operating point of the frozen panel
PRICE = ("sandhu", "srinivasan", "lap_csad")
LEAD_SIGNALS = ("kappa_bar", "density", "order_param") + PRICE
OTHER = ("jiang", "csad_cck", "lsv", "scheffer", "aa_mi")
EXTRA_SIGNALS = ("kappa_bar_hop", "act_collision") + OTHER
VARIANTS = ("kappa_one_minus_w", "kappa_neg_log_w", "kappa_chance", "density_chance",
            "density")

_STATE: dict = {}


def _setup():
    if _STATE:
        return _STATE
    cfg = ExperimentConfig.load(CFG)
    a = cfg.alarm_rule
    ag = AgentGraphConfig(**{k: getattr(a.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    ag_chance = AgentGraphConfig(**{**{k: getattr(a.agent_graph, k) for k in AGENT_GRAPH_KEYS},
                                    "edge_weight": "chance_adjusted"})
    mk = lambda m: OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,  # noqa: E731
                                          sinkhorn_reg=a.curvature.sinkhorn_reg,
                                          sinkhorn_max_iter=a.curvature.sinkhorn_max_iter,
                                          metric=m)
    _STATE.update(cfg=cfg, a=a, ag=ag, ag_chance=ag_chance,
                  orc={m: mk(m) for m in ("similarity", "one_minus_w", "neg_log_w", "hop")},
                  scfg=SignDecompositionConfig(a.sign_decomposition.kappa_plus,
                                               a.sign_decomposition.kappa_minus))
    return _STATE


def _kbar(orc, W, scfg) -> float:
    K = orc.compute(W)
    v = K[np.triu_indices(W.shape[0], 1)]
    return float(spectrum_scalars(v[np.isfinite(v)], scfg)["kappa_bar"])


def _snap_times(T: int, window: int, step: int) -> np.ndarray:
    return np.arange(window, T + 1, step, dtype=int)


def lead_run(job):
    sv, seed, cut, path = job
    S = _setup()
    a, ag = S["a"], S["ag"]
    out = simulate(S["cfg"], sv, seed)
    A = out.actions
    times = _snap_times(A.shape[0], ag.window, a.snap_every)
    kb, dens = [], []
    for t in times[:cut]:
        W = build_agent_graph(A[t - ag.window:t], ag)
        kb.append(_kbar(S["orc"]["similarity"], W, S["scfg"]))
        dens.append(structure_scalars(W, ag.min_component)["density"])
    ctx = {"actions": A, "returns": out.returns, "trades": out.trades,
           "window": ag.window, "snap_every": a.snap_every,
           "corr_threshold": a.corr_graph.threshold, "curv_method": a.curvature.method,
           "alpha": a.curvature.alpha}
    arrs = {"kappa_bar": np.asarray(kb), "density": np.asarray(dens),
            "order_param": oracle_signals(out.order_parameter, times, ag.window)["order_param"]}
    for name in PRICE:
        arrs[name] = np.asarray(get_baseline(name).fn(ctx), dtype=float)
    ev = out.event_time(S["cfg"].substrate.theta_event)
    np.savez(path, times=times, event_t=ev, cut=cut, **arrs)
    return path


def lead_extra_run(job):
    """The remaining detectors of the matched-FAR table, on the same runs as `lead_run`."""
    sv, seed, cut, path = job
    S = _setup()
    a, ag = S["a"], S["ag"]
    out = simulate(S["cfg"], sv, seed)
    A = out.actions
    times = _snap_times(A.shape[0], ag.window, a.snap_every)
    hop, coll = [], []
    for t in times[:cut]:
        W = build_agent_graph(A[t - ag.window:t], ag)
        hop.append(_kbar(S["orc"]["hop"], W, S["scfg"]))
        coll.append(action_marginal_scalars(A[t - ag.window:t], ag.null_action)["act_collision"])
    ctx = {"actions": A, "returns": out.returns, "trades": out.trades,
           "window": ag.window, "snap_every": a.snap_every,
           "corr_threshold": a.corr_graph.threshold, "curv_method": a.curvature.method,
           "alpha": a.curvature.alpha}
    arrs = {"kappa_bar_hop": np.asarray(hop), "act_collision": np.asarray(coll)}
    for name in OTHER:
        arrs[name] = np.asarray(get_baseline(name).fn(ctx), dtype=float)
    np.savez(path, times=times, cut=cut, **arrs)
    return path


def variant_run(job):
    sv, seed, cut, path = job
    S = _setup()
    a, ag = S["a"], S["ag"]
    out = simulate(S["cfg"], sv, seed)
    A = out.actions
    times = _snap_times(A.shape[0], ag.window, a.snap_every)
    rec = {k: [] for k in VARIANTS}
    for t in times[:cut]:
        Wb = build_agent_graph(A[t - ag.window:t], ag)
        rec["kappa_one_minus_w"].append(_kbar(S["orc"]["one_minus_w"], Wb, S["scfg"]))
        rec["kappa_neg_log_w"].append(_kbar(S["orc"]["neg_log_w"], Wb, S["scfg"]))
        rec["density"].append(structure_scalars(Wb, ag.min_component)["density"])
        Wc = build_agent_graph(A[t - ag.window:t], S["ag_chance"])
        rec["kappa_chance"].append(_kbar(S["orc"]["similarity"], Wc, S["scfg"]))
        rec["density_chance"].append(structure_scalars(Wc, ag.min_component)["density"])
    ev = out.event_time(S["cfg"].substrate.theta_event)
    np.savez(path, times=times, event_t=ev, cut=cut,
             **{k: np.asarray(v, dtype=float) for k, v in rec.items()})
    return path


def _runs() -> pd.DataFrame:
    p = pd.read_csv(PANEL)
    r = p[p.signal == "kappa_bar"][["sweep_value", "seed", "event_t", "has_event",
                                    "supercritical", "cut_snapshots", "score_pre"]].copy()
    r["cut"] = r.cut_snapshots.astype(int)
    return r


def _pool(fn, jobs, workers):
    jobs = [j for j in jobs if not Path(j[3]).exists()]
    print(f"{len(jobs)} runs to compute", flush=True)
    if not jobs:
        return
    if workers <= 1:
        for i, j in enumerate(jobs, 1):
            fn(j)
            print(f"{i}/{len(jobs)}", flush=True)
        return
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(fn, jobs), 1):
            if i % 5 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)


def _name(sv, seed):
    return f"k{sv:g}_s{int(seed):03d}.npz"


def cmd_lead(out: Path, workers: int):
    d = out / "lead"
    d.mkdir(parents=True, exist_ok=True)
    r = _runs()
    r = r[r.has_event & (r.seed % 2 == 1) & r.score_pre.notna()]
    jobs = [(float(x.sweep_value), int(x.seed), int(x.cut), str(d / _name(x.sweep_value, x.seed)))
            for x in r.itertuples()]
    _pool(lead_run, jobs, workers)


def cmd_lead_extra(out: Path, workers: int):
    d = out / "lead_extra"
    d.mkdir(parents=True, exist_ok=True)
    r = _runs()
    r = r[r.has_event & (r.seed % 2 == 1) & r.score_pre.notna()]
    jobs = [(float(x.sweep_value), int(x.seed), int(x.cut), str(d / _name(x.sweep_value, x.seed)))
            for x in r.itertuples()]
    _pool(lead_extra_run, jobs, workers)


def cmd_variants(out: Path, workers: int):
    d = out / "variants"
    d.mkdir(parents=True, exist_ok=True)
    r = _runs()
    r = r[r.cut > BASELINE].sort_values(["seed", "sweep_value"])   # interleave levels
    jobs = [(float(x.sweep_value), int(x.seed), int(x.cut), str(d / _name(x.sweep_value, x.seed)))
            for x in r.itertuples()]
    _pool(variant_run, jobs, workers)


def _cusum(x, signal):
    x = np.asarray(x, dtype=float)
    if direction_for(signal) == "down":
        x = -x
    return cusum_trace(x, BASELINE, K_SIGMA)[0]


def summarise_lead(out: Path) -> pd.DataFrame:
    p = pd.read_csv(PANEL)
    mf = pd.read_csv(MATCHED)
    files = sorted((out / "lead").glob("*.npz"))
    rows, checks = [], []
    per = {}
    for f in files:
        z = dict(np.load(f))
        fx = out / "lead_extra" / f.name
        if fx.exists():
            z.update({k: v for k, v in np.load(fx).items() if k in EXTRA_SIGNALS})
        sv, seed = float(f.stem.split("_")[0][1:]), int(f.stem.split("_s")[1])
        cut, ev, times = int(z["cut"]), int(z["event_t"]), z["times"]
        for s in [x for x in LEAD_SIGNALS + EXTRA_SIGNALS if x in z]:
            # Whole stored series: the panel's fallback scale for a flat baseline is
            # the std of the whole series, and the price-graph series are stored in
            # full. kappa_bar and density are stored up to the cut only; their
            # baselines are never flat on this design, so the scale is the same.
            S = _cusum(z[s], s)
            pre = float(S[BASELINE:cut].max())
            fro = p[(p.signal == s) & (p.sweep_value == sv) & (p.seed == seed)].score_pre
            frozen = float(fro.iloc[0]) if len(fro) else np.nan
            checks.append({"signal": s, "sweep_value": sv, "seed": seed, "score_pre": pre,
                           "score_pre_frozen": frozen,
                           "match": bool(np.isclose(pre, frozen, rtol=1e-6, atol=1e-9))})
            per[(s, sv, seed)] = (S, cut, ev, times)
    ck = pd.DataFrame(checks)
    for s in LEAD_SIGNALS + EXTRA_SIGNALS:
        for b in sorted(mf.budget.unique()):
            m = mf[(mf.signal == s) & (mf.budget == b)]
            if not len(m):
                continue
            thr = float(m.threshold.iloc[0])
            leads = []
            for (sig, sv, seed), (S, cut, ev, times) in per.items():
                if sig != s:
                    continue
                hit = np.flatnonzero(S[BASELINE:cut] > thr)
                leads.append(float(ev - times[BASELINE + hit[0]]) if hit.size else 0.0)
            leads = np.asarray(leads)
            det = leads[leads > 0]
            rows.append({"signal": s, "budget": float(b), "threshold": thr,
                         "n_events": int(leads.size), "n_detected": int(det.size),
                         "recall": det.size / leads.size if leads.size else np.nan,
                         "recall_frozen": float(m.recall.iloc[0]),
                         "censored_mean_lead_steps": float(leads.mean()) if leads.size else np.nan,
                         "median_lead_detected": float(np.median(det)) if det.size else np.nan,
                         "q25_lead_detected": float(np.quantile(det, 0.25)) if det.size else np.nan,
                         "q75_lead_detected": float(np.quantile(det, 0.75)) if det.size else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(out.parent / "matched_far_lead.csv", index=False)
    ck.to_csv(out / "lead_score_pre_check.csv", index=False)
    print("score_pre reproduced:", ck.groupby("signal").match.agg(["sum", "size"]).to_dict("index"))
    return res


def summarise_variants(out: Path) -> pd.DataFrame:
    r = _runs().set_index(["sweep_value", "seed"])
    p = pd.read_csv(PANEL)
    dens_frozen = p[p.signal == "density"].set_index(["sweep_value", "seed"]).score_pre
    files = sorted((out / "variants").glob("*.npz"))
    recs = []
    for f in files:
        z = np.load(f)
        sv, seed = float(f.stem.split("_")[0][1:]), int(f.stem.split("_s")[1])
        cut = int(z["cut"])
        row = {"sweep_value": sv, "seed": seed, "has_event": bool(r.loc[(sv, seed)].has_event)}
        for k in VARIANTS:
            # Series stop at the cut, so a flat baseline falls back to the scale of
            # the pre-event series (the panel would use the whole run).
            S = _cusum(z[k][:cut], "kappa_bar" if k.startswith("kappa") else "density")
            row[k] = float(S[BASELINE:cut].max())
        row["density_frozen"] = float(dens_frozen.loc[(sv, seed)])
        row["flat_baseline_chance"] = bool(np.std(z["kappa_chance"][:BASELINE]) < 1e-12)
        row["mean_density_chance"] = float(np.mean(z["density_chance"][:cut]))
        row["mean_density"] = float(np.mean(z["density"][:cut]))
        recs.append(row)
    D = pd.DataFrame(recs)
    D.to_csv(out / "variants_score_pre.csv", index=False)
    kb = p[p.signal == "kappa_bar"].set_index(["sweep_value", "seed"]).score_pre
    D["kappa_bar_frozen"] = [float(kb.loc[(a, b)]) for a, b in zip(D.sweep_value, D.seed)]
    y = D.has_event.astype(int).to_numpy()
    rows = []
    for k in list(VARIANTS) + ["kappa_bar_frozen", "density_frozen"]:
        res = auroc_with_bootstrap_ci(D[k].to_numpy(float), y, n_boot=2000)
        rows.append({"signal": k, "auroc_pre_event": res["auroc"], "ci_lo": res["ci"][0],
                     "ci_hi": res["ci"][1], "n": int(len(D)), "n_events": int(y.sum())})
    res = pd.DataFrame(rows)
    match = np.isclose(D.density, D.density_frozen, rtol=1e-6, atol=1e-9)
    meta = {"n_runs": int(len(D)), "density_score_pre_reproduced": int(match.sum()),
            "flat_baseline_chance": int(D.flat_baseline_chance.sum()),
            "mean_density_chance_pre_event": float(D.mean_density_chance.mean()),
            "mean_density_pre_event": float(D.mean_density.mean()),
            "corr_kbar_frozen": {k: float(np.corrcoef(D[k], D.kappa_bar_frozen)[0, 1])
                                 for k in ("kappa_one_minus_w", "kappa_neg_log_w", "kappa_chance")}}
    (out / "variants_meta.json").write_text(json.dumps(meta, indent=2))
    res.to_csv(out.parent / "metric_variants.csv", index=False)
    print(json.dumps(meta, indent=2))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["lead", "lead-extra", "variants", "summarise"])
    ap.add_argument("--out", default=str(ROOT / "results_camera_ready/geometry"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.part == "lead":
        cmd_lead(out, a.workers)
    elif a.part == "lead-extra":
        cmd_lead_extra(out, a.workers)
    elif a.part == "variants":
        cmd_variants(out, a.workers)
    else:
        if (out / "lead").exists():
            print(summarise_lead(out).round(3).to_string(index=False))
        if (out / "variants").exists():
            print(summarise_variants(out).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
