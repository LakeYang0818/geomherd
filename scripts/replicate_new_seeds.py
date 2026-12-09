#!/usr/bin/env python3
"""Fresh-seed replication of the headline results, on seeds the paper never used.

The paper's headline design (config_submission.yaml) used seeds 0-79 at each of the
five coupling levels. This script re-simulates the same design on new seeds
(default 80-159, i.e. 400 new runs), computes the signals the main claims rest on,
and scores them with the same evaluation code as the frozen panel:

  * pre-event AUROC (runs that reach the event against runs that do not) and
    whole-run AUROC, for kappa_bar, density, action collision, the oracle, the
    price-graph detectors, CSAD, LSV, the slowing-down statistic and AA-MI;
  * recall and realised false-alarm rate at the 0.05 / 0.10 / 0.20 budgets, using
    the thresholds frozen in results_camera_ready/matched_far.csv (set on the
    original even seeds), so every new run is out of sample;
  * the same-event lead of the kappa_bar alarm over the earliest price-side
    alarm, filtered as in the paper (an event, both alarms before it).

The expensive part, the edge statistic on dense post-event graphs, is computed only
up to each run's event (or its time-matched pseudo-cut, drawn exactly as in the
frozen panel). That is all the pre-event AUROC, the matched-budget recall and the
same-event lead need, and it is about ten times faster. --full computes whole runs
as well, which adds the whole-run AUROC of the agent-layer signals.

Decide before running that the outcome is reported whatever it shows: the script
writes PLAN.json with the seeds and metrics before the first run.

    python scripts/replicate_new_seeds.py --check        # reproduce 5 frozen runs (about a minute)
    python scripts/replicate_new_seeds.py                # all cores, resumable
    python scripts/replicate_new_seeds.py --summarise    # rewrite the summary only

Output: results_replication/ (runs/*.npz, per_trajectory.csv, replication_table.csv,
replication_summary.json). Roughly 30-50 s per run on one core, so 30-45 minutes on
8 cores; a rerun resumes where it stopped. --full takes about five times longer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.baselines import get as get_baseline  # noqa: E402
from geomherd.cache.traces import TraceRecord  # noqa: E402
from geomherd.evaluation import agent_vs_price_lag, build_panel, evaluate_trace  # noqa: E402
from geomherd.evaluation.metrics import score_discrimination  # noqa: E402
from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph  # noqa: E402
from geomherd.geometry.components import structure_scalars  # noqa: E402
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature  # noqa: E402
from geomherd.geometry.sign_decomposition import SignDecompositionConfig, spectrum_scalars  # noqa: E402
from geomherd.pipelines import ExperimentConfig  # noqa: E402
from geomherd.pipelines.trajectory import AGENT_GRAPH_KEYS, oracle_signals, simulate  # noqa: E402
from geomherd.signals.action_marginal import action_marginal_scalars  # noqa: E402
from geomherd.statistics.bootstrap import wilson_ci  # noqa: E402

CFG = ROOT / "experiments/E02_lead_time_cws_recall/config_submission.yaml"
FROZEN_PANEL = ROOT / "results_rb1/before_after/E02_lead_time_cws_recall/per_trajectory.csv"
FROZEN_SUMMARY = ROOT / "results_rb1/before_after/E02_lead_time_cws_recall/summary.json"
FROZEN_MATCHED = ROOT / "results_camera_ready/matched_far.csv"
FROZEN_PAIRED = ROOT / "results_camera_ready/paired_timing.csv"
K_SIGMA, H_SIGMA, BASELINE = 0.5, 2.0, 10          # recall-oriented point of the frozen panel
PRICE = ["srinivasan", "sandhu", "lap_csad", "jiang"]   # the paper's price-side comparators
CLASSIC = ["csad_cck", "lsv", "scheffer", "aa_mi"]
AGENT = ["kappa_bar", "density", "act_collision", "order_param"]
EXACT = {"kappa_bar", "kappa_bar_hop", "density", "act_collision", "order_param"}

_S: dict = {}


def _setup() -> dict:
    if _S:
        return _S
    cfg = ExperimentConfig.load(CFG)
    a = cfg.alarm_rule
    ag = AgentGraphConfig(**{k: getattr(a.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    mk = lambda m: OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,  # noqa: E731
                                          sinkhorn_reg=a.curvature.sinkhorn_reg,
                                          sinkhorn_max_iter=a.curvature.sinkhorn_max_iter,
                                          metric=m)
    _S.update(cfg=cfg, a=a, ag=ag, orc=mk("similarity"), orc_hop=mk("hop"),
              scfg=SignDecompositionConfig(a.sign_decomposition.kappa_plus,
                                           a.sign_decomposition.kappa_minus))
    return _S


def _kbar(orc, W, scfg) -> float:
    K = orc.compute(W)
    v = K[np.triu_indices(W.shape[0], 1)]
    return float(spectrum_scalars(v[np.isfinite(v)], scfg)["kappa_bar"])


def compute_run(job):
    """Full-length series for one run; the same functions as the frozen pipeline."""
    sv, seed, path, hop, cut = job
    S = _setup()
    a, ag, cfg = S["a"], S["ag"], S["cfg"]
    out = simulate(cfg, sv, seed)
    A = out.actions
    times = np.arange(ag.window, A.shape[0] + 1, a.snap_every, dtype=int)
    n = times.size if cut is None else int(cut)   # agent-layer series stop at the cut
    rec = {"kappa_bar": [], "density": [], "act_collision": []}
    if hop:
        rec["kappa_bar_hop"] = []
    for t in (times[:n] if n > BASELINE else []):
        win = A[t - ag.window:t]
        W = build_agent_graph(win, ag)
        rec["kappa_bar"].append(_kbar(S["orc"], W, S["scfg"]))
        if hop:
            rec["kappa_bar_hop"].append(_kbar(S["orc_hop"], W, S["scfg"]))
        rec["density"].append(structure_scalars(W, ag.min_component)["density"])
        rec["act_collision"].append(action_marginal_scalars(win, ag.null_action)["act_collision"])
    sig = {k: (np.asarray(v, dtype=float) if v else np.full(max(n, 1), np.nan))
           for k, v in rec.items()}
    sig["order_param"] = np.asarray(oracle_signals(out.order_parameter, times, ag.window)["order_param"])
    ctx = {"actions": A, "returns": out.returns, "trades": out.trades, "window": ag.window,
           "snap_every": a.snap_every, "corr_threshold": a.corr_graph.threshold,
           "curv_method": a.curvature.method, "alpha": a.curvature.alpha}
    for name in PRICE + CLASSIC:
        sig[name] = np.asarray(get_baseline(name).fn(ctx), dtype=float)
    ev = int(out.event_time(cfg.substrate.theta_event))
    sup = bool(out.meta.get("supercritical", False))
    np.savez(path, times=times, event_t=ev, supercritical=sup, sweep_value=sv, seed=seed,
             cut=-1 if cut is None else int(cut), **sig)
    return path


def plan_cuts(jobs) -> dict:
    """Event cuts and time-matched pseudo-cuts, by the frozen panel's own rule."""
    from types import SimpleNamespace
    from geomherd.evaluation.panel import _event_cut, _pseudo_cut
    S = _setup()
    cfg, ag, a = S["cfg"], S["ag"], S["a"]
    recs = []
    for sv, sd in jobs:
        out = simulate(cfg, sv, sd)
        times = np.arange(ag.window, out.actions.shape[0] + 1, a.snap_every, dtype=int)
        recs.append(SimpleNamespace(sweep_value=float(sv), seed=int(sd), snap_times=times,
                                    event_t=int(out.event_time(cfg.substrate.theta_event))))
    pool = np.asarray([c for c in (_event_cut(r) for r in recs) if c is not None], dtype=int)
    return {_name(r.sweep_value, r.seed): (_event_cut(r) if r.event_t >= 0 else _pseudo_cut(r, pool))
            for r in recs}


def load_records(run_dir: Path) -> list[TraceRecord]:
    recs = []
    for f in sorted(run_dir.glob("*.npz")):
        z = np.load(f)
        meta = {"times", "event_t", "supercritical", "sweep_value", "seed", "cut"}
        recs.append(TraceRecord(
            snap_times=z["times"], signals={k: z[k] for k in z.files if k not in meta},
            order_parameter=np.empty(0), event_t=int(z["event_t"]),
            sweep_value=float(z["sweep_value"]), seed=int(z["seed"]),
            supercritical=bool(z["supercritical"]),
            meta={"cut": int(z["cut"]) if "cut" in z.files else -1}))
    return recs


def _name(sv, seed) -> str:
    return f"k{sv:g}_s{int(seed):03d}.npz"


def _pool(jobs, workers):
    jobs = [j for j in jobs if not Path(j[2]).exists()]
    n = len(jobs)
    print(f"{n} runs to compute on {workers} worker(s)", flush=True)
    if not n:
        return
    t0 = time.time()
    if workers <= 1:
        it = map(compute_run, jobs)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        ex = ProcessPoolExecutor(max_workers=workers)
        it = (f.result() for f in as_completed([ex.submit(compute_run, j) for j in jobs]))
    for i, _ in enumerate(it, 1):
        if i % max(1, min(20, n // 20)) == 0 or i == n:
            el = time.time() - t0
            print(f"  {i}/{n}  elapsed {el / 60:.1f} min  remaining ~{el / i * (n - i) / 60:.1f} min",
                  flush=True)


# ------------------------------------------------------------------ check
def cmd_check(out: Path, workers: int, hop: bool) -> int:
    """Reproduce a few frozen runs exactly before spending time on new seeds."""
    fp = pd.read_csv(FROZEN_PANEL)
    pick = [(0.6, 1), (0.8, 3), (1.2, 5), (1.8, 7), (2.4, 9)]
    d = out / "check"
    d.mkdir(parents=True, exist_ok=True)
    kb = fp[fp.signal == "kappa_bar"].set_index(["sweep_value", "seed"]).cut_snapshots
    _pool([(sv, sd, str(d / _name(sv, sd)), hop, int(kb.loc[(sv, sd)])) for sv, sd in pick], workers)
    rows = []
    same = lambda x, y: (pd.isna(x) and pd.isna(y)) or bool(np.isclose(x, y, rtol=1e-6, atol=1e-9))  # noqa: E731
    for rec in load_records(d):
        cut = rec.meta["cut"]
        for sig in rec.signals:
            fr = fp[(fp.signal == sig) & (fp.sweep_value == rec.sweep_value) & (fp.seed == rec.seed)]
            if not len(fr):
                continue
            fr = fr.iloc[0]
            r = evaluate_trace(rec, sig, K_SIGMA, H_SIGMA, BASELINE, cut=cut)
            pre_alarm = pd.notna(fr.alarm_idx) and fr.alarm_idx < cut
            rows.append({"signal": sig, "run": f"{rec.sweep_value:g}/{rec.seed}",
                         "ok": same(r["score_pre"], fr.score_pre)
                         and (not pre_alarm or same(r["alarm_t"], fr.alarm_t))})
    c = pd.DataFrame(rows)
    g = c.groupby("signal")["ok"].agg(["sum", "size"])
    print(g.to_string())
    bad = [s for s in g.index if s in EXACT and g.loc[s, "sum"] < g.loc[s, "size"]]
    if bad:
        print(f"FAILED: {bad} do not reproduce the frozen panel; do not run the replication.")
        return 1
    print("OK: the agent-layer signals reproduce the frozen panel exactly "
          "(small differences in srinivasan or lsv are known and documented).")
    return 0


def panel_from(traces, sigs) -> pd.DataFrame:
    """build_panel with the cuts fixed when the runs were planned.

    Identical to build_panel once every planned run is present (the pool is the
    same); with partial results it keeps each run consistent with its series.
    """
    if all(r.meta.get("cut", -1) < 0 for r in traces):
        return build_panel(traces, sigs, K_SIGMA, H_SIGMA, BASELINE)
    rows = []
    for rec in traces:
        cut = rec.meta["cut"]
        for sig in sigs:
            if sig not in rec.signals:
                continue
            r = evaluate_trace(rec, sig, K_SIGMA, H_SIGMA, BASELINE, cut=cut)
            r.update({"sweep_value": rec.sweep_value, "seed": rec.seed,
                      "supercritical": bool(rec.supercritical), "event_t": rec.event_t,
                      "has_event": rec.event_t >= 0, "horizon": int(rec.snap_times[-1]),
                      "n_snapshots": int(rec.snap_times.size)})
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- summarise
def _auroc(panel, sig, score_col, label_col):
    try:
        r = score_discrimination(panel, sig, n_boot=2000, score_col=score_col, label_col=label_col)
        return r["auroc_score"], r["auroc_ci"][0], r["auroc_ci"][1]
    except Exception:  # too few runs of one class (partial results)
        return (np.nan,) * 3


def cmd_summarise(out: Path) -> int:
    traces = load_records(out / "runs")
    if not traces:
        print("no runs yet")
        return 1
    sigs = sorted({s for r in traces for s in r.signals})
    panel = panel_from(traces, sigs)
    panel.to_csv(out / "per_trajectory.csv", index=False)
    truncated = any(r.meta.get("cut", -1) >= 0 for r in traces)
    frozen = {r["signal"]: r for r in json.loads(FROZEN_SUMMARY.read_text())["per_method"]}
    mf = pd.read_csv(FROZEN_MATCHED)
    rows = []
    for s in sigs:
        wr = ((np.nan,) * 3 if truncated and s in EXACT
              else _auroc(panel, s, "score", "supercritical"))
        pe = _auroc(panel, s, "score_pre", "has_event")
        fr = frozen.get(s, {})
        rows.append({"metric": "pre-event AUROC", "signal": s, "original": fr.get("auroc_pre_event"),
                     "replication": pe[0], "ci_lo": pe[1], "ci_hi": pe[2]})
        rows.append({"metric": "whole-run AUROC", "signal": s, "original": fr.get("auroc_score"),
                     "replication": wr[0], "ci_lo": wr[1], "ci_hi": wr[2]})
        d = panel[panel.signal == s].dropna(subset=["score_pre"])
        pos, neg = d[d.has_event.astype(bool)], d[~d.supercritical.astype(bool)]
        for q in mf[mf.signal == s].itertuples():   # thresholds frozen on the original even seeds
            k = int((pos.score_pre > q.threshold).sum())
            lo, hi = wilson_ci(k, len(pos)) if len(pos) else (np.nan, np.nan)
            rows.append({"metric": f"recall at budget {q.budget:.2f}", "signal": s,
                         "original": q.recall, "replication": k / len(pos) if len(pos) else np.nan,
                         "ci_lo": lo, "ci_hi": hi})
            rows.append({"metric": f"realised FAR at budget {q.budget:.2f}", "signal": s,
                         "original": q.far_realised,
                         "replication": float((neg.score_pre > q.threshold).mean()) if len(neg) else np.nan,
                         "ci_lo": np.nan, "ci_hi": np.nan})
    table = pd.DataFrame(rows)
    pt = pd.read_csv(FROZEN_PAIRED)
    orig = pt[(pt.source == "before_after") & (pt.comparator == "earliest price-side alarm")
              & (pt.agent == "kappa_bar")]
    lag = agent_vs_price_lag(panel, "kappa_bar", PRICE, n_boot=10000)
    lag_d = agent_vs_price_lag(panel, "density", PRICE, n_boot=10000)
    paired = {"kappa_bar_vs_price": {k: lag[k] for k in ("n_paired", "median_lag", "ci_lo", "ci_hi",
                                                          "frac_agent_first", "p_value")},
              "density_vs_price": {k: lag_d[k] for k in ("n_paired", "median_lag", "ci_lo", "ci_hi",
                                                          "frac_agent_first", "p_value")},
              "original_kappa_bar_vs_price": orig.iloc[0][["n_paired", "median_lag", "ci_lo", "ci_hi",
                                                            "frac_agent_first", "p_value"]].to_dict()
              if len(orig) else None}
    table.to_csv(out / "replication_table.csv", index=False)
    res = {"n_runs": len(traces), "n_events": int(sum(r.event_t >= 0 for r in traces)),
           "n_supercritical": int(sum(r.supercritical for r in traces)),
           "seeds": sorted({r.seed for r in traces})[:1] + sorted({r.seed for r in traces})[-1:],
           "operating_point": {"k_sigma": K_SIGMA, "h_sigma": H_SIGMA, "baseline": BASELINE},
           "paired": paired, "table": table.to_dict(orient="records")}
    (out / "replication_summary.json").write_text(json.dumps(res, indent=2, default=float))

    key = table[table.signal.isin(["kappa_bar", "density"] + PRICE)
                & table.metric.isin(["pre-event AUROC", "whole-run AUROC", "recall at budget 0.10",
                                     "realised FAR at budget 0.10"])]
    print(f"\n{len(traces)} runs ({res['n_events']} with an event)\n")
    print(key.pivot_table(index="signal", columns="metric", values="replication").round(3).to_string())
    print("\noriginal paper values:")
    print(key.pivot_table(index="signal", columns="metric", values="original").round(3).to_string())
    print("\nsame-event lead over the earliest price-side alarm (kappa_bar):")
    print("  replication:", json.dumps(paired["kappa_bar_vs_price"], default=float))
    print("  original:   ", json.dumps(paired["original_kappa_bar_vs_price"], default=float))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs=2, type=int, default=[80, 160], metavar=("FROM", "TO"),
                    help="new seed range per coupling level, TO exclusive (default 80 160)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="parallel processes (default: all cores)")
    ap.add_argument("--out", default=str(ROOT / "results_replication"))
    ap.add_argument("--hop", action="store_true", help="also compute the hop-metric variant")
    ap.add_argument("--full", action="store_true",
                    help="whole runs instead of stopping at the event (about 10x slower)")
    ap.add_argument("--check", action="store_true", help="reproduce 5 frozen runs and stop")
    ap.add_argument("--summarise", action="store_true", help="only rewrite the summary")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.check:
        return cmd_check(out, min(a.workers, 5), a.hop)
    if not a.summarise:
        if a.seeds[0] < 80:
            raise SystemExit("seeds below 80 were used in the paper; a replication needs new seeds")
        cfg = _setup()["cfg"]
        plan = out / "PLAN.json"
        if not plan.exists():
            plan.write_text(json.dumps({
                "written_utc": datetime.now(timezone.utc).isoformat(),
                "design": str(CFG.relative_to(ROOT)), "seeds_per_level": a.seeds,
                "levels": list(cfg.substrate.sweep_values),
                "operating_point": [K_SIGMA, H_SIGMA, BASELINE],
                "metrics": ["pre-event AUROC", "whole-run AUROC",
                            "recall/FAR at frozen matched-FAR thresholds",
                            "same-event lead of kappa_bar over the earliest price-side alarm"],
                "commitment": "reported whatever the outcome"}, indent=2))
        pairs = [(float(sv), int(sd)) for sd in range(*a.seeds) for sv in cfg.substrate.sweep_values]
        cuts_f = out / "cuts.json"
        if a.full:
            cuts = {}
        elif cuts_f.exists():
            cuts = json.loads(cuts_f.read_text())
        else:
            print(f"planning cuts: simulating {len(pairs)} runs once (about a minute)", flush=True)
            cuts = plan_cuts(pairs)
            cuts_f.write_text(json.dumps(cuts, indent=1))
        jobs = [(sv, sd, str(out / "runs" / _name(sv, sd)), a.hop, cuts.get(_name(sv, sd)))
                for sv, sd in pairs]
        (out / "runs").mkdir(exist_ok=True)
        _pool(jobs, a.workers)
    return cmd_summarise(out)


if __name__ == "__main__":
    sys.exit(main())
