#!/usr/bin/env python3
"""Community study: does the edge statistic carry information beyond graph density
once the agents' coupling network has communities?

On the paper's mean-field CWS design every agent is coupled to the population mean,
so the agents are exchangeable and every statistic of the agreement graph is a
monotone function of its density (see geomherd/substrates/cws.py). This study gives
the population a coupling network with four communities (``topology: block``) and
asks, with the paper's own scoring code, whether kappa_bar then adds anything to
density before the global herding event.

Arms (all on the headline design, experiments/E02_lead_time_cws_recall/config_submission.yaml):
  meanfield  the paper's coupling
  moderate   block topology, lowest modularity that passes the pilot
  high       block topology, highest modularity that passes the pilot

Steps, in order (each writes into --out, default results_community/):
  check      reproduce 5 frozen mean-field runs of the paper exactly
  pilot      runway and community-visibility grid on separate seeds; picks the arms
             (arms.json) by the rule in PILOT_RULE; scores no detector
  plan       writes PLAN.json (arms, seeds, metrics, primary test) and the cuts
  run        signals of every run up to its event or time-matched pseudo-cut
  summarise  every metric per arm, the curvature-beyond-density test, figure data
  figures    three figures into <out>/figures

    python scripts/community_study.py check
    python scripts/community_study.py pilot
    python scripts/community_study.py plan
    python scripts/community_study.py run --workers 2       # resumable, ~3-4 h on 2 cores
    python scripts/community_study.py summarise
    python scripts/community_study.py figures
"""
from __future__ import annotations

import argparse
import copy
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
sys.path.insert(0, str(ROOT / "scripts"))

from geomherd.baselines import get as get_baseline  # noqa: E402
from geomherd.cache.traces import TraceRecord  # noqa: E402
from geomherd.evaluation import agent_vs_price_lag, evaluate_trace  # noqa: E402
from geomherd.evaluation.metrics import score_discrimination  # noqa: E402
from geomherd.evaluation.orientation import direction_for  # noqa: E402
from geomherd.evaluation.panel import _event_cut, _pseudo_cut, cusum_trace  # noqa: E402
from geomherd.geometry.agent_graph import (AgentGraphConfig, _agreement_binary,  # noqa: E402
                                           build_agent_graph)
from geomherd.geometry.components import structure_scalars  # noqa: E402
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature  # noqa: E402
from geomherd.geometry.sign_decomposition import SignDecompositionConfig, spectrum_scalars  # noqa: E402
from geomherd.pipelines import ExperimentConfig  # noqa: E402
from geomherd.pipelines.trajectory import AGENT_GRAPH_KEYS, oracle_signals, simulate  # noqa: E402
from geomherd.signals.action_marginal import action_marginal_scalars  # noqa: E402
from geomherd.statistics.bootstrap import wilson_ci  # noqa: E402

CFG = ROOT / "experiments/E23_community_structure/config.yaml"
FROZEN_PANEL = ROOT / "results_rb1/before_after/E02_lead_time_cws_recall/per_trajectory.csv"
K_SIGMA, H_SIGMA, BASELINE = 0.5, 2.0, 10          # the paper's recall-oriented point
PRICE = ["srinivasan", "sandhu", "lap_csad", "jiang"]
CLASSIC = ["csad_cck", "lsv", "scheffer", "aa_mi"]
AGENT = ["kappa_bar", "kappa_bar_hop", "kappa_pos_mean", "beta_minus", "density",
         "act_collision", "order_param"]
CURV = ["kappa_bar", "kappa_bar_hop", "kappa_pos_mean"]
#: Not in the plan: mean edge statistic on within- and between-community edges, scored
#: in the block arms only, with kappa_bar's direction (up) as a stated assumption.
EXPLORATORY = ["kappa_within", "kappa_between"]
EXACT = {"kappa_bar", "kappa_bar_hop", "kappa_pos_mean", "beta_minus", "density",
         "act_collision", "order_param"}
BUDGETS = (0.05, 0.10, 0.20)
N_BOOT = 2000
STUDY_SEEDS = (80, 120)            # 40 new seeds per coupling level; the paper used 0-79
PILOT_SEEDS = (1000, 1004)         # pilot runs are never scored
PILOT_GRID = {"n_blocks": 4, "p_in": (0.25, 0.5, 1.0), "p_out": (0.01, 0.02),
              "imitation_rate": (0.0, 0.01, 0.02)}
#: The approved grid (p_in 0.25; p_out 0.01/0.02/0.05; imitation 0/0.05/0.10) had no
#: passing setting (pilot_approved_grid.csv); the user chose to widen it on 2026-12-15.
PILOT_RULE = ("a setting passes when >= 30% of its supercritical runs reach the global "
              "event after the CUSUM baseline (step > 200) and the agreement graph separates "
              "same-community from cross-community pairs at AUROC >= 0.7 (windows of 100 "
              "steps ending at 300, 600, 900, 1200). For each (p_in, p_out) the smallest "
              "imitation rate that passes is kept; 'moderate' is the kept setting with the "
              "lowest modularity and 'high' the one with the highest, ties broken by the "
              "larger runway share.")

_S: dict = {}


# ------------------------------------------------------------------ setup
def base_cfg() -> ExperimentConfig:
    return ExperimentConfig.load(CFG)


def arm_cfg(extra: dict) -> ExperimentConfig:
    cfg = copy.deepcopy(base_cfg())
    cfg.substrate.extra = dict(extra or {})
    return cfg


def _tools(cfg):
    a = cfg.alarm_rule
    ag = AgentGraphConfig(**{k: getattr(a.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    mk = lambda m: OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,  # noqa: E731
                                          sinkhorn_reg=a.curvature.sinkhorn_reg,
                                          sinkhorn_max_iter=a.curvature.sinkhorn_max_iter,
                                          metric=m)
    scfg = SignDecompositionConfig(a.sign_decomposition.kappa_plus, a.sign_decomposition.kappa_minus)
    return a, ag, mk("similarity"), mk("hop"), scfg


def modularity(extra: dict) -> float:
    if (extra or {}).get("topology") != "block":
        return 0.0
    return (extra["p_in"] - extra["p_out"]) / (extra["p_in"] + extra["p_out"])


def coupling_stats(extra: dict, pairs) -> dict:
    """Newman modularity of the realised coupling graphs under the planted partition,
    and the mean number of within- and between-community neighbours per agent. The
    coupling graph is redrawn for every run, from the run's own seed."""
    from geomherd.pipelines.trajectory import derive_seed
    from geomherd.substrates.cws import CwsParams, coupling_matrix
    if (extra or {}).get("topology") != "block":
        return {"newman_q": 0.0, "deg_within": float("nan"), "deg_between": float("nan")}
    cfg = arm_cfg(extra)
    s = cfg.substrate
    qs, dw, db = [], [], []
    for sv, sd in pairs:
        kw = dict(n_noise=s.n_agents, n_assets=s.n_assets, horizon=s.horizon,
                  kappa_ratio=float(sv), n_fund=max(1, s.n_agents // 11))
        kw.update(extra)
        kw["seed"] = derive_seed(cfg.seed_policy.master_seed, sv, sd)
        p = CwsParams(**kw)
        A = (coupling_matrix(p) > 0) & ~np.eye(p.n_noise, dtype=bool)
        A = (A | A.T).astype(float)
        b = np.arange(p.n_noise) % int(p.n_blocks)
        same = b[:, None] == b[None, :]
        k = A.sum(1)
        two_m = A.sum()
        qs.append(float(((A - np.outer(k, k) / two_m) * same).sum() / two_m))
        dw.append(float((A * same).sum(1).mean()))
        db.append(float((A * ~same).sum(1).mean()))
    return {"newman_q": float(np.mean(qs)), "newman_q_sd": float(np.std(qs)),
            "deg_within": float(np.mean(dw)), "deg_between": float(np.mean(db))}


def _name(sv, seed) -> str:
    return f"k{sv:g}_s{int(seed):03d}.npz"


# ------------------------------------------------------------- one run
def compute_run(job):
    """Pre-event series of one run, with the paper's functions."""
    arm, extra, sv, seed, path, cut = job
    cfg = arm_cfg(extra)
    a, ag, orc, orc_hop, scfg = _tools(cfg)
    out = simulate(cfg, sv, seed)
    A = out.actions
    times = np.arange(ag.window, A.shape[0] + 1, a.snap_every, dtype=int)
    n = int(cut)
    blocks = getattr(out, "agent_block", None)
    keys = ["kappa_bar", "kappa_bar_hop", "kappa_pos_mean", "beta_minus", "density",
            "act_collision", "kappa_within", "kappa_between"]
    rec = {k: [] for k in keys}
    for t in times[:n]:
        win = A[t - ag.window:t]
        W = build_agent_graph(win, ag)
        K = orc.compute(W)
        iu = np.triu_indices(W.shape[0], 1)
        v = K[iu]
        fin = np.isfinite(v)
        sc = spectrum_scalars(v[fin], scfg)
        for k in ("kappa_bar", "kappa_pos_mean", "beta_minus"):
            rec[k].append(float(sc[k]))
        Kh = orc_hop.compute(W)[iu]
        rec["kappa_bar_hop"].append(float(spectrum_scalars(Kh[np.isfinite(Kh)], scfg)["kappa_bar"]))
        rec["density"].append(structure_scalars(W, ag.min_component)["density"])
        rec["act_collision"].append(action_marginal_scalars(win, ag.null_action)["act_collision"])
        if blocks is not None:
            same = (blocks[:, None] == blocks[None, :])[iu]
            w = fin & same
            b = fin & ~same
            rec["kappa_within"].append(float(v[w].mean()) if w.any() else np.nan)
            rec["kappa_between"].append(float(v[b].mean()) if b.any() else np.nan)
        else:
            rec["kappa_within"].append(np.nan)
            rec["kappa_between"].append(np.nan)
    sig = {k: np.asarray(v, dtype=float) for k, v in rec.items()}
    sig["order_param"] = np.asarray(oracle_signals(out.order_parameter, times, ag.window)["order_param"])
    ctx = {"actions": A, "returns": out.returns, "trades": out.trades, "window": ag.window,
           "snap_every": a.snap_every, "corr_threshold": a.corr_graph.threshold,
           "curv_method": a.curvature.method, "alpha": a.curvature.alpha}
    for name in PRICE + CLASSIC:
        sig[name] = np.asarray(get_baseline(name).fn(ctx), dtype=float)
    ev = int(out.event_time(cfg.substrate.theta_event))
    sup = bool(out.meta.get("supercritical", False))
    tmp = str(path) + ".part"          # write then rename, so an interrupted run leaves no half file
    with open(tmp, "wb") as fh:
        np.savez(fh, times=times, event_t=ev, supercritical=sup, sweep_value=sv, seed=seed,
                 cut=int(cut), arm=arm, **sig)
    os.replace(tmp, path)
    return path


def plan_cuts(cfg, pairs) -> dict:
    """Event cuts and time-matched pseudo-cuts, by the paper's rule, within one arm."""
    from types import SimpleNamespace
    a, ag, *_ = _tools(cfg)
    recs = []
    for sv, sd in pairs:
        out = simulate(cfg, sv, sd)
        times = np.arange(ag.window, out.actions.shape[0] + 1, a.snap_every, dtype=int)
        recs.append(SimpleNamespace(sweep_value=float(sv), seed=int(sd), snap_times=times,
                                    event_t=int(out.event_time(cfg.substrate.theta_event))))
    pool = np.asarray([c for c in (_event_cut(r) for r in recs) if c is not None], dtype=int)
    return {_name(r.sweep_value, r.seed): int(_event_cut(r) if r.event_t >= 0 else _pseudo_cut(r, pool))
            for r in recs}


def _pool(jobs, workers):
    jobs = [j for j in jobs if not Path(j[4]).exists()]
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
        if i % max(1, min(20, n // 30)) == 0 or i == n:
            el = time.time() - t0
            print(f"  {i}/{n}  elapsed {el / 60:.1f} min  remaining ~{el / i * (n - i) / 60:.1f} min",
                  flush=True)


# ------------------------------------------------------------- check
def cmd_check(out: Path, workers: int) -> int:
    """The mean-field arm must reproduce the paper's frozen pre-event scores."""
    fp = pd.read_csv(FROZEN_PANEL)
    pick = [(0.6, 1), (0.8, 3), (1.2, 5), (1.8, 7), (2.4, 9)]
    d = out / "check"
    d.mkdir(parents=True, exist_ok=True)
    kb = fp[fp.signal == "kappa_bar"].set_index(["sweep_value", "seed"]).cut_snapshots
    _pool([("meanfield", {}, sv, sd, str(d / _name(sv, sd)), int(kb.loc[(sv, sd)]))
           for sv, sd in pick], workers)
    rows = []
    for rec in load_records(d):
        for sig in rec.signals:
            fr = fp[(fp.signal == sig) & (fp.sweep_value == rec.sweep_value) & (fp.seed == rec.seed)]
            if not len(fr):
                continue
            r = evaluate_trace(rec, sig, K_SIGMA, H_SIGMA, BASELINE, cut=rec.meta["cut"])
            x, y = r["score_pre"], fr.iloc[0].score_pre
            ok = (pd.isna(x) and pd.isna(y)) or bool(np.isclose(x, y, rtol=1e-6, atol=1e-9))
            rows.append({"signal": sig, "run": f"{rec.sweep_value:g}/{rec.seed}", "ok": ok})
    c = pd.DataFrame(rows)
    g = c.groupby("signal")["ok"].agg(["sum", "size"])
    g.to_csv(out / "check.csv")
    print(g.to_string())
    bad = [s for s in g.index if s in EXACT and g.loc[s, "sum"] < g.loc[s, "size"]]
    if bad:
        print(f"FAILED: {bad} do not reproduce the frozen panel")
        return 1
    print("OK: the agent-layer signals reproduce the frozen panel exactly")
    return 0


# ------------------------------------------------------------- pilot
def _visibility(out, window=100, ends=(300, 600, 900, 1200)) -> float:
    from sklearn.metrics import roc_auc_score
    blocks = out.agent_block
    iu = np.triu_indices(blocks.size, 1)
    same = (blocks[:, None] == blocks[None, :])[iu].astype(int)
    vals = []
    for t in ends:
        W = _agreement_binary(out.actions[t - window:t])
        vals.append(roc_auc_score(same, W[iu]))
    return float(np.mean(vals))


def cmd_pilot(out: Path) -> int:
    cfg0 = base_cfg()
    rows = []
    for p_in in PILOT_GRID["p_in"]:
        for p_out in PILOT_GRID["p_out"]:
            for q in PILOT_GRID["imitation_rate"]:
                extra = {"topology": "block", "n_blocks": PILOT_GRID["n_blocks"],
                         "p_in": p_in, "p_out": p_out, "imitation_rate": q}
                cfg = arm_cfg(extra)
                ev_late = n_sup = n_sub = n_sub_ev = 0
                vis = []
                for sv in cfg0.substrate.sweep_values:
                    for sd in range(*PILOT_SEEDS):
                        o = simulate(cfg, sv, sd)
                        e = int(o.event_time(cfg.substrate.theta_event))
                        if o.meta.get("supercritical"):
                            n_sup += 1
                            ev_late += e > 200
                        else:
                            n_sub += 1
                            n_sub_ev += e >= 0
                        vis.append(_visibility(o))
                r = {"p_in": p_in, "p_out": p_out, "imitation_rate": q,
                     "modularity": modularity(extra), "runway_share": ev_late / n_sup,
                     "subcritical_event_share": n_sub_ev / n_sub,
                     "visibility_auroc": float(np.mean(vis)), "n_runs": len(vis)}
                r["passes"] = bool(r["runway_share"] >= 0.30 and r["visibility_auroc"] >= 0.70)
                rows.append(r)
                print(r, flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(out / "pilot.csv", index=False)
    arms = choose_arms(g)
    (out / "arms.json").write_text(json.dumps({"rule": PILOT_RULE, "arms": arms}, indent=2))
    print(json.dumps(arms, indent=2))
    return 0


def choose_arms(g: pd.DataFrame, n_blocks: int = PILOT_GRID["n_blocks"]) -> dict:
    """The pilot's selection rule, applied to its table: for each (p_in, p_out) keep the
    smallest passing imitation rate; 'moderate' is the lowest modularity among those,
    'high' the highest, ties broken by the larger runway share."""
    keep = [gg.sort_values("imitation_rate").iloc[0]
            for _, gg in g[g.passes.astype(bool)].groupby(["p_in", "p_out"])]
    arms = {"meanfield": {}}
    if keep:
        kk = pd.DataFrame(keep)
        lo = kk.sort_values(["modularity", "runway_share"], ascending=[True, False]).iloc[0]
        hi = kk.sort_values(["modularity", "runway_share"], ascending=[False, False]).iloc[0]
        pick = {"moderate": lo, "high": hi} if (lo.p_in, lo.p_out) != (hi.p_in, hi.p_out) else {"high": hi}
        for name, r in pick.items():
            arms[name] = {"topology": "block", "n_blocks": n_blocks,
                          "p_in": float(r.p_in), "p_out": float(r.p_out),
                          "imitation_rate": float(r.imitation_rate)}
    return arms


# ------------------------------------------------------------- plan / run
def cmd_plan(out: Path) -> int:
    arms = json.loads((out / "arms.json").read_text())["arms"]
    cfg0 = base_cfg()
    plan = out / "PLAN.json"
    if not plan.exists():
        plan.write_text(json.dumps({
            "written_utc": datetime.now(timezone.utc).isoformat(),
            "design": str(CFG.relative_to(ROOT)), "arms": arms,
            "modularity": {k: modularity(v) for k, v in arms.items()},
            "levels": list(cfg0.substrate.sweep_values), "seeds_per_level": list(STUDY_SEEDS),
            "operating_point": [K_SIGMA, H_SIGMA, BASELINE],
            "metrics": ["pre-event AUROC with 95% CI for every signal",
                        "recall, realised FAR and lead at budgets 0.05/0.10/0.20, thresholds on "
                        "even-seed subcritical runs, scored on odd seeds",
                        "recall, FAR and median lead at the recall-oriented point",
                        "same-event lead of kappa_bar over the earliest price-side alarm"],
            "pilot": "the approved grid had no passing setting (pilot_approved_grid.csv); "
                     "the grid was widened at the user's request before any detector was scored",
            "primary_test": "in the 'high' arm, the held-out AUROC increment of density+kappa_bar "
                            "over density alone (logistic on even seeds, AUROC on odd seeds), with "
                            "a 95% bootstrap CI above 0",
            "secondary": ["residual AUROC of kappa_bar after density, per arm",
                          "increment difference high minus meanfield, bootstrap CI",
                          "the same for kappa_bar_hop and kappa_pos_mean"],
            "commitment": "reported whatever the outcome"}, indent=2))
    for arm, extra in arms.items():
        f = out / f"cuts_{arm}.json"
        if not f.exists():
            pairs = [(float(sv), int(sd)) for sd in range(*STUDY_SEEDS)
                     for sv in cfg0.substrate.sweep_values]
            print(f"planning cuts for {arm}: {len(pairs)} runs", flush=True)
            f.write_text(json.dumps(plan_cuts(arm_cfg(extra), pairs), indent=1))
    return 0


def cmd_run(out: Path, workers: int) -> int:
    arms = json.loads((out / "arms.json").read_text())["arms"]
    jobs = []
    for arm, extra in arms.items():
        cuts = json.loads((out / f"cuts_{arm}.json").read_text())
        d = out / "runs" / arm
        d.mkdir(parents=True, exist_ok=True)
        for nm, cut in cuts.items():
            sv, sd = float(nm.split("_")[0][1:]), int(nm.split("_s")[1][:-4])
            jobs.append((arm, extra, sv, sd, str(d / nm), int(cut)))
    _pool(jobs, workers)
    return 0


# ------------------------------------------------------------- summarise
def load_records(run_dir: Path) -> list[TraceRecord]:
    recs = []
    meta = {"times", "event_t", "supercritical", "sweep_value", "seed", "cut", "arm"}
    for f in sorted(run_dir.glob("*.npz")):
        z = np.load(f)
        recs.append(TraceRecord(
            snap_times=z["times"], signals={k: z[k] for k in z.files if k not in meta},
            order_parameter=np.empty(0), event_t=int(z["event_t"]),
            sweep_value=float(z["sweep_value"]), seed=int(z["seed"]),
            supercritical=bool(z["supercritical"]), meta={"cut": int(z["cut"])}))
    return recs


def panel_from(traces, sigs) -> pd.DataFrame:
    rows = []
    for rec in traces:
        for sig in sigs:
            if sig not in rec.signals:
                continue
            if sig in EXPLORATORY and not np.isfinite(rec.signals[sig]).any():
                continue          # within/between split is undefined without communities
            r = evaluate_trace(rec, sig, K_SIGMA, H_SIGMA, BASELINE, cut=rec.meta["cut"])
            r.update({"sweep_value": rec.sweep_value, "seed": rec.seed,
                      "supercritical": bool(rec.supercritical), "event_t": rec.event_t,
                      "has_event": rec.event_t >= 0})
            rows.append(r)
    return pd.DataFrame(rows)


def _auroc(panel, sig):
    try:
        r = score_discrimination(panel, sig, n_boot=N_BOOT, score_col="score_pre", label_col="has_event")
        return r["auroc_score"], r["auroc_ci"][0], r["auroc_ci"][1]
    except Exception:
        return (np.nan,) * 3


def _cusum(x, sig):
    x = np.asarray(x, dtype=float)
    if direction_for(sig) == "down":
        x = -x
    return cusum_trace(x, BASELINE, K_SIGMA)[0]


def _negatives(d: pd.DataFrame) -> pd.Series:
    """Subcritical runs that never reach the event. Under mean-field coupling this is the
    paper's 'subcritical runs'; in the block arms some subcritical runs do tip, and an
    alarm on those is not false."""
    return (~d.supercritical.astype(bool)) & (~d.has_event.astype(bool))


def metrics_for_arm(arm, traces, panel) -> list[dict]:
    rows = []
    for s in AGENT + PRICE + CLASSIC + EXPLORATORY:
        d = panel[panel.signal == s]
        if not len(d):
            continue
        auc, lo, hi = _auroc(panel, s)
        row = {"arm": arm, "signal": s, "auroc_pre": auc, "auroc_pre_lo": lo, "auroc_pre_hi": hi}
        # recall-oriented point. Positives are runs that reach the event; negatives are
        # subcritical runs that never do (amendment 1 in PLAN.json). The series stop at the
        # event or pseudo-cut, so this FAR counts alarms before the pseudo-cut only; the
        # paper's FAR counts alarms over the whole run and is higher.
        ev = d[d.has_event.astype(bool)]
        sub = d[_negatives(d)]
        lead = ev.lead_positive.dropna()
        row.update({"n_pos": int(len(ev)), "n_neg": int(len(sub)),
                    "n_neg_cal": int((sub.seed % 2 == 0).sum()), "n_neg_eval": int((sub.seed % 2 == 1).sum()),
                    "recall_point_recall": float((ev.lead_positive > 0).mean()) if len(ev) else np.nan,
                    "recall_point_far_precut": float(sub.fired.astype(bool).mean()) if len(sub) else np.nan,
                    "recall_point_median_lead": float(lead.median()) if len(lead) else np.nan})
        # matched budgets: thresholds on even-seed negatives, scored on odd seeds
        pre = d.dropna(subset=["score_pre"])
        cal = pre[_negatives(pre) & (pre.seed % 2 == 0)].score_pre
        neg = pre[_negatives(pre) & (pre.seed % 2 == 1)].score_pre
        pos_runs = [r for r in traces if r.event_t >= 0 and r.seed % 2 == 1 and s in r.signals]
        for b in BUDGETS:
            if not len(cal):
                continue
            h = float(np.quantile(cal, 1 - b))
            leads = []
            for r in pos_runs:
                S = _cusum(r.signals[s], s)
                hit = np.flatnonzero(S[BASELINE:r.meta["cut"]] > h)
                leads.append(float(r.event_t - r.snap_times[BASELINE + hit[0]]) if hit.size else 0.0)
            leads = np.asarray(leads)
            det = leads[leads > 0]
            k = int(det.size)
            rlo, rhi = wilson_ci(k, len(leads)) if len(leads) else (np.nan, np.nan)
            tag = f"{b:.2f}"
            row.update({f"recall_{tag}": k / len(leads) if len(leads) else np.nan,
                        f"recall_{tag}_lo": rlo, f"recall_{tag}_hi": rhi,
                        f"far_{tag}": float((neg > h).mean()) if len(neg) else np.nan,
                        f"mean_lead_{tag}": float(leads.mean()) if len(leads) else np.nan,
                        f"median_lead_detected_{tag}": float(np.median(det)) if det.size else np.nan})
        rows.append(row)
    return rows


def _xy(panel, sig):
    parts = {}
    for s in (sig, "density"):
        d = panel[panel.signal == s].dropna(subset=["score_pre"])
        d = d[d.has_event.astype(bool) | ~d.supercritical.astype(bool)]
        parts[s] = d.set_index(["sweep_value", "seed"])[["score_pre"]].rename(columns={"score_pre": s})
        lab = d.set_index(["sweep_value", "seed"]).has_event.astype(int).rename("y")
    X = pd.concat([parts[sig], parts["density"], lab], axis=1).dropna()
    x = np.log1p(X[[sig, "density"]].clip(lower=0))
    return x, X.y.to_numpy(), (X.index.get_level_values("seed") % 2 == 0)


def _density_stats(x, y, even, sig):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import roc_auc_score
    resid = x[sig] - LinearRegression().fit(x[["density"]], x[sig]).predict(x[["density"]])
    m_d = LogisticRegression().fit(x.loc[even, ["density"]], y[even])
    m_b = LogisticRegression().fit(x.loc[even, ["density", sig]], y[even])
    a_d = roc_auc_score(y[~even], m_d.decision_function(x.loc[~even, ["density"]]))
    a_b = roc_auc_score(y[~even], m_b.decision_function(x.loc[~even, ["density", sig]]))
    return {"auroc_signal": roc_auc_score(y, x[sig]), "auroc_density": roc_auc_score(y, x["density"]),
            "auroc_residual": roc_auc_score(y, resid), "heldout_density": a_d,
            "heldout_density_plus": a_b, "increment": a_b - a_d,
            "corr_with_density": float(np.corrcoef(x[sig], x["density"])[0, 1])}


def density_test(panels: dict, seed=0) -> pd.DataFrame:
    """Residual AUROC and held-out increment over density, with a full bootstrap that
    resamples runs within the calibration (even) and evaluation (odd) halves and refits."""
    rng = np.random.default_rng(seed)
    rows, boots = [], {}
    for arm, panel in panels.items():
        for sig in CURV + EXPLORATORY:
            if not panel[panel.signal == sig].score_pre.notna().any():
                continue
            x, y, even = _xy(panel, sig)
            est = _density_stats(x, y, even, sig)
            ie, io = np.flatnonzero(even), np.flatnonzero(~even)
            bs = []
            for _ in range(N_BOOT):
                idx = np.r_[rng.choice(ie, ie.size), rng.choice(io, io.size)]
                yy = y[idx]
                if len(set(yy[: ie.size])) < 2 or len(set(yy[ie.size:])) < 2:
                    continue
                xx = x.iloc[idx].reset_index(drop=True)
                ev = np.r_[np.ones(ie.size, bool), np.zeros(io.size, bool)]
                b = _density_stats(xx, yy, ev, sig)
                bs.append((b["auroc_residual"], b["increment"]))
            bs = np.asarray(bs)
            boots[(arm, sig)] = bs[:, 1]
            rows.append({"arm": arm, "signal": sig, "exploratory": sig in EXPLORATORY,
                         "n_runs": int(len(y)), "n_events": int(y.sum()),
                         **est,
                         "auroc_residual_lo": float(np.percentile(bs[:, 0], 2.5)),
                         "auroc_residual_hi": float(np.percentile(bs[:, 0], 97.5)),
                         "increment_lo": float(np.percentile(bs[:, 1], 2.5)),
                         "increment_hi": float(np.percentile(bs[:, 1], 97.5)),
                         "n_boot": int(len(bs))})
    df = pd.DataFrame(rows)
    diffs = []
    for sig in CURV:
        for arm in [a for a in panels if a != "meanfield"]:
            if (arm, sig) in boots and ("meanfield", sig) in boots:
                a, b = boots[(arm, sig)], boots[("meanfield", sig)]
                m = min(a.size, b.size)
                d = a[:m] - b[:m]
                pt = (df[(df.arm == arm) & (df.signal == sig)].increment.iloc[0]
                      - df[(df.arm == "meanfield") & (df.signal == sig)].increment.iloc[0])
                diffs.append({"arm": f"{arm} - meanfield", "signal": sig, "increment": pt,
                              "increment_lo": float(np.percentile(d, 2.5)),
                              "increment_hi": float(np.percentile(d, 97.5)), "n_boot": int(m)})
    return pd.concat([df, pd.DataFrame(diffs)], ignore_index=True)


def within_between(traces) -> pd.DataFrame:
    """Mean edge statistic within and between communities, by time before the event."""
    rows = []
    for r in traces:
        if r.event_t < 0 or "kappa_within" not in r.signals:
            continue
        kw, kb = r.signals["kappa_within"], r.signals["kappa_between"]
        if np.all(~np.isfinite(kw)):
            continue
        for i, t in enumerate(r.snap_times[: kw.size]):
            rows.append({"seed": r.seed, "sweep_value": r.sweep_value, "t_to_event": int(t - r.event_t),
                         "kappa_within": kw[i], "kappa_between": kb[i]})
    return pd.DataFrame(rows)


def cmd_summarise(out: Path) -> int:
    arms = json.loads((out / "arms.json").read_text())["arms"]
    panels, all_rows, paired, wb, info = {}, [], [], [], {}
    sigs = AGENT + PRICE + CLASSIC + EXPLORATORY
    for arm in arms:
        traces = load_records(out / "runs" / arm)
        if not traces:
            continue
        panel = panel_from(traces, sigs)
        panel["arm"] = arm
        panels[arm] = panel
        all_rows += metrics_for_arm(arm, traces, panel)
        for agent in ("kappa_bar", "density"):
            r = agent_vs_price_lag(panel, agent, PRICE, n_boot=10000)
            paired.append({"arm": arm, "agent": agent, "comparator": "earliest price-side alarm",
                           **{k: r[k] for k in ("n_paired", "median_lag", "ci_lo", "ci_hi",
                                                "frac_agent_first", "p_value")}})
        w = within_between(traces)
        if len(w):
            w["arm"] = arm
            wb.append(w)
        sub = [r for r in traces if not r.supercritical]
        info[arm] = {"n_runs": len(traces), "n_events": int(sum(r.event_t >= 0 for r in traces)),
                     "n_supercritical": int(sum(r.supercritical for r in traces)),
                     "n_subcritical_with_event": int(sum(r.event_t >= 0 for r in sub)),
                     "n_supercritical_without_event": int(sum(r.event_t < 0 for r in traces
                                                              if r.supercritical)),
                     "events_by_level": {f"{v:g}": int(sum(r.event_t >= 0 for r in traces
                                                           if r.sweep_value == v))
                                         for v in sorted({r.sweep_value for r in traces})},
                     "planted_contrast": modularity(arms[arm]), "extra": arms[arm],
                     **coupling_stats(arms[arm], [(r.sweep_value, r.seed) for r in traces])}
    pd.concat(panels.values()).to_csv(out / "per_trajectory.csv", index=False)
    met = pd.DataFrame(all_rows)
    met.to_csv(out / "community_metrics.csv", index=False)
    dens = density_test(panels)
    dens.to_csv(out / "density_increment.csv", index=False)
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(out / "paired_lead.csv", index=False)
    within_level(panels).to_csv(out / "within_level_auroc.csv", index=False)
    if wb:
        pd.concat(wb).to_csv(out / "within_between.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"arms": info}, indent=2, default=float))
    show = met[met.signal.isin(["kappa_bar", "density", "act_collision", "order_param", "srinivasan"])]
    print(show[["arm", "signal", "auroc_pre", "auroc_pre_lo", "auroc_pre_hi", "recall_0.10",
                "far_0.10", "mean_lead_0.10"]].round(3).to_string(index=False))
    print(paired_df.round(3).to_string(index=False))
    print(dens[["arm", "signal", "auroc_residual", "increment", "increment_lo", "increment_hi"]]
          .round(3).to_string(index=False))
    print(json.dumps(info, indent=1, default=float))
    write_tables(out)
    return 0


def _f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def within_level(panels: dict, sigs=("kappa_bar", "density", "order_param")) -> pd.DataFrame:
    """Exploratory: pre-event AUROC inside each coupling level, where the label cannot be
    read off the coupling strength. Levels with fewer than 5 runs in either class are skipped."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for arm, panel in panels.items():
        for sig in sigs:
            d = panel[panel.signal == sig].dropna(subset=["score_pre"])
            for v, g in d.groupby("sweep_value"):
                y = g.has_event.astype(int)
                if min(y.sum(), (1 - y).sum()) < 5:
                    continue
                rows.append({"arm": arm, "signal": sig, "level": float(v), "n_event": int(y.sum()),
                             "n_no_event": int((1 - y).sum()),
                             "auroc_pre": float(roc_auc_score(y, g.score_pre))})
    return pd.DataFrame(rows)


def write_tables(out: Path) -> None:
    """TABLES.md: every number of the study, read back from the CSV and JSON files."""
    info = json.loads((out / "summary.json").read_text())["arms"]
    met = pd.read_csv(out / "community_metrics.csv")
    dens = pd.read_csv(out / "density_increment.csv")
    pl = pd.read_csv(out / "paired_lead.csv")
    L = ["# Community study: tables", "",
         "Generated by `scripts/community_study.py summarise` from `summary.json`, "
         "`community_metrics.csv`, `density_increment.csv` and `paired_lead.csv`.", "",
         "## Arms (summary.json)", "",
         "| arm | p_in | p_out | imitation | planted contrast | Newman Q (sd) | neighbours within / between "
         "| runs | events | subcritical runs with event | events by kappa/kappa_c |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, r in info.items():
        e = r["extra"] or {}
        L.append(f"| {a} | {e.get('p_in', '–')} | {e.get('p_out', '–')} | {e.get('imitation_rate', 0.0)} "
                 f"| {_f(r['planted_contrast'], 2)} | {_f(r['newman_q'], 3)} ({_f(r.get('newman_q_sd'), 3)}) "
                 f"| {_f(r['deg_within'], 1)} / {_f(r['deg_between'], 2)} | {r['n_runs']} | {r['n_events']} "
                 f"| {r['n_subcritical_with_event']} | "
                 + ", ".join(f"{k}: {v}" for k, v in r["events_by_level"].items()) + " |")
    L += ["", "## Detectors before the event (community_metrics.csv)", "",
          "Pre-event AUROC: label has_event, score up to the event or a time-matched pseudo-cut. "
          "Negatives are subcritical runs that never reach the event (calibration = even seeds, "
          "evaluation = odd seeds). Budget 0.10: threshold at the 90th percentile of the calibration "
          "negatives; recall on odd-seed runs with an event, FAR on the evaluation negatives; mean lead "
          "counts a missed event as 0 steps. Recall point: CUSUM (k, h) = (0.5, 2.0); its FAR counts "
          "alarms before the pseudo-cut only, so it is not the paper's whole-run FAR.", ""]
    L += ["| arm | runs with event | negatives (cal / eval) |", "|---|---|---|"]
    for a, g in met.groupby("arm", sort=False):
        r = g.iloc[0]
        L.append(f"| {a} | {int(r.n_pos)} | {int(r.n_neg)} ({int(r.n_neg_cal)} / {int(r.n_neg_eval)}) |")
    L += ["", "| arm | signal | AUROC pre [95% CI] | recall @0.10 [95% CI] | FAR @0.10 | mean lead @0.10 "
          "| median lead if detected @0.10 | recall / pre-cut FAR / median lead at (0.5, 2.0) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in met.iterrows():
        L.append(f"| {r.arm} | {r.signal} | {_f(r.auroc_pre)} [{_f(r.auroc_pre_lo)}, {_f(r.auroc_pre_hi)}] "
                 f"| {_f(r['recall_0.10'])} [{_f(r['recall_0.10_lo'])}, {_f(r['recall_0.10_hi'])}] "
                 f"| {_f(r['far_0.10'])} | {_f(r['mean_lead_0.10'], 0)} "
                 f"| {_f(r['median_lead_detected_0.10'], 0)} "
                 f"| {_f(r.recall_point_recall)} / {_f(r.recall_point_far_precut)} / {_f(r.recall_point_median_lead, 0)} |")
    L += ["", "## Beyond density (density_increment.csv)", "",
          "Residual AUROC: the score after regressing out density. Increment: held-out AUROC of "
          "density + signal minus density alone (logistic fit on even seeds, AUROC on odd seeds); "
          f"95% CIs from {N_BOOT} bootstrap refits.", "",
          "Runs: positives plus subcritical runs without an event (supercritical runs that never "
          "tip are left out, as in the paper's density control); log1p of the pre-event scores.", "",
          "| arm | signal | runs (events) | AUROC signal / density | corr. with density | residual AUROC [95% CI] "
          "| held-out density / + signal | increment [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for _, r in dens.iterrows():
        if " - " in str(r.arm):
            L.append(f"| {r.arm} | {r.signal} | | | | | | {_f(r.increment)} [{_f(r.increment_lo)}, "
                     f"{_f(r.increment_hi)}] |")
        else:
            tag = " (exploratory)" if bool(r.get("exploratory", False)) else ""
            L.append(f"| {r.arm} | {r.signal}{tag} | {int(r.n_runs)} ({int(r.n_events)}) "
                     f"| {_f(r.auroc_signal)} / {_f(r.auroc_density)} "
                     f"| {_f(r.corr_with_density, 2)} | {_f(r.auroc_residual)} [{_f(r.auroc_residual_lo)}, "
                     f"{_f(r.auroc_residual_hi)}] | {_f(r.heldout_density)} / {_f(r.heldout_density_plus)} "
                     f"| {_f(r.increment)} [{_f(r.increment_lo)}, {_f(r.increment_hi)}] |")
    L += ["", "## Same-event lead over the earliest price-side alarm (paired_lead.csv)", "",
          "Lag = earliest price-side alarm minus the agent alarm, on supercritical runs with an event "
          "where both fire before it (the paper's filters); positive = agent first. 95% CI by bootstrap; "
          "p: two-sided exact sign-flip test on the mean lag.", "",
          "| arm | agent signal | paired events | median lag (steps) [95% CI] | agent first | p |",
          "|---|---|---|---|---|---|"]
    for _, r in pl.iterrows():
        L.append(f"| {r.arm} | {r.agent} | {int(r.n_paired)} | {_f(r.median_lag, 0)} [{_f(r.ci_lo, 0)}, "
                 f"{_f(r.ci_hi, 0)}] | {_f(r.frac_agent_first, 2)} | {_f(r.p_value, 4)} |")
    f = out / "within_level_auroc.csv"
    if f.exists():
        wl = pd.read_csv(f)
        L += ["", "## Exploratory: pre-event AUROC within one coupling level (within_level_auroc.csv)", "",
              "Not in the plan. Inside a level the event cannot be predicted from the coupling strength "
              "alone; levels with fewer than 5 runs in either class are left out.", "",
              "| arm | kappa/kappa_c | runs with / without event | kappa_bar | density | order_param |",
              "|---|---|---|---|---|---|"]
        for (a, v), g in wl.groupby(["arm", "level"], sort=False):
            gg = g.set_index("signal")
            r0 = g.iloc[0]
            L.append(f"| {a} | {v:g} | {int(r0.n_event)} / {int(r0.n_no_event)} | "
                     + " | ".join(_f(gg.auroc_pre.get(s_, np.nan)) for s_ in ("kappa_bar", "density", "order_param"))
                     + " |")
    (out / "TABLES.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------- figures
COL = {"meanfield": "#7f7f7f", "moderate": "#6baed6", "high": "#08519c"}
MK = {"meanfield": "o", "moderate": "s", "high": "D"}
WB_SPAN = 300            # steps before the event shown in the within/between figure


def _style():
    import importlib.util
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spec = importlib.util.spec_from_file_location("mft", ROOT / "scripts/make_fig_trace.py")
    mft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mft)
    plt.rcParams.update(mft.PLAIN_STYLE)
    plt.rcParams.update({"axes.spines.right": False, "axes.titlelocation": "left"})
    return plt, mft


def _labels(info):
    return {a: ("mean field" if a == "meanfield" else f"{a} (Q {info[a]['newman_q']:.2f})") for a in info}


def balanced_within_between(w: pd.DataFrame, span: int = WB_SPAN) -> pd.DataFrame:
    """Runs observed at every 10-step bin of the last `span` steps before the event, so the
    curves are not shaped by which runs enter as the window lengthens."""
    w = w.copy()
    w["tb"] = (w.t_to_event // 10) * 10
    w = w[(w.tb >= -span) & (w.tb < 0)]
    need = span // 10
    cov = w.groupby(["arm", "sweep_value", "seed"]).tb.nunique()
    keep = cov[cov >= need].index
    return w.set_index(["arm", "sweep_value", "seed"]).loc[lambda d: d.index.isin(keep)].reset_index()


def build_figures(out: Path) -> dict:
    """The three figures as matplotlib objects, so they can be checked before saving."""
    from matplotlib.colors import to_rgb
    plt, mft = _style()
    met = pd.read_csv(out / "community_metrics.csv")
    dens = pd.read_csv(out / "density_increment.csv")
    info = json.loads((out / "summary.json").read_text())["arms"]
    arms = list(info)
    lab = _labels(info)
    figs = {}

    # 1. metric slate by arm; mean field drawn on top within each row
    order = [("kappa_bar", r"$\bar\kappa_{OR}$"), ("kappa_bar_hop", r"$\bar\kappa_{OR}$, hop"),
             ("kappa_pos_mean", r"$\bar\kappa_{OR}^{+}$"), ("density", "Graph density"),
             ("act_collision", "Action collision"), ("order_param", "Order-param. oracle"),
             ("sandhu", "Price-graph ORC"), ("srinivasan", "Price-graph flow"), ("csad_cck", "CSAD"),
             ("lsv", "LSV")]
    order = [o for o in order if o[0] in set(met.signal)]
    fig, ax = plt.subplots(figsize=(2.55, 3.3))      # with its tick labels, one 3.3-in column
    ys = np.arange(len(order))[::-1]
    off = np.linspace(0.24, -0.24, len(arms))
    for j, a in enumerate(arms):
        m = met[met.arm == a].set_index("signal")
        for y, (s_, _) in zip(ys, order):
            if s_ not in m.index:
                continue
            r = m.loc[s_]
            ax.plot([r.auroc_pre_lo, r.auroc_pre_hi], [y + off[j]] * 2, color=COL.get(a, "k"), lw=0.8)
            ax.plot(r.auroc_pre, y + off[j], MK.get(a, "o"), color=COL.get(a, "k"), ms=3.2,
                    label=lab[a] if y == ys[0] else None)
    ax.axvline(0.5, color="#999999", lw=0.6, ls=":")
    ax.axhline(ys[5] - 0.5, color="#cccccc", lw=0.5)        # agent side above, price/returns below
    ax.set_yticks(ys)
    ax.set_yticklabels([o[1] for o in order])
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    ax.set_xlabel("pre-event AUROC (95% CI)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.0), ncol=3, frameon=False,
              handletextpad=0.1, columnspacing=0.6, borderaxespad=0.2)
    ax.set_title("Agent-side detectors all score\nlower with communities", pad=16, loc="right")
    figs["fig_community_slate"] = fig

    # 2. increment over density
    d0 = dens[dens.arm.isin(arms)]
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    names = {"kappa_bar": r"$\bar\kappa_{OR}$", "kappa_bar_hop": r"$\bar\kappa_{OR}$, hop",
             "kappa_pos_mean": r"$\bar\kappa_{OR}^{+}$"}
    xs = np.arange(len(CURV))
    offx = np.linspace(-0.22, 0.22, len(arms))
    for j, a in enumerate(arms):
        g = d0[d0.arm == a].set_index("signal")
        for i, s_ in enumerate(CURV):
            if s_ not in g.index:
                continue
            r = g.loc[s_]
            x = xs[i] + offx[j]
            ax.plot([x, x], [r.increment_lo, r.increment_hi], color=COL.get(a, "k"), lw=0.8)
            ax.plot(x, r.increment, MK.get(a, "o"), color=COL.get(a, "k"), ms=3.2,
                    label=lab[a] if i == 0 else None)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([names[s_] for s_ in CURV])
    ax.set_xlim(-0.5, len(CURV) - 0.5)
    ax.set_ylabel(r"$\Delta$ held-out AUROC over density")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False,
              handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
    ax.set_title("No curvature summary adds to density", pad=16)
    figs["fig_community_increment"] = fig

    # 3. within vs between community edges, balanced runs only
    f = out / "within_between.csv"
    if f.exists():
        w = balanced_within_between(pd.read_csv(f))
        fig, ax = plt.subplots(figsize=(3.3, 2.1))
        for a in [x for x in arms if x != "meanfield"]:
            g = w[w.arm == a]
            for kind, ls, word in (("kappa_within", "-", "within"), ("kappa_between", (0, (3, 1.5)), "between")):
                s = g.groupby("tb")[kind]
                m, se = s.mean(), s.std() / np.sqrt(s.count())
                c = COL.get(a, "k")
                band = tuple(0.8 + 0.2 * v for v in to_rgb(c))
                ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=band, lw=0)
                ax.plot(m.index, m, color=c, lw=1.0, ls=ls, label=f"{a}, {word}")
        ax.axvline(0, color=mft.EVENT, lw=0.6, ls=(0, (4, 2)))
        ax.set_xlim(-WB_SPAN - 5, 5)
        ax.set_xlabel(r"steps to the event $\tau^\star$")
        ax.set_ylabel(r"mean $\kappa_{OR}$ on edges")
        ax.legend(loc="upper left", ncol=2, frameon=False, handlelength=1.8, columnspacing=0.8)
        ax.margins(y=0.25)
        ax.set_title("Cross-community edges stay less curved", pad=4)
        figs["fig_community_within_between"] = fig
    return figs


def cmd_figures(out: Path) -> int:
    import matplotlib.pyplot as plt
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    for name, fig in build_figures(out).items():
        fig.savefig(fig_dir / f"{name}.pdf", facecolor="white")
        plt.close(fig)
    print(f"figures in {fig_dir}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "pilot", "plan", "run", "summarise", "figures"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=str(ROOT / "results_community"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fn = {"check": lambda: cmd_check(out, min(a.workers, 5)), "pilot": lambda: cmd_pilot(out),
          "plan": lambda: cmd_plan(out), "run": lambda: cmd_run(out, a.workers),
          "summarise": lambda: cmd_summarise(out), "figures": lambda: cmd_figures(out)}[a.step]
    return fn()


if __name__ == "__main__":
    sys.exit(main())
