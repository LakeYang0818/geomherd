"""Does bridge curvature warn before a local herd spreads?

Follow-up study 2 to the AAAI-27 paper (not part of it). In the block-topology CWS
one community herds first. The question is whether the geometry of the agreement
edges that join that community to the rest of the population tells, beyond counting
those edges, whether the herd will spread to a second community.

Events come from the per-community order parameter (`SubstrateOutput.block_order`):
the local herd is the first time some community stays above theta for `hold` steps,
the spread the first time a second one does as well. Which community herds is unknown
until it does, so every score is read from the local herd onward: the CUSUM baseline
is the 10 snapshots that end at the herd, and the score window runs to the spread,
or to a time-matched pseudo-cut on runs that never spread.

Steps (each writes into --out, default results_spread/):
  check      the runner reproduces kappa_bar, density, action collision, the order
             parameter and the price detectors of three saved community-study runs
  pilot      threshold x hold x arm grid on seeds 1000-1009; scores no detector;
             writes pilot.csv and arms.json by the rule in PILOT_RULE
  plan       PLAN.json, then per arm every run's local herd, herded community,
             spread and cut (plan_<arm>.json)
  run        signals of every usable run, from 10 snapshots before the herd to its cut
  summarise  every metric per arm and the bridge test; TABLES.md
  figures    three figures into <out>/figures

    python scripts/spread_study.py check
    python scripts/spread_study.py pilot
    python scripts/spread_study.py plan
    python scripts/spread_study.py run --workers 2
    python scripts/spread_study.py summarise
    python scripts/spread_study.py figures
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("community_study", ROOT / "scripts/community_study.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

from geomherd.baselines import get as get_baseline  # noqa: E402
from geomherd.evaluation.orientation import direction_for  # noqa: E402
from geomherd.evaluation.panel import cusum_trace  # noqa: E402
from geomherd.geometry.agent_graph import build_agent_graph  # noqa: E402
from geomherd.geometry.components import structure_scalars  # noqa: E402
from geomherd.geometry.sign_decomposition import spectrum_scalars  # noqa: E402
from geomherd.pipelines.trajectory import block_oracle_signals, oracle_signals, simulate  # noqa: E402
from geomherd.signals.action_marginal import action_marginal_scalars  # noqa: E402
from geomherd.statistics.auroc import auroc_with_bootstrap_ci  # noqa: E402
from geomherd.statistics.bootstrap import wilson_ci  # noqa: E402

CFG = ROOT / "experiments/E24_spread/config.yaml"
cs.CFG = CFG                      # the community helpers now load this study's config
K_SIGMA, H_SIGMA, BASELINE = cs.K_SIGMA, cs.H_SIGMA, cs.BASELINE
PRICE, CLASSIC, BUDGETS = cs.PRICE, cs.CLASSIC, cs.BUDGETS
N_BOOT = 2000
SEEDS = (200, 280)                # 80 new seeds per coupling level; earlier studies used 0-159
PILOT_SEEDS = (1000, 1010)        # pilot runs are never scored
MIN_START = 200                   # room for the 100-step graph window and a 10-snapshot baseline
CANDIDATES = {
    "moderate": {"topology": "block", "n_blocks": 4, "p_in": 0.5, "p_out": 0.01, "imitation_rate": 0.02},
    "high": {"topology": "block", "n_blocks": 4, "p_in": 1.0, "p_out": 0.01, "imitation_rate": 0.01},
    "high_noimit": {"topology": "block", "n_blocks": 4, "p_in": 1.0, "p_out": 0.01, "imitation_rate": 0.0},
}
THETAS, HOLDS = (0.7, 0.8, 0.9), (1, 50)
RULE = {"min_usable_share": 0.40, "min_class_share": 0.30, "min_median_gap": 50, "max_arms": 2}
PILOT_RULE = ("a setting (arm, theta, hold) passes when >= 40% of its runs herd locally after "
              "step 200, each class (spreads / never spreads) is >= 30% of those runs, and the "
              "median gap from herd to spread is >= 50 steps. Per arm the passing setting with "
              "the most usable runs is kept (ties: more balanced classes, lower theta, shorter "
              "hold); arms are ranked by usable runs and at most two are kept.")
#: Behavioural signals; bridge_* need the herded community, which is known only from the
#: herd onward. Directions come from the paper's orientation registry; the new signals are
#: not in it and default to 'up' (higher = more alarming), declared in PLAN.json.
AGENT = ["kappa_bridge", "bridge_density", "kappa_between", "kappa_within", "kappa_bar",
         "density", "act_collision"]
ORACLE = ["oracle_second", "order_param"]     # privileged: second-most-aligned community, global order
TESTED = ["kappa_bridge", "kappa_between", "kappa_bar"]
CONTROLS = ["bridge_density", "density"]


# ------------------------------------------------------------------ events
def local_events(block_order, theta: float, hold: int = 1) -> tuple[int, int, int]:
    """(local herd time, herded community, spread time); -1 where none.

    A community counts as aligned at t once its order has been above theta on every
    step of [t - hold + 1, t]. The herd is the first t with one aligned community, the
    spread the first t with two (as `SubstrateOutput.event_time`, kind first_block /
    spread, for hold = 1). The herded community is the aligned one with the highest
    order at the herd.
    """
    bo = np.asarray(block_order, dtype=float)
    above = bo > theta
    if hold > 1:
        c = np.vstack([np.zeros((1, bo.shape[1]), int), np.cumsum(above, axis=0)])
        run = np.zeros_like(above)
        run[hold - 1:] = (c[hold:] - c[:-hold]) >= hold
    else:
        run = above
    n = run.sum(axis=1)
    f = np.flatnonzero(n >= 1)
    if not f.size:
        return -1, -1, -1
    t1 = int(f[0])
    cand = np.flatnonzero(run[t1])
    c_star = int(cand[np.argmax(bo[t1, cand])])
    s = np.flatnonzero(n >= 2)
    return t1, c_star, (int(s[0]) if s.size else -1)


def pseudo_cut(t_first: int, sv: float, seed: int, gaps, horizon: int) -> int:
    """Time-matched pseudo-cut for a run that never spreads: its herd time plus a gap
    drawn from the arm's observed herd-to-spread gaps, reproducibly per run."""
    gaps = np.asarray(gaps, dtype=int)
    rng = np.random.default_rng(zlib.crc32(f"{sv:g}|{seed}".encode()))
    g = int(rng.choice(gaps)) if gaps.size else 60
    return int(min(t_first + g, horizon))


def bridge_stats(W: np.ndarray, K: np.ndarray, blocks: np.ndarray, c_star: int) -> tuple[float, float]:
    """Mean edge statistic and edge density on the pairs that join community c_star to
    the rest. K is NaN off the edges, as `OllivierRicciCurvature.compute` returns it."""
    inside = np.asarray(blocks) == c_star
    cross = inside[:, None] ^ inside[None, :]
    iu = np.triu_indices(W.shape[0], 1)
    m = cross[iu]
    k = K[iu][m]
    e = W[iu][m] > 0
    fin = np.isfinite(k) & e
    return (float(k[fin].mean()) if fin.any() else np.nan), float(e.mean()) if e.size else np.nan


# ------------------------------------------------------------------ runs
def _name(sv, seed) -> str:
    return cs._name(sv, seed)


def series(extra: dict, sv: float, seed: int, c_star: int, ia: int, ib: int, with_price: bool = True):
    """Snapshots ia..ib-1 of one run: times and every signal."""
    cfg = cs.arm_cfg(extra)
    a, ag, orc, _, scfg = cs._tools(cfg)
    out = simulate(cfg, sv, seed)
    A = out.actions
    times_all = np.arange(ag.window, A.shape[0] + 1, a.snap_every, dtype=int)
    times = times_all[ia:ib]
    blocks = out.agent_block
    rec = {k: [] for k in AGENT}
    iu = None
    for t in times:
        win = A[t - ag.window:t]
        W = build_agent_graph(win, ag)
        K = orc.compute(W)
        iu = np.triu_indices(W.shape[0], 1) if iu is None else iu
        v = K[iu]
        fin = np.isfinite(v)
        rec["kappa_bar"].append(float(spectrum_scalars(v[fin], scfg)["kappa_bar"]))
        rec["density"].append(structure_scalars(W, ag.min_component)["density"])
        rec["act_collision"].append(action_marginal_scalars(win, ag.null_action)["act_collision"])
        if blocks is not None:
            same = (blocks[:, None] == blocks[None, :])[iu]
            rec["kappa_within"].append(float(v[fin & same].mean()) if (fin & same).any() else np.nan)
            rec["kappa_between"].append(float(v[fin & ~same].mean()) if (fin & ~same).any() else np.nan)
            kb, bd = bridge_stats(W, K, blocks, c_star)
        else:
            rec["kappa_within"].append(np.nan)
            rec["kappa_between"].append(np.nan)
            kb, bd = np.nan, np.nan
        rec["kappa_bridge"].append(kb)
        rec["bridge_density"].append(bd)
    sig = {k: np.asarray(v, dtype=float) for k, v in rec.items()}
    sig["order_param"] = np.asarray(oracle_signals(out.order_parameter, times, ag.window)["order_param"])
    sig["oracle_second"] = np.asarray(block_oracle_signals(out.block_order, times)["block_order_second"])
    if with_price:
        ctx = {"actions": A, "returns": out.returns, "trades": out.trades, "window": ag.window,
               "snap_every": a.snap_every, "corr_threshold": a.corr_graph.threshold,
               "curv_method": a.curvature.method, "alpha": a.curvature.alpha}
        for name in PRICE + CLASSIC:
            sig[name] = np.asarray(get_baseline(name).fn(ctx), dtype=float)[ia:ib]
    return times, sig


def compute_run(job):
    arm, extra, sv, seed, path, t1, c_star, t2, cut = job
    cfg = cs.arm_cfg(extra)
    a = cfg.alarm_rule
    w = a.agent_graph.window
    i_herd = (t1 - w) // a.snap_every            # last snapshot whose window ends at or before the herd
    i_cut = (cut - w) // a.snap_every            # last snapshot whose window ends at or before the cut
    ia = i_herd - BASELINE + 1
    times, sig = series(extra, sv, seed, c_star, ia, i_cut + 1)
    tmp = str(path) + ".part"
    with open(tmp, "wb") as fh:
        np.savez(fh, times=times, t_first=t1, c_star=c_star, t_spread=t2, cut=cut,
                 spreads=bool(t2 >= 0), sweep_value=sv, seed=seed, arm=arm, **sig)
    os.replace(tmp, path)
    return path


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


# ------------------------------------------------------------------ check
CHECK_RUNS = [("high", 1.8, 87), ("high", 0.8, 114), ("moderate", 1.2, 101)]
CHECK_KEYS = ["kappa_bar", "density", "act_collision", "order_param"] + PRICE + CLASSIC


def cmd_check(out: Path) -> int:
    """Shared signals must match the community study's saved runs exactly."""
    arms = json.loads((ROOT / "results_community/arms.json").read_text())["arms"]
    rows, ok = [], True
    for arm, sv, sd in CHECK_RUNS:
        ref = np.load(ROOT / "results_community/runs" / arm / _name(sv, sd))
        n = int(ref["times"].size if ref["kappa_bar"].size == ref["times"].size else ref["kappa_bar"].size)
        n = min(n, 40)
        times, sig = series(arms[arm], sv, sd, 0, 0, n)
        for k in CHECK_KEYS:
            r = np.asarray(ref[k], dtype=float)[:n]
            same = bool(np.array_equal(r, sig[k][:r.size], equal_nan=True))
            ok &= same
            rows.append({"arm": arm, "sweep_value": sv, "seed": sd, "signal": k, "n": int(r.size),
                         "identical": same})
    pd.DataFrame(rows).to_csv(out / "check.csv", index=False)
    g = pd.DataFrame(rows).groupby("signal").identical.all()
    print(g.to_string())
    print("check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ------------------------------------------------------------------ pilot
def _event_rows(extra, seeds):
    cfg = cs.arm_cfg(extra)
    rows = []
    for sv in cfg.substrate.sweep_values:
        for sd in range(*seeds):
            o = simulate(cfg, sv, sd)
            for th in THETAS:
                for hold in HOLDS:
                    t1, c, t2 = local_events(o.block_order, th, hold)
                    rows.append({"sweep_value": float(sv), "seed": sd, "theta": th, "hold": hold,
                                 "t_first": t1, "c_star": c, "t_spread": t2})
    return pd.DataFrame(rows)


def summarise_pilot(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, th, hold), d in ev.groupby(["arm", "theta", "hold"], sort=False):
        u = d[d.t_first >= MIN_START]
        sp = u.t_spread >= 0
        gap = (u.t_spread - u.t_first)[sp]
        r = {"arm": arm, "theta": th, "hold": hold, "n_runs": len(d),
             "usable_share": len(u) / len(d), "n_usable": len(u),
             "spread_share": float(sp.mean()) if len(u) else np.nan,
             "median_gap": float(gap.median()) if len(gap) else np.nan}
        r["passes"] = bool(r["usable_share"] >= RULE["min_usable_share"]
                           and len(u) and min(r["spread_share"], 1 - r["spread_share"]) >= RULE["min_class_share"]
                           and np.isfinite(r["median_gap"]) and r["median_gap"] >= RULE["min_median_gap"])
        rows.append(r)
    return pd.DataFrame(rows)


def choose_arms(g: pd.DataFrame) -> dict:
    """The pilot rule applied to its table (see PILOT_RULE)."""
    p = g[g.passes.astype(bool)].copy()
    if p.empty:
        return {}
    p["balance"] = np.minimum(p.spread_share, 1 - p.spread_share)
    best = (p.sort_values(["usable_share", "balance", "theta", "hold"], ascending=[False, False, True, True])
              .groupby("arm", sort=False).head(1))
    keep = best.head(RULE["max_arms"])
    return {r.arm: {"extra": CANDIDATES[r.arm], "theta": float(r.theta), "hold": int(r.hold)}
            for r in keep.itertuples()}


def cmd_pilot(out: Path) -> int:
    ev = pd.concat([_event_rows(extra, PILOT_SEEDS).assign(arm=arm) for arm, extra in CANDIDATES.items()],
                   ignore_index=True)
    ev.to_csv(out / "pilot_events.csv", index=False)
    g = summarise_pilot(ev)
    g.to_csv(out / "pilot.csv", index=False)
    arms = choose_arms(g)
    (out / "arms.json").write_text(json.dumps({"rule": PILOT_RULE, "arms": arms}, indent=2))
    print(g.round(3).to_string(index=False))
    print(json.dumps(arms, indent=2))
    return 0 if arms else 1


# ------------------------------------------------------------------ plan / run
def plan_arm(arm: str, spec: dict) -> list[dict]:
    cfg = cs.arm_cfg(spec["extra"])
    H = cfg.substrate.horizon
    runs = []
    for sv in cfg.substrate.sweep_values:
        for sd in range(*SEEDS):
            o = simulate(cfg, sv, sd)
            t1, c, t2 = local_events(o.block_order, spec["theta"], spec["hold"])
            runs.append({"name": _name(sv, sd), "sweep_value": float(sv), "seed": sd, "t_first": t1,
                         "c_star": c, "t_spread": t2, "usable": bool(t1 >= MIN_START)})
    gaps = [r["t_spread"] - r["t_first"] for r in runs if r["usable"] and r["t_spread"] >= 0]
    for r in runs:
        if r["usable"]:
            r["cut"] = (r["t_spread"] if r["t_spread"] >= 0
                        else pseudo_cut(r["t_first"], r["sweep_value"], r["seed"], gaps, H))
    return runs


def cmd_plan(out: Path) -> int:
    arms = json.loads((out / "arms.json").read_text())["arms"]
    if not (out / "PLAN.json").exists():
        plan = {
            "written_utc": datetime.now(timezone.utc).isoformat(),
            "design": str(CFG.relative_to(ROOT)),
            "question": "once one community has herded, does the geometry of the edges joining it "
                        "to the rest tell, beyond counting those edges, whether the herd spreads",
            "arms": arms, "pilot_rule": PILOT_RULE,
            "seeds_per_level": list(SEEDS), "min_herd_time": MIN_START,
            "signals": {"agent": AGENT, "oracle": ORACLE, "price": PRICE, "classic": CLASSIC},
            "directions": {s: direction_for(s) for s in AGENT + ORACLE + PRICE + CLASSIC},
            "scoring": "CUSUM (k=0.5) with its baseline on the 10 snapshots ending at the herd; score = "
                       "peak excursion after the herd up to the spread or a time-matched pseudo-cut",
            "label": "the herd spreads to a second community before the horizon",
            "metrics": ["pre-spread AUROC with 95% bootstrap CI",
                        "recall, FAR and lead at budgets 0.05/0.10/0.20: thresholds on even-seed runs "
                        "that never spread, scored on odd seeds",
                        "recall, FAR and median lead at (k, h) = (0.5, 2.0)"],
            "primary_test": "per arm, held-out AUROC increment of kappa_bridge over bridge_density + "
                            "density (logistic on log1p scores, fit on even seeds, AUROC on odd seeds), "
                            f"{N_BOOT} bootstrap refits; passes when the 95% CI is above 0",
            "secondary": ["the same increment for kappa_between and kappa_bar",
                          "residual AUROC of each after the controls"],
            "commitment": "reported whatever the outcome",
        }
        (out / "PLAN.json").write_text(json.dumps(plan, indent=2))
    for arm, spec in arms.items():
        f = out / f"plan_{arm}.json"
        if f.exists():
            continue
        print(f"planning {arm}: {len(range(*SEEDS)) * 5} runs", flush=True)
        f.write_text(json.dumps(plan_arm(arm, spec), indent=1))
    return 0


def cmd_run(out: Path, workers: int) -> int:
    arms = json.loads((out / "arms.json").read_text())["arms"]
    jobs = []
    for arm, spec in arms.items():
        d = out / "runs" / arm
        d.mkdir(parents=True, exist_ok=True)
        for r in json.loads((out / f"plan_{arm}.json").read_text()):
            if r["usable"]:
                jobs.append((arm, spec["extra"], r["sweep_value"], r["seed"], str(d / r["name"]),
                             r["t_first"], r["c_star"], r["t_spread"], r["cut"]))
    _pool(jobs, workers)
    return 0


# ------------------------------------------------------------------ scoring
def score_series(x, signal: str, times, t_spread: int):
    """CUSUM read from the herd on: (score, alarm time at h, full CUSUM, post times).

    x[:BASELINE] is the baseline that ends at the herd; everything after is the window."""
    x = np.asarray(x, dtype=float)
    if direction_for(signal) == "down":
        x = -x
    S = cusum_trace(x, BASELINE, K_SIGMA)[0]
    post, pt = S[BASELINE:], np.asarray(times)[BASELINE:]
    score = float(post.max()) if post.size else 0.0
    hit = np.flatnonzero(post > H_SIGMA)
    return score, (int(pt[hit[0]]) if hit.size else -1), post, pt


def load_panel(out: Path, arm: str) -> tuple[pd.DataFrame, list]:
    rows, recs = [], []
    for f in sorted((out / "runs" / arm).glob("*.npz")):
        z = np.load(f)
        rec = {k: z[k] for k in z.files}
        recs.append(rec)
        for s in AGENT + ORACLE + PRICE + CLASSIC:
            if s not in rec:
                continue
            sc, al, _, _ = score_series(rec[s], s, rec["times"], int(rec["t_spread"]))
            rows.append({"arm": arm, "signal": s, "sweep_value": float(rec["sweep_value"]),
                         "seed": int(rec["seed"]), "spreads": bool(rec["spreads"]),
                         "t_first": int(rec["t_first"]), "t_spread": int(rec["t_spread"]),
                         "cut": int(rec["cut"]), "n_post": int(rec["times"].size - BASELINE),
                         "score": sc, "alarm_t": al, "fired": al >= 0,
                         "lead": (int(rec["t_spread"]) - al) if (al >= 0 and rec["spreads"]) else np.nan})
    return pd.DataFrame(rows), recs


def metrics(arm: str, panel: pd.DataFrame, recs: list) -> list[dict]:
    out = []
    for s in AGENT + ORACLE + PRICE + CLASSIC:
        d = panel[panel.signal == s]
        if not len(d):
            continue
        r = auroc_with_bootstrap_ci(d.score.to_numpy(float), d.spreads.astype(int).to_numpy(), n_boot=N_BOOT)
        pos, neg = d[d.spreads], d[~d.spreads]
        row = {"arm": arm, "signal": s, "auroc": r["auroc"], "auroc_lo": r["ci"][0], "auroc_hi": r["ci"][1],
               "n_pos": len(pos), "n_neg": len(neg),
               "n_neg_cal": int((neg.seed % 2 == 0).sum()), "n_neg_eval": int((neg.seed % 2 == 1).sum()),
               "point_recall": float(pos.fired.mean()) if len(pos) else np.nan,
               "point_far": float(neg.fired.mean()) if len(neg) else np.nan,
               "point_median_lead": float(pos.lead.median()) if pos.lead.notna().any() else np.nan}
        cal = neg[neg.seed % 2 == 0].score
        ev_neg = neg[neg.seed % 2 == 1].score
        odd_pos = [x for x in recs if bool(x["spreads"]) and int(x["seed"]) % 2 == 1 and s in x]
        for b in BUDGETS:
            if not len(cal):
                continue
            h = float(np.quantile(cal, 1 - b))
            leads = []
            for x in odd_pos:
                _, _, post, pt = score_series(x[s], s, x["times"], int(x["t_spread"]))
                hit = np.flatnonzero(post > h)
                leads.append(float(int(x["t_spread"]) - pt[hit[0]]) if hit.size else np.nan)
            leads = np.asarray(leads, dtype=float)
            det = np.isfinite(leads)
            lo, hi = wilson_ci(int(det.sum()), len(leads)) if len(leads) else (np.nan, np.nan)
            tag = f"{b:.2f}"
            row.update({f"recall_{tag}": det.mean() if len(leads) else np.nan,
                        f"recall_{tag}_lo": lo, f"recall_{tag}_hi": hi,
                        f"far_{tag}": float((ev_neg > h).mean()) if len(ev_neg) else np.nan,
                        f"mean_lead_{tag}": float(np.where(det, leads, 0.0).mean()) if len(leads) else np.nan,
                        f"median_lead_detected_{tag}": float(np.median(leads[det])) if det.any() else np.nan})
        out.append(row)
    return out


def _design(panel: pd.DataFrame, sig: str):
    w = panel[panel.signal.isin([sig] + CONTROLS)].pivot_table(
        index=["sweep_value", "seed"], columns="signal", values="score")
    lab = panel[panel.signal == sig].set_index(["sweep_value", "seed"]).spreads.astype(int)
    X = w.join(lab.rename("y"), how="inner").dropna()
    x = np.log1p(X[[sig] + CONTROLS].clip(lower=0))
    return x, X.y.to_numpy(), (X.index.get_level_values("seed") % 2 == 0)


def _inc_stats(x, y, even, sig):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import roc_auc_score
    resid = x[sig] - LinearRegression().fit(x[CONTROLS], x[sig]).predict(x[CONTROLS])
    m_c = LogisticRegression().fit(x.loc[even, CONTROLS], y[even])
    m_f = LogisticRegression().fit(x.loc[even, CONTROLS + [sig]], y[even])
    a_c = roc_auc_score(y[~even], m_c.decision_function(x.loc[~even, CONTROLS]))
    a_f = roc_auc_score(y[~even], m_f.decision_function(x.loc[~even, CONTROLS + [sig]]))
    return {"auroc_signal": roc_auc_score(y, x[sig]), "auroc_residual": roc_auc_score(y, resid),
            "heldout_controls": a_c, "heldout_plus": a_f, "increment": a_f - a_c,
            "corr_with_bridge_density": float(np.corrcoef(x[sig], x["bridge_density"])[0, 1])}


def increment_test(panels: dict, seed: int = 0) -> pd.DataFrame:
    """Held-out AUROC increment over bridge density + density, with a bootstrap that
    resamples runs within the calibration (even) and evaluation (odd) halves and refits."""
    rng = np.random.default_rng(seed)
    rows = []
    for arm, panel in panels.items():
        for sig in TESTED:
            x, y, even = _design(panel, sig)
            if len(set(y[even])) < 2 or len(set(y[~even])) < 2:
                continue
            est = _inc_stats(x, y, even, sig)
            ie, io = np.flatnonzero(even), np.flatnonzero(~even)
            bs = []
            for _ in range(N_BOOT):
                idx = np.r_[rng.choice(ie, ie.size), rng.choice(io, io.size)]
                yy = y[idx]
                if len(set(yy[:ie.size])) < 2 or len(set(yy[ie.size:])) < 2:
                    continue
                ev = np.r_[np.ones(ie.size, bool), np.zeros(io.size, bool)]
                b = _inc_stats(x.iloc[idx].reset_index(drop=True), yy, ev, sig)
                bs.append((b["auroc_residual"], b["increment"]))
            bs = np.asarray(bs)
            rows.append({"arm": arm, "signal": sig, "primary": sig == "kappa_bridge",
                         "controls": "+".join(CONTROLS), "n_runs": int(len(y)), "n_spread": int(y.sum()),
                         **est,
                         "auroc_residual_lo": float(np.percentile(bs[:, 0], 2.5)),
                         "auroc_residual_hi": float(np.percentile(bs[:, 0], 97.5)),
                         "increment_lo": float(np.percentile(bs[:, 1], 2.5)),
                         "increment_hi": float(np.percentile(bs[:, 1], 97.5)),
                         "n_boot": int(len(bs))})
    return pd.DataFrame(rows)


def around_herd(recs: list, arm: str, after: int = 60) -> pd.DataFrame:
    """Bridge signals by steps since the herd, for runs observed at least `after` steps past it."""
    rows = []
    for x in recs:
        if int(x["cut"]) - int(x["t_first"]) < after:
            continue
        for t, kb, bd in zip(x["times"], x["kappa_bridge"], x["bridge_density"]):
            dt = int(t) - int(x["t_first"])
            if dt <= after:
                rows.append({"arm": arm, "sweep_value": float(x["sweep_value"]), "seed": int(x["seed"]),
                             "spreads": bool(x["spreads"]), "dt": dt, "kappa_bridge": kb,
                             "bridge_density": bd})
    return pd.DataFrame(rows)


def cmd_summarise(out: Path) -> int:
    arms = json.loads((out / "arms.json").read_text())["arms"]
    panels, mets, info, ah = {}, [], {}, []
    for arm, spec in arms.items():
        panel, recs = load_panel(out, arm)
        plan = json.loads((out / f"plan_{arm}.json").read_text())
        panels[arm] = panel
        mets += metrics(arm, panel, recs)
        ah.append(around_herd(recs, arm))
        usable = [r for r in plan if r["usable"]]
        gaps = [r["t_spread"] - r["t_first"] for r in usable if r["t_spread"] >= 0]
        info[arm] = {**spec, "n_runs": len(plan), "n_usable": len(usable), "n_scored": len(recs),
                     "n_spread": int(sum(r["t_spread"] >= 0 for r in usable)),
                     "median_gap": float(np.median(gaps)) if gaps else None,
                     "usable_by_level": {f"{v:g}": int(sum(r["usable"] for r in plan if r["sweep_value"] == v))
                                         for v in sorted({r["sweep_value"] for r in plan})},
                     **cs.coupling_stats(spec["extra"], [(r["sweep_value"], r["seed"]) for r in plan[:40]])}
    pd.concat(panels.values()).to_csv(out / "per_trajectory.csv", index=False)
    met = pd.DataFrame(mets)
    met.to_csv(out / "spread_metrics.csv", index=False)
    inc = increment_test(panels)
    inc.to_csv(out / "spread_increment.csv", index=False)
    pd.concat(ah, ignore_index=True).to_csv(out / "around_herd.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"arms": info}, indent=1, default=float))
    write_tables(out)
    print(met[["arm", "signal", "auroc", "auroc_lo", "auroc_hi", "recall_0.10", "far_0.10",
               "mean_lead_0.10"]].round(3).to_string(index=False))
    print(inc[["arm", "signal", "auroc_residual", "increment", "increment_lo", "increment_hi"]]
          .round(3).to_string(index=False))
    return 0


_f = cs._f


def write_tables(out: Path) -> None:
    info = json.loads((out / "summary.json").read_text())["arms"]
    met = pd.read_csv(out / "spread_metrics.csv")
    inc = pd.read_csv(out / "spread_increment.csv")
    L = ["# Spread study: tables", "",
         "Generated by `scripts/spread_study.py summarise` from `summary.json`, `spread_metrics.csv` "
         "and `spread_increment.csv`.", "", "## Arms (summary.json)", "",
         "| arm | p_in / p_out | imitation | theta / hold | runs | herd after step 200 | scored "
         "| of those spread | median herd-to-spread gap (steps) | Newman Q |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a, r in info.items():
        e = r["extra"]
        L.append(f"| {a} | {e['p_in']} / {e['p_out']} | {e['imitation_rate']} | {r['theta']} / {r['hold']} "
                 f"| {r['n_runs']} | {r['n_usable']} | {r['n_scored']} | {r['n_spread']} "
                 f"| {_f(r['median_gap'], 0)} | {_f(r['newman_q'], 3)} |")
    L += ["", "## Detectors from the local herd to the spread (spread_metrics.csv)", "",
          "Label: the herd spreads to a second community. Score: peak CUSUM excursion after the herd, "
          "baseline = the 10 snapshots ending at the herd. Negatives: usable runs that never spread "
          "(calibration = even seeds, evaluation = odd seeds). Budget 0.10: threshold at the 90th "
          "percentile of the calibration negatives; recall on odd-seed runs that spread; mean lead "
          "counts a miss as 0. Operating point: (k, h) = (0.5, 2.0). oracle_second and order_param "
          "read the true community and population order and bound what is knowable.", "",
          "| arm | runs that spread | negatives (cal / eval) |", "|---|---|---|"]
    for a, g in met.groupby("arm", sort=False):
        r = g.iloc[0]
        L.append(f"| {a} | {int(r.n_pos)} | {int(r.n_neg)} ({int(r.n_neg_cal)} / {int(r.n_neg_eval)}) |")
    L += ["", "| arm | signal | AUROC [95% CI] | recall @0.10 [95% CI] | FAR @0.10 | mean lead @0.10 "
          "| median lead if detected @0.10 | recall / FAR / median lead at (0.5, 2.0) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in met.iterrows():
        L.append(f"| {r.arm} | {r.signal} | {_f(r.auroc)} [{_f(r.auroc_lo)}, {_f(r.auroc_hi)}] "
                 f"| {_f(r.get('recall_0.10'))} [{_f(r.get('recall_0.10_lo'))}, {_f(r.get('recall_0.10_hi'))}] "
                 f"| {_f(r.get('far_0.10'))} | {_f(r.get('mean_lead_0.10'), 0)} "
                 f"| {_f(r.get('median_lead_detected_0.10'), 0)} "
                 f"| {_f(r.point_recall)} / {_f(r.point_far)} / {_f(r.point_median_lead, 0)} |")
    L += ["", "## Beyond counting the bridge edges (spread_increment.csv)", "",
          "Held-out AUROC of bridge_density + density, and of the same plus the signal (logistic on "
          f"log1p scores, fit on even seeds, AUROC on odd seeds); 95% CIs from {N_BOOT} bootstrap "
          "refits. Residual AUROC: the signal after regressing out both controls. The primary test is "
          "kappa_bridge: it passes when the increment's CI is above 0.", "",
          "| arm | signal | runs (spread) | AUROC signal | corr. with bridge density | residual AUROC [95% CI] "
          "| held-out controls / + signal | increment [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for _, r in inc.iterrows():
        tag = " (primary)" if bool(r.primary) else ""
        L.append(f"| {r.arm} | {r.signal}{tag} | {int(r.n_runs)} ({int(r.n_spread)}) | {_f(r.auroc_signal)} "
                 f"| {_f(r.corr_with_bridge_density, 2)} | {_f(r.auroc_residual)} [{_f(r.auroc_residual_lo)}, "
                 f"{_f(r.auroc_residual_hi)}] | {_f(r.heldout_controls)} / {_f(r.heldout_plus)} "
                 f"| {_f(r.increment)} [{_f(r.increment_lo)}, {_f(r.increment_hi)}] |")
    (out / "TABLES.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------ figures
LABEL = {"kappa_bridge": r"$\kappa_{OR}$, bridges", "bridge_density": "Bridge density",
         "kappa_between": r"$\kappa_{OR}$, all cross edges", "kappa_within": r"$\kappa_{OR}$, within",
         "kappa_bar": r"$\bar\kappa_{OR}$", "density": "Graph density", "act_collision": "Action collision",
         "oracle_second": "Second community (oracle)", "order_param": "Order param. (oracle)",
         "sandhu": "Price-graph ORC", "srinivasan": "Price-graph flow", "csad_cck": "CSAD", "lsv": "LSV"}
SLATE = ["kappa_bridge", "bridge_density", "kappa_between", "kappa_bar", "density", "act_collision",
         "oracle_second", "sandhu", "srinivasan", "csad_cck", "lsv"]
SPREAD_COL = {True: "#b2182b", False: "#4d4d4d"}


def build_figures(out: Path) -> dict:
    from matplotlib.colors import to_rgb
    plt, mft = cs._style()
    met = pd.read_csv(out / "spread_metrics.csv")
    inc = pd.read_csv(out / "spread_increment.csv")
    info = json.loads((out / "summary.json").read_text())["arms"]
    arms = list(info)
    col = dict(zip(arms, ["#08519c", "#6baed6"]))
    mk = dict(zip(arms, ["D", "s"]))
    lab = {a: f"{a} (θ {info[a]['theta']:g})" for a in arms}
    figs = {}

    order = [s for s in SLATE if s in set(met.signal)]
    fig, ax = plt.subplots(figsize=(2.55, 3.1))
    ys = np.arange(len(order))[::-1]
    off = np.linspace(0.14, -0.14, len(arms)) if len(arms) > 1 else [0.0]
    for j, a in enumerate(arms):
        m = met[met.arm == a].set_index("signal")
        for y, s in zip(ys, order):
            if s in m.index:
                r = m.loc[s]
                ax.plot([r.auroc_lo, r.auroc_hi], [y + off[j]] * 2, color=col[a], lw=0.8)
                ax.plot(r.auroc, y + off[j], mk[a], color=col[a], ms=3.2, label=lab[a] if y == ys[0] else None)
    ax.axvline(0.5, color="#999999", lw=0.6, ls=":")
    k = order.index("oracle_second") if "oracle_second" in order else None
    if k is not None:
        ax.axhline(ys[k] + 0.5, color="#cccccc", lw=0.5)
        ax.axhline(ys[k] - 0.5, color="#cccccc", lw=0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABEL.get(s, s) for s in order])
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    ax.set_xlabel("AUROC, will the herd spread? (95% CI)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 1.0), ncol=2, frameon=False,
              handletextpad=0.1, columnspacing=0.6, borderaxespad=0.2)
    figs["fig_spread_slate"] = fig

    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    xs = np.arange(len(TESTED))
    offx = np.linspace(-0.12, 0.12, len(arms)) if len(arms) > 1 else [0.0]
    for j, a in enumerate(arms):
        g = inc[inc.arm == a].set_index("signal")
        for i, s in enumerate(TESTED):
            if s in g.index:
                r = g.loc[s]
                ax.plot([xs[i] + offx[j]] * 2, [r.increment_lo, r.increment_hi], color=col[a], lw=0.8)
                ax.plot(xs[i] + offx[j], r.increment, mk[a], color=col[a], ms=3.2,
                        label=lab[a] if i == 0 else None)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[s] for s in TESTED])
    ax.set_xlim(-0.5, len(TESTED) - 0.5)
    ax.set_ylabel(r"$\Delta$ held-out AUROC" "\n" "over bridge + graph density")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
    figs["fig_spread_increment"] = fig

    ah = pd.read_csv(out / "around_herd.csv")
    a0 = arms[0]
    d0 = ah[ah.arm == a0]
    fig, axs = plt.subplots(2, 1, figsize=(3.3, 3.2), sharex=True)
    for ax, key, yl in zip(axs, ["kappa_bridge", "bridge_density"], [r"mean $\kappa_{OR}$ on bridges", "bridge density"]):
        for sp in (True, False):
            g = d0[d0.spreads == sp].groupby("dt")[key]
            m, se = g.mean(), g.std() / np.sqrt(g.count())
            n = d0[d0.spreads == sp].groupby(["sweep_value", "seed"]).ngroups
            c = SPREAD_COL[sp]
            band = tuple(0.82 + 0.18 * v for v in to_rgb(c))     # a solid tint, no transparency
            ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=band, lw=0)
            ax.plot(m.index, m, color=c, lw=1.0, ls="-" if sp else (0, (3, 1.5)),
                    label=f"spreads (n={n})" if sp else f"never spreads (n={n})")
        ax.axvline(0, color="#999999", lw=0.6, ls=":")
        ax.set_ylabel(yl)
    axs[1].set_xlabel("steps since the local herd")
    axs[0].legend(loc="upper left", frameon=False, ncol=2)
    figs["fig_spread_around_herd"] = fig
    return figs


def cmd_figures(out: Path) -> int:
    import matplotlib.pyplot as plt
    d = out / "figures"
    d.mkdir(exist_ok=True)
    for name, fig in build_figures(out).items():
        fig.savefig(d / f"{name}.pdf", facecolor="white")
        plt.close(fig)
    print(f"figures in {d}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "pilot", "plan", "run", "summarise", "figures"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=str(ROOT / "results_spread"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    return {"check": lambda: cmd_check(out), "pilot": lambda: cmd_pilot(out), "plan": lambda: cmd_plan(out),
            "run": lambda: cmd_run(out, a.workers), "summarise": lambda: cmd_summarise(out),
            "figures": lambda: cmd_figures(out)}[a.step]()


if __name__ == "__main__":
    sys.exit(main())
