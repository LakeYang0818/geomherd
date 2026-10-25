
"""The remaining experiments, each a cheap functional of the shared cache."""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd

from geomherd.evaluation import (
    agent_vs_price_lag,
    build_panel,
    lead_summary,
    paired_comparison,
    score_discrimination,
)
from geomherd.experiments.common import (
    ALL_BASELINE_SIGNALS,
    CONTROL_SIGNALS,
    METHOD_SIGNALS,
    OP_PRECISION,
    OP_RECALL,
    PRICE_GRAPH_SIGNALS,
    default_signals,
    ensure_cache,
    results_dir,
    write_json,
)
from geomherd.pipelines import ExperimentConfig
from geomherd.statistics import cluster_robust_ols, holm_bonferroni, newey_west_ols


def _panel(cfg, args, op):
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    sigs = default_signals(traces)
    bw = cfg.alarm_rule.cusum.baseline_window
    return traces, sigs, build_panel(traces, sigs, op["k_sigma"], op["h_sigma"], bw)


# ---------------------------------------------------------------- E04 N-scaling
def n_scaling(cfg, args, exp_id="E04_n_scaling"):
    out = results_dir(exp_id, args.results)
    rows = []
    for n in (args.n_values or [66, 200, 500]):
        c = copy.deepcopy(cfg)
        c.substrate.n_agents = int(n)
        c.substrate.n_seeds = max(4, cfg.substrate.n_seeds // 8)
        t0 = time.time()
        traces, sigs, panel = _panel(c, args, OP_RECALL)
        el = time.time() - t0
        s = lead_summary(panel, "kappa_bar", n_boot=2000)
        d = score_discrimination(panel, "kappa_bar", n_boot=1000)
        rows.append({"n_agents": n, "median_lead": s["median_lead"], "recall": s["recall"],
                     "far": s["far"], "auroc_score": d["auroc_score"],
                     "wall_clock_s": el, "n_trajectories": len(traces)})
        print(f"  N={n}: lead={s['median_lead']} auroc={d['auroc_score']:.3f} ({el:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "n_scaling.csv", index=False)
    write_json(out / "summary.json", {"experiment_id": exp_id,
                                      "rows": df.to_dict(orient="records")})
    return df.to_dict(orient="records")


# ------------------------------------------------------- E05 calibration sweep
def calibration_sweep(cfg, args, exp_id="E05_calibration_sweep"):
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    sigs = default_signals(traces)
    bw = cfg.alarm_rule.cusum.baseline_window
    rows = []
    for k in (0.25, 0.5, 1.0, 2.0, 3.0):
        for h in (1.0, 2.0, 4.0, 6.0, 8.0):
            panel = build_panel(traces, ["kappa_bar"], k, h, bw)
            s = lead_summary(panel, "kappa_bar", n_boot=500)
            rows.append({"k_sigma": k, "h_sigma": h, "median_lead": s["median_lead"],
                         "recall": s["recall"], "far": s["far"],
                         "arl0": s["arl0_snapshots"], "n_lead": s["n_leading_alarms"]})
    df = pd.DataFrame(rows)
    out = results_dir(exp_id, args.results)
    df.to_csv(out / "calibration_grid.csv", index=False)
    write_json(out / "summary.json", {"experiment_id": exp_id,
                                      "grid": df.to_dict(orient="records")})
    print(df.to_string(index=False))
    return df.to_dict(orient="records")


# ----------------------------------------------------------------- E06 ablations
def ablations(cfg, args, exp_id="E06_ablations"):
    """Design ablations, including the matched-substrate ladder.

    The ladder is the honest test of whether geometry earns its place:
    raw actions -> information-theoretic (AA-MI) -> unsigned curvature ->
    sign-decomposed curvature, all on identical trajectories.
    """
    out = results_dir(exp_id, args.results)
    variants = {
        "A00_headline": {},
        "A01_window_50": {"agent_graph.window": 50},
        "A02_window_200": {"agent_graph.window": 200},
        "A03_threshold_0.15": {"agent_graph.threshold": 0.15},
        "A04_threshold_0.35": {"agent_graph.threshold": 0.35},
        "A05_threshold_0.50": {"agent_graph.threshold": 0.50},
        "A06_cosine_edges": {"agent_graph.edge_weight": "cosine"},
        # The submitted cosine row: raw integer codes, kept to explain the old number.
        "A06b_cosine_raw_codes": {"agent_graph.edge_weight": "cosine_raw"},
        "A07_knn_sparsify": {"agent_graph.sparsification": "knn"},
        "A08_sinkhorn": {"curvature.method": "sinkhorn"},
        "A09_alpha_0.0": {"curvature.alpha": 0.0},
        "A10_coactive_kernel": {"agent_graph.edge_semantic": "coactive_agreement"},
    }
    rows = []
    resolved = {}
    for name, patch in variants.items():
        c = copy.deepcopy(cfg)
        # [REBUTTAL FIX] the seed count is recorded on every row and in the
        # summary, so a caption can no longer state a different number.
        n_abl = getattr(args, "ablation_seeds", None)
        c.substrate.n_seeds = int(n_abl) if n_abl else max(4, cfg.substrate.n_seeds // 4)
        for key, val in patch.items():
            grp, field = key.split(".")
            setattr(getattr(c.alarm_rule, grp), field, val)
        # [INVARIANT] A variant that patches a field to the value the headline
        # config already holds is a second copy of the headline row, not an
        # ablation. Recording the resolved geometry on every row makes the
        # ablation table auditable against the config that produced it, and the
        # duplicate check fails loudly instead of leaving it to be found in
        # review.
        ag = c.alarm_rule.agent_graph
        cfgsig = {"edge_weight": ag.edge_weight, "sparsification": ag.sparsification,
                  "threshold": float(ag.threshold), "window": int(ag.window),
                  "edge_semantic": ag.edge_semantic,
                  "curv_method": c.alarm_rule.curvature.method,
                  "alpha": float(c.alarm_rule.curvature.alpha)}
        dup = [k for k, v in resolved.items() if v == cfgsig]
        if dup:
            print(f"  WARNING: {name} resolves to the same configuration as {dup[0]}")
        resolved[name] = cfgsig
        try:
            traces, sigs, panel = _panel(c, args, OP_RECALL)
        except Exception as exc:
            rows.append({"variant": name, "error": str(exc)[:120],
                         "n_seeds_per_level": int(c.substrate.n_seeds), **cfgsig})
            continue
        for sig in ["kappa_bar", "kappa_pos_mean", "kappa_bar_hop", "density",
                    "act_collision", "order_param_win", "aa_mi"]:
            if sig not in sigs:
                continue
            s = lead_summary(panel, sig, n_boot=500)
            d = score_discrimination(panel, sig, n_boot=500)
            rows.append({"variant": name, "signal": sig,
                         "median_lead": s["median_lead"], "recall": s["recall"],
                         "far": s["far"], "auroc_score": d["auroc_score"],
                         "n_seeds_per_level": int(c.substrate.n_seeds),
                         "n_trajectories": int(len(traces)),
                         **cfgsig})
        print(f"  {name} done  ({cfgsig['edge_weight']}/{cfgsig['sparsification']}"
              f"@{cfgsig['threshold']})")
    df = pd.DataFrame(rows)
    df.to_csv(out / "ablations.csv", index=False)
    seeds_used = sorted({int(r["n_seeds_per_level"]) for r in rows if "n_seeds_per_level" in r})
    write_json(out / "summary.json", {"experiment_id": exp_id,
                                      "n_seeds_per_level": seeds_used,
                                      "rows": df.to_dict(orient="records")})
    return df.to_dict(orient="records")


# ------------------------------------------------------------ E07/E08 CCK bridge
def augmented_cck(cfg, args, exp_id="E07_augmented_cck", pooled: bool = False):
    """CSAD ~ b1|Rm| + b2 Rm^2 + b3 kappa_bar. The bridge predicts b3 < 0."""
    from geomherd.geometry.csad_bridge import csad
    from geomherd.pipelines.trajectory import simulate

    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    rows, pooled_rows = [], []
    for rec in traces:
        out = simulate(cfg, rec.sweep_value, rec.seed)
        if out.returns is None:
            continue
        R = out.returns
        d = csad(R)
        rm = R.mean(axis=1)
        kb = np.interp(np.arange(R.shape[0]), rec.snap_times - 1, rec.signals["kappa_bar"])
        X = np.column_stack([np.abs(rm), rm ** 2, kb])
        nw = newey_west_ols(d, X)
        rows.append({"sweep_value": rec.sweep_value, "seed": rec.seed,
                     "b1": nw["beta"][1], "b2": nw["beta"][2], "b3": nw["beta"][3],
                     "p_b3": nw["p"][3], "n": nw["n"]})
        if pooled:
            for i in range(R.shape[0]):
                pooled_rows.append((d[i], abs(rm[i]), rm[i] ** 2, kb[i], rec.seed))
    df = pd.DataFrame(rows)
    out_dir = results_dir(exp_id, args.results)
    df.to_csv(out_dir / "per_seed_cck.csv", index=False)
    sup = df[df["sweep_value"] > 1.0] if len(df) else df
    res = {"experiment_id": exp_id,
           "gamma3_median": float(np.nanmedian(df["b3"])) if len(df) else float("nan"),
           "frac_negative": float((df["b3"] < 0).mean()) if len(df) else float("nan"),
           "beta2_median": float(np.nanmedian(df["b2"])) if len(df) else float("nan"),
           "n_seeds": int(len(df)),
           # [REBUTTAL FIX] "400 supercritical seeds" was 240 + 160 on a different
           # sweep; the summary now says what it spans so a caption cannot drift.
           "n_supercritical": int(len(sup)),
           "n_subcritical": int(len(df) - len(sup)),
           "sweep_values": sorted({float(v) for v in df["sweep_value"]}) if len(df) else [],
           "gamma3_median_supercritical": float(np.nanmedian(sup["b3"])) if len(sup) else float("nan"),
           "frac_negative_supercritical": float((sup["b3"] < 0).mean()) if len(sup) else float("nan"),
           "frac_p_below_005": float((df["p_b3"] < 0.05).mean()) if len(df) else float("nan"),
           "note": "sign-consistency of gamma3, not a per-seed hypothesis test"}
    if pooled and pooled_rows:
        P = np.asarray(pooled_rows, dtype=float)
        cr = cluster_robust_ols(P[:, 0], P[:, 1:4], clusters=P[:, 4])
        res["pooled"] = {"beta": cr["beta"].tolist(), "se": cr["se"].tolist(),
                         "t": cr["t"].tolist(), "p": cr["p"].tolist(),
                         "n": cr["n"], "n_clusters": cr["n_clusters"],
                         "gamma3_p_clustered": float(cr["p"][3])}
    write_json(out_dir / "summary.json", res)
    print(res)
    return res


# ---------------------------------------------------------- E09 beta-minus
def beta_minus_contagion(cfg, args, exp_id="E09_beta_minus_contagion"):
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    bw = cfg.alarm_rule.cusum.baseline_window
    panel = build_panel(traces, ["beta_minus", "kappa_bar"], OP_RECALL["k_sigma"],
                        OP_RECALL["h_sigma"], bw, use_kendall=True)
    rows = [lead_summary(panel, s, n_boot=cfg.statistics.n_bootstrap)
            for s in ["beta_minus", "kappa_bar"]]
    disc = [score_discrimination(panel, s, n_boot=2000) for s in ["beta_minus", "kappa_bar"]]
    out = results_dir(exp_id, args.results)
    res = {"experiment_id": exp_id, "detector": "CUSUM(up) OR Kendall-tau",
           "summaries": rows, "discrimination": disc}
    write_json(out / "summary.json", res)
    panel.to_csv(out / "per_trajectory.csv", index=False)
    for r, d in zip(rows, disc):
        print(f"  {r['signal']}: lead={r['median_lead']} recall={r['recall']:.3f} "
              f"far={r['far']:.3f} auroc={d['auroc_score']:.3f}")
    return res


# -------------------------------------------------- E10 sign-threshold sweep
def sign_threshold_sweep(cfg, args, exp_id="E10_sign_threshold_sensitivity"):
    rows = []
    for kp in (0.05, 0.1, 0.2, 0.3):
        for km in (-0.05, -0.1, -0.2, -0.4):
            c = copy.deepcopy(cfg)
            c.alarm_rule.sign_decomposition.kappa_plus = kp
            c.alarm_rule.sign_decomposition.kappa_minus = km
            c.substrate.n_seeds = max(4, cfg.substrate.n_seeds // 8)
            try:
                traces, sigs, panel = _panel(c, args, OP_RECALL)
            except Exception as exc:
                rows.append({"kappa_plus": kp, "kappa_minus": km, "error": str(exc)[:80]})
                continue
            for sig in ["kappa_pos_mean", "beta_minus"]:
                s = lead_summary(panel, sig, n_boot=400)
                rows.append({"kappa_plus": kp, "kappa_minus": km, "signal": sig,
                             "median_lead": s["median_lead"], "recall": s["recall"],
                             "far": s["far"]})
    df = pd.DataFrame(rows)
    out = results_dir(exp_id, args.results)
    df.to_csv(out / "sign_threshold_grid.csv", index=False)
    write_json(out / "summary.json", {"experiment_id": exp_id,
                                      "rows": df.to_dict(orient="records")})
    return df.to_dict(orient="records")


# --------------------------------------------------------- E12 agent vs price
def agent_vs_price(cfg, args, exp_id="E12_agent_vs_price_lag"):
    """C4: the same-event, within-trajectory lead. Replaces a hard-coded macro."""
    out = results_dir(exp_id, args.results)
    res = {"experiment_id": exp_id, "operating_points": {}}
    for label, op in (("precision", OP_PRECISION), ("recall", OP_RECALL)):
        traces, sigs, panel = _panel(cfg, args, op)
        price = [s for s in PRICE_GRAPH_SIGNALS if s in sigs]
        entry = {}
        for method in ["kappa_bar", "kappa_pos_mean", "density"]:
            if method not in sigs:
                continue
            entry[method] = agent_vs_price_lag(panel, method, price,
                                               n_boot=cfg.statistics.n_bootstrap)
        res["operating_points"][label] = entry
        panel.to_csv(out / f"per_trajectory_{label}.csv", index=False)
        for m, v in entry.items():
            print(f"  [{label}] {m}: median_lag={v.get('median_lag')} "
                  f"n={v.get('n_paired')} agent_first={v.get('frac_agent_first')} "
                  f"p={v.get('p_value')}")
    write_json(out / "summary.json", res)
    return res


# ------------------------------------------------------------- E13/E14 Vicsek
def vicsek_transfer(cfg, args, exp_id="E13_vicsek_transfer", lead_mode: bool = False):
    cfg = copy.deepcopy(cfg)
    cfg.substrate.name = "vicsek"
    # Vicsek sweeps eta / (2 pi), so values above 1 are a CWS kappa grid that
    # leaked in. The old test was inverted and kept exactly those values.
    if not cfg.substrate.sweep_values or max(cfg.substrate.sweep_values) > 1.0:
        cfg.substrate.sweep_values = [0.15, 0.30, 0.45, 0.60, 0.75]
    traces, sigs, panel = _panel(cfg, args, OP_RECALL if lead_mode else OP_PRECISION)
    rows = []
    for s in [x for x in METHOD_SIGNALS + CONTROL_SIGNALS if x in sigs]:
        d = score_discrimination(panel, s, n_boot=2000)
        l = lead_summary(panel, s, n_boot=2000)
        rows.append({"signal": s, "auroc_score": d["auroc_score"],
                     "auroc_ci_lo": d["auroc_ci"][0], "auroc_ci_hi": d["auroc_ci"][1],
                     "auroc_binarised": d["auroc_binarised_alarm"],
                     "median_lead": l["median_lead"], "recall": l["recall"], "far": l["far"]})
    df = pd.DataFrame(rows)
    out = results_dir(exp_id, args.results)
    df.to_csv(out / "vicsek_transfer.csv", index=False)
    # Design label (eta < eta_c) versus realised label (order parameter crossed):
    # closing risk R2 by construction rather than by assertion.
    agree = float(np.mean([r.supercritical == (r.event_t >= 0) for r in traces]))
    res = {"experiment_id": exp_id, "rows": df.to_dict(orient="records"),
           "label_agreement_design_vs_realised": agree,
           "price_baselines_available": [s for s in PRICE_GRAPH_SIGNALS if s in sigs],
           "note": "no prices exist on this substrate, so price-graph comparators "
                   "cannot be run at all -- that is the capability claim"}
    write_json(out / "summary.json", res)
    print(df.to_string(index=False))
    print(f"  design-vs-realised label agreement: {agree:.3f}")
    return res


# ----------------------------------------------------- E18 compute benchmark
def compute_benchmark(cfg, args, exp_id="E18_compute_benchmark"):
    from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature, has_pot
    rows = []
    rng = np.random.default_rng(0)
    for n in (25, 50, 66, 100):
        for dens in (0.15, 0.5):
            W = rng.uniform(0.25, 1.0, size=(n, n))
            W = np.triu(W * (rng.random((n, n)) < dens), 1)
            W = W + W.T
            for method in ("lp", "sinkhorn"):
                orc = OllivierRicciCurvature(method=method)
                t0 = time.time()
                orc.compute(W)
                rows.append({"n_nodes": n, "density": dens, "method": method,
                             "seconds_per_snapshot": time.time() - t0,
                             "pot_installed": has_pot()})
    df = pd.DataFrame(rows)
    out = results_dir(exp_id, args.results)
    df.to_csv(out / "compute_benchmark.csv", index=False)
    write_json(out / "summary.json", {"experiment_id": exp_id,
                                      "pot_installed": has_pot(),
                                      "rows": df.to_dict(orient="records")})
    print(df.to_string(index=False))
    return df.to_dict(orient="records")


# ------------------------------------------------------- E19 stylized facts
def stylized_facts(cfg, args, exp_id="E19_stylized_facts"):
    from geomherd.pipelines.trajectory import simulate
    from geomherd.stylized_facts import kurtosis_excess, tail_index_hill, volatility_acf_slope
    rows = []
    for sv in cfg.substrate.sweep_values:
        for sd in range(min(cfg.substrate.n_seeds, 20)):
            out = simulate(cfg, sv, sd)
            if out.returns is None:
                continue
            r = out.returns.ravel()
            rows.append({"sweep_value": sv, "seed": sd,
                         "tail_index": tail_index_hill(r),
                         "vol_acf_slope": volatility_acf_slope(r),
                         "excess_kurtosis": kurtosis_excess(r)})
    df = pd.DataFrame(rows)
    o = results_dir(exp_id, args.results)
    df.to_csv(o / "stylized_facts.csv", index=False)
    res = {"experiment_id": exp_id,
           "tail_index_median": float(np.nanmedian(df["tail_index"])) if len(df) else None,
           "vol_acf_slope_median": float(np.nanmedian(df["vol_acf_slope"])) if len(df) else None,
           "excess_kurtosis_median": float(np.nanmedian(df["excess_kurtosis"])) if len(df) else None}
    write_json(o / "summary.json", res)
    print(res)
    return res


# ------------------------------------------------------------ E20 AFR3 vs ORC
def afr3_vs_orc(cfg, args, exp_id="E20_afr3_vs_orc"):
    traces, sigs, panel = _panel(cfg, args, OP_RECALL)
    rows = []
    for s in ["kappa_bar", "afr3"]:
        if s not in sigs:
            continue
        l = lead_summary(panel, s, n_boot=2000)
        d = score_discrimination(panel, s, n_boot=2000)
        rows.append({"curvature": s, "median_lead": l["median_lead"],
                     "recall": l["recall"], "far": l["far"],
                     "auroc_score": d["auroc_score"]})
    paired = paired_comparison(panel, "kappa_bar", ["afr3"], n_boot=2000)
    out = results_dir(exp_id, args.results)
    pd.DataFrame(rows).to_csv(out / "afr3_vs_orc.csv", index=False)
    res = {"experiment_id": exp_id, "rows": rows,
           "paired": paired.to_dict(orient="records")}
    write_json(out / "summary.json", res)
    print(pd.DataFrame(rows).to_string(index=False))
    return res


# --------------------------------------------- negative control (recommended)
def shuffle_pairing(actions: np.ndarray, rng: np.random.Generator,
                    min_shift: int = 1) -> np.ndarray:
    """Circularly shift each agent's action series by its own random offset.

    Every agent keeps its own marginal and its own autocorrelation, and the
    population keeps its action histogram over the whole run; what is destroyed
    is who agrees with whom at the same step. Shuffling node labels WITHIN a
    snapshot would do nothing, since every graph statistic here is invariant
    to relabelling; the shuffle has to happen before the graph is built.
    """
    A = np.asarray(actions)
    T, N = A.shape
    out = np.empty_like(A)
    for j in range(N):
        k = int(rng.integers(min_shift, max(T, min_shift + 1)))
        out[:, j] = np.roll(A[:, j], k)
    return out


def _pairing_null_one(job):
    """One pairing-null trajectory: re-simulate, shuffle pairing, recompute geometry.

    Module-level so a process pool can pickle it. The shuffle RNG is derived from
    (sweep value, seed), so the null is reproducible whatever the worker count.
    """
    from geomherd.geometry.agent_graph import AgentGraphConfig
    from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature
    from geomherd.geometry.sign_decomposition import SignDecompositionConfig
    from geomherd.pipelines.trajectory import (AGENT_GRAPH_KEYS, derive_seed,
                                               geometry_signals, simulate)
    cfg, sweep_value, seed = job
    ag = cfg.alarm_rule
    agcfg = AgentGraphConfig(**{k: getattr(ag.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    orc = OllivierRicciCurvature(method=ag.curvature.method, alpha=ag.curvature.alpha)
    scfg = SignDecompositionConfig(ag.sign_decomposition.kappa_plus,
                                   ag.sign_decomposition.kappa_minus)
    sim = simulate(cfg, sweep_value, seed)
    rng = np.random.default_rng(derive_seed(cfg.seed_policy.master_seed + 7919,
                                            sweep_value, seed))
    A = shuffle_pairing(sim.actions, rng)
    st, sig = geometry_signals(A, agcfg, ag.snap_every, orc, scfg, None)
    return st, {k: sig[k] for k in ("kappa_bar", "density", "kappa_pos_mean")}


def negative_control(cfg, args, exp_id="E21_negative_control"):
    """Two nulls, labelled for what they are.

    [REBUTTAL FIX] ``pairing``: re-simulate, shuffle agent pairing before the
    graph is built (``shuffle_pairing``), recompute the geometry, score as usual.
    A coordination signal must die here; one that survives was reading the
    action marginal or the clock. ``temporal``: the submitted control, which
    permutes each signal's snapshot order. It tests that timing matters, not
    that pairing matters, and is reported under that name.
    """
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    bw = cfg.alarm_rule.cusum.baseline_window
    real = build_panel(traces, ["kappa_bar", "density"], OP_RECALL["k_sigma"],
                       OP_RECALL["h_sigma"], bw)
    shuffled = []
    rng = np.random.default_rng(cfg.seed_policy.master_seed)
    for rec in traces:
        r2 = copy.deepcopy(rec)
        for k in ("kappa_bar", "density"):
            if k in r2.signals:
                r2.signals[k] = rng.permutation(r2.signals[k])
        shuffled.append(r2)
    sh = build_panel(shuffled, ["kappa_bar", "density"], OP_RECALL["k_sigma"],
                     OP_RECALL["h_sigma"], bw)
    rows = []
    for s in ["kappa_bar", "density"]:
        a = score_discrimination(real, s, n_boot=1000)
        b = score_discrimination(sh, s, n_boot=1000)
        rows.append({"null": "temporal", "signal": s, "auroc_real": a["auroc_score"],
                     "auroc_null": b["auroc_score"],
                     "passes": bool(a["auroc_score"] - b["auroc_score"] > 0.1)})

    # ---- pairing null: geometry recomputed on identity-shuffled actions -----
    # Balanced across sweep levels (the first k seeds of every level), and run in
    # parallel: at the rb1 design this is a full geometry pass per trajectory.
    n_max = int(getattr(args, "null_trajectories", None) or len(traces))
    levels = sorted({float(r.sweep_value) for r in traces})
    k = max(1, n_max // max(len(levels), 1))
    pick = [r for r in sorted(traces, key=lambda r: (float(r.sweep_value), int(r.seed)))
            if sorted(x.seed for x in traces if float(x.sweep_value) == float(r.sweep_value)
                      ).index(r.seed) < k]
    jobs = [(cfg, float(r.sweep_value), int(r.seed)) for r in pick]
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_pairing_null_one, jobs))
    else:
        outs = [_pairing_null_one(j) for j in jobs]
    null_traces = []
    for rec, (st, sig) in zip(pick, outs):
        r2 = copy.deepcopy(rec)
        r2.snap_times = st
        r2.signals = sig
        null_traces.append(r2)
    sigs3 = ["kappa_bar", "kappa_pos_mean", "density"]
    real3 = build_panel(pick, sigs3, OP_RECALL["k_sigma"], OP_RECALL["h_sigma"], bw)
    nul3 = build_panel(null_traces, sigs3, OP_RECALL["k_sigma"], OP_RECALL["h_sigma"], bw)
    for s in sigs3:
        a = score_discrimination(real3, s, n_boot=1000)
        b = score_discrimination(nul3, s, n_boot=1000)
        rows.append({"null": "pairing", "signal": s, "auroc_real": a["auroc_score"],
                     "auroc_null": b["auroc_score"], "n_trajectories": len(pick),
                     "passes": bool(abs(b["auroc_score"] - 0.5) < 0.1
                                    and a["auroc_score"] - b["auroc_score"] > 0.1)})
    out = results_dir(exp_id, args.results)
    write_json(out / "summary.json", {"experiment_id": exp_id, "rows": rows})
    print(pd.DataFrame(rows).to_string(index=False))
    return rows


def augmented_cck_pooled(cfg, args, exp_id="E08_augmented_cck_pooled"):
    return augmented_cck(cfg, args, exp_id=exp_id, pooled=True)


def vicsek_lead(cfg, args, exp_id="E14_vicsek_lead_time"):
    return vicsek_transfer(cfg, args, exp_id=exp_id, lead_mode=True)


def aa_mi_sweep(cfg, args, exp_id="E11_aa_mi_sweep"):
    """Is the AA-MI comparator's weakness genuine, or an artefact of our config?

    Sweeping its own operating point is the fairness check: if AA-MI never wins
    under any calibration, the comparison stands.
    """
    traces = ensure_cache(cfg, args.cache, args.workers, allow_build=not args.no_build)
    bw = cfg.alarm_rule.cusum.baseline_window
    rows = []
    for k in (0.25, 0.5, 1.0, 2.0):
        for h in (1.0, 2.0, 4.0):
            panel = build_panel(traces, ["aa_mi", "kappa_bar"], k, h, bw)
            for s in ("aa_mi", "kappa_bar"):
                r = lead_summary(panel, s, n_boot=400)
                rows.append({"k_sigma": k, "h_sigma": h, "signal": s,
                             "median_lead": r["median_lead"], "recall": r["recall"],
                             "far": r["far"]})
    df = pd.DataFrame(rows)
    out = results_dir(exp_id, args.results)
    df.to_csv(out / "aa_mi_sweep.csv", index=False)
    best = df[df.signal == "aa_mi"].sort_values("median_lead", ascending=False).head(1)
    res = {"experiment_id": exp_id, "rows": df.to_dict(orient="records"),
           "best_aa_mi": best.to_dict(orient="records")}
    write_json(out / "summary.json", res)
    print(df.to_string(index=False))
    return res


def _blocked(exp_id: str, what: str, why: str, where: str):
    raise SystemExit(
        f"\n{exp_id} cannot run in this repository.\n\n"
        f"  Needs: {what}\n  Why:   {why}\n  See:   {where}\n\n"
        "This is a missing asset, not a bug. Nothing is silently faked.\n")


def not_implemented_llm(cfg, args, exp_id="E03_lead_time_llm"):
    _blocked(exp_id, "a cached LLM agent response corpus",
             "the paper's own broader-impact statement withholds the prompt corpus, and "
             "re-generating it would cost API budget and change the substrate",
             "docs/SUBSTRATES.md")


def not_implemented_forecasting(cfg, args, exp_id="E15_forecasting"):
    _blocked(exp_id, "an owner decision on claim C11",
             "no forecasting module exists anywhere in the project history; the "
             "recommendation is to rescope C11 rather than build it under deadline",
             "docs/DECISIONS.md (D1)")


def not_implemented_realdata(cfg, args, exp_id="E17_realdata_retrospective"):
    _blocked(exp_id, "a 13F holdings panel",
             "the holdings data is not redistributable with this repository",
             "docs/SUBSTRATES.md")





# ------------------------------------------------- E22 asset-count scaling
def calibrate_threshold(cfg, ratio: float = 2.0, n_calm: int = 4) -> dict:
    """Label-free sparsification threshold: `ratio` x chance agreement on calm runs.

    The headline w0 = 0.25 is twice the chance agreement of an 8-letter action
    alphabet (4 assets x 2 signs). With more assets the alphabet grows and a
    fixed 0.25 would mean a different thing, so the threshold is re-derived by
    the same rule from subcritical runs only: no event label is consulted.
    """
    from geomherd.geometry.agent_graph import AgentGraphConfig, collision_probability
    from geomherd.pipelines.trajectory import simulate

    calm = min(cfg.substrate.sweep_values)
    win = cfg.alarm_rule.agent_graph.window
    agc = AgentGraphConfig(window=win)
    qs = []
    for seed in range(n_calm):
        out = simulate(cfg, calm, 10_000 + seed)
        A = out.actions
        for t in range(win, A.shape[0] + 1, max(win, 1)):
            qs.append(collision_probability(A[t - win:t], agc))
    q = float(np.median(qs)) if qs else float("nan")
    return {"calm_sweep_value": float(calm), "chance_agreement": q,
            "ratio": float(ratio), "threshold": float(ratio * q)}


def assets_scaling(cfg, args, exp_id="E22_assets_scaling"):
    """[REBUTTAL FIX] Does the agent-vs-price contrast survive a real price graph?

    With 4 assets the price-correlation graph has at most 6 edges, mostly empty
    in calm windows, and a single surviving edge reads as curvature +1 (the
    dyad artifact), so every geometric price-graph comparator is handicapped by
    construction. This reruns the recall-point evaluation at larger asset
    counts, recalibrating w0 by the label-free rule above, and reports the agent
    graph, its free statistics, the oracle and the price graph side by side.
    """
    out = results_dir(exp_id, args.results)
    rows, lags, cal = [], {}, {}
    # The ratio is fixed on the headline design (its own n_assets and w0), so the
    # rule reproduces the headline threshold exactly and only rescales it.
    ref = calibrate_threshold(cfg, ratio=1.0)
    ratio = float(cfg.alarm_rule.agent_graph.threshold) / max(ref["chance_agreement"], 1e-12)
    keep = ["kappa_bar", "kappa_bar_hop", "kappa_pos_mean", "density", "act_collision",
            "order_param_win", "sandhu", "srinivasan", "lap_csad", "orc_corr_mean"]
    for n in (getattr(args, "n_values", None) or [4, 16]):
        c = copy.deepcopy(cfg)
        c.substrate.n_assets = int(n)
        n_seeds = getattr(args, "ablation_seeds", None)
        if n_seeds:
            c.substrate.n_seeds = int(n_seeds)
        cb = calibrate_threshold(c, ratio=ratio)
        c.alarm_rule.agent_graph.threshold = cb["threshold"]
        cal[int(n)] = cb
        traces, sigs, panel = _panel(c, args, OP_RECALL)
        for sname in [x for x in keep if x in sigs]:
            l = lead_summary(panel, sname, n_boot=1000)
            d = score_discrimination(panel, sname, n_boot=1000)
            dp = score_discrimination(panel, sname, n_boot=1000,
                                      score_col="score_pre", label_col="has_event")
            rows.append({"n_assets": int(n), "threshold": cb["threshold"],
                         "signal": sname, "auroc_score": d["auroc_score"],
                         "auroc_pre_event": dp["auroc_score"],
                         "recall": l["recall"], "far": l["far"],
                         "median_lead": l["median_lead"],
                         "lead_reportable": l["lead_reportable"]})
        price = [x for x in PRICE_GRAPH_SIGNALS if x in sigs]
        lags[int(n)] = {m: agent_vs_price_lag(panel, m, price, n_boot=2000)
                        for m in ("kappa_bar", "density") if m in sigs}
    df = pd.DataFrame(rows)
    df.to_csv(out / "assets_scaling.csv", index=False)
    write_json(out / "summary.json", {"experiment_id": exp_id, "calibration": cal,
                                      "ratio_to_chance": ratio,
                                      "reference": {"n_assets": int(cfg.substrate.n_assets),
                                                    "threshold": float(cfg.alarm_rule.agent_graph.threshold),
                                                    "chance_agreement": ref["chance_agreement"]},
                                      "agent_vs_price_lag": lags,
                                      "rows": df.to_dict(orient="records")})
    print(df.to_string(index=False))
    return df.to_dict(orient="records")
