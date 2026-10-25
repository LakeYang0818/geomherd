
"""One trajectory -> one cached trace.

This is the only place geometry is computed. Everything downstream reads the
cache. Adding a detector, an operating point or a table must never bring us
back here.

**WO-4: what this pass now emits, and why it all lands at once.** The geometry
pass is the expensive step in the project, so every signal that needs it is
added in a single rebuild. Adding them one at a time would cost a full pass
each, and -- before `schema.py` -- would not even have re-keyed the cache, so
the second addition would have read stale traces without complaint.

Everything below is a functional of ONE curvature matrix per snapshot. The
guarded scalars, the bridge depth and the component structure are aggregations,
not recomputations; the flow runs on a closed-form curvature. The rebuild
therefore costs roughly what the original build cost, and the marginal cost of
the guard is zero.

    W  ->  K = ORC(W)  ->  spectrum over all edges       (unguarded, old names)
                       ->  spectrum over guarded edges   (M-7 dyad mask)
                       ->  component structure           (dyad_edge_share, ...)
                       ->  metric consistency            (free, from the same D)
           AFR-3(W)    ->  afr3
           flow(W)     ->  tau_sing, censoring flag, neck_margin
"""

from __future__ import annotations

import numpy as np

from geomherd.baselines import get as get_baseline
from geomherd.baselines import runnable
from geomherd.cache import TraceRecord
from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph
from geomherd.geometry.components import small_component_edge_mask, structure_scalars
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature, augmented_forman_ricci
from geomherd.geometry.ricci_flow import RicciFlowConfig, flow_diagnostics
from geomherd.geometry.sign_decomposition import SignDecompositionConfig, spectrum_scalars
from geomherd.pipelines.config import ExperimentConfig
from geomherd.pipelines.schema import (
    GEOMETRY_SIGNAL_NAMES,
    SIGNAL_SCHEMA_VERSION,
)
from geomherd.signals.action_marginal import action_marginal_scalars
from geomherd.signals.veff import veff_trajectory
from geomherd.substrates import CwsParams, CwsSimulator, VicsekParams, VicsekSimulator

AGENT_GRAPH_KEYS = ("edge_semantic", "edge_weight", "window", "sparsification",
                    "threshold", "knn_k", "top_pct", "include_null_action",
                    "null_action", "min_component")


def oracle_signals(order_parameter: np.ndarray, snap_times: np.ndarray,
                   window: int) -> dict:
    """The event variable read at each snapshot, causally.

    ``order_param`` is the value on the last step of the graph window and
    ``order_param_win`` its mean over that window, which matches what the agent
    graph sees. Running the same detector on these is the oracle control: it
    measures how early ANY monotone readout of the latent order parameter fires
    against a threshold on that same parameter. A curvature lead is evidence of
    anticipation only to the extent that it beats this.
    """
    m = np.asarray(order_parameter, dtype=float)
    st = np.asarray(snap_times, dtype=int)
    last = np.clip(st - 1, 0, m.size - 1)
    win = np.asarray([m[max(0, t - window):max(t, 1)].mean() for t in st], dtype=float)
    return {"order_param": m[last], "order_param_win": win}


def block_oracle_signals(block_order, snap_times: np.ndarray) -> dict:
    """PRIVILEGED oracle for community events: needs the true membership.

    ``block_order_max`` is the most aligned community and ``block_order_second``
    the second most aligned, which is the quantity the spread event thresholds.
    No behavioural detector can see these; they bound what is knowable.
    NaN when the substrate has no communities.
    """
    st = np.asarray(snap_times, dtype=int)
    if block_order is None:
        nan = np.full(st.size, np.nan)
        return {"block_order_max": nan, "block_order_second": nan.copy()}
    B = np.asarray(block_order, dtype=float)
    rows = B[np.clip(st - 1, 0, B.shape[0] - 1)]
    srt = np.sort(rows, axis=1)[:, ::-1]
    second = srt[:, 1] if srt.shape[1] > 1 else np.full(st.size, np.nan)
    return {"block_order_max": srt[:, 0], "block_order_second": second}


def add_oracle_signals(traces, window: int) -> list:
    """Attach the oracle signals to traces built before schema rb1.

    The cache stores the order parameter at full resolution, so this needs no
    rebuild. Traces that already carry the signals are left untouched.
    """
    for r in traces:
        if "order_param" not in r.signals:
            r.signals.update(oracle_signals(r.order_parameter, r.snap_times, window))
    return traces


def derive_seed(master: int, sweep_value: float, seed: int) -> int:
    """Per-unit seed derived by hashing, so no global RNG state is ever touched."""
    import hashlib
    h = hashlib.sha256(f"{master}|{sweep_value:g}|{seed}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def simulate(cfg: ExperimentConfig, sweep_value: float, seed: int):
    s = cfg.substrate
    rs = derive_seed(cfg.seed_policy.master_seed, sweep_value, seed)
    if s.name == "cws":
        # Defaults first, then `extra`, then the swept parameter, so a config can
        # override any field (n_fund included) and the sweep always wins. With an
        # empty `extra` and the kappa sweep this builds exactly the old params.
        kw = dict(n_noise=s.n_agents, n_assets=s.n_assets, horizon=s.horizon,
                  kappa_ratio=float(sweep_value), seed=rs, n_fund=max(1, s.n_agents // 11))
        kw.update(s.extra or {})
        kw[s.sweep_param if s.sweep_param else "kappa_ratio"] = float(sweep_value)
        kw["seed"] = rs
        p = CwsParams(**kw)
        return CwsSimulator(p).simulate()
    if s.name == "vicsek":
        p = VicsekParams(n_agents=s.n_agents, horizon=s.horizon,
                         eta_ratio=float(sweep_value), seed=rs, **(s.extra or {}))
        return VicsekSimulator(p).simulate()
    raise NotImplementedError(
        f"substrate {s.name!r} is not built in. The llm_agent and realdata substrates "
        "need assets that are not part of this repository (an LLM response cache and a "
        "13F panel); see docs/SUBSTRATES.md.")


def geometry_signals(A: np.ndarray, agcfg: AgentGraphConfig, snap_every: int,
                     orc: OllivierRicciCurvature, scfg: SignDecompositionConfig,
                     flowcfg: RicciFlowConfig | None = None,
                     orc_consistent: OllivierRicciCurvature | None = None
                     ) -> tuple[np.ndarray, dict]:
    """The geometry pass over one action stream. Returns (snap_times, signals).

    Separated from `run_trajectory` so the smoke suite can drive it on a
    hand-built action matrix with no substrate, no config file and no cache.
    """
    T = A.shape[0]
    times: list[int] = []
    rows: list[dict] = []
    t = agcfg.window
    while t <= T:
        W = build_agent_graph(A[t - agcfg.window:t], agcfg)
        K, mdiag = orc.compute_with_diagnostics(W)
        n = W.shape[0]
        iu = np.triu_indices(n, 1)
        v = K[iu]
        finite = np.isfinite(v)
        masked = small_component_edge_mask(W, agcfg.min_component)[iu]

        row: dict = {}
        # Unguarded: identical names and definitions to the pre-WO-4 pass, so
        # the before/after runs on the same statistic and not a renamed one.
        row.update(spectrum_scalars(v[finite], scfg))
        # Guarded: the same curvature values with isolated dyads removed.
        row.update(spectrum_scalars(v[finite & ~masked], scfg, suffix="_guarded"))
        # Structure. density is deliberately UNGUARDED: it is the co-activity
        # control for A7 and must keep measuring exactly what it measured before.
        row.update(structure_scalars(W, agcfg.min_component))
        row["frac_direct_is_shortest"] = mdiag["frac_direct_is_shortest"]

        # [REBUTTAL FIX D1] metric-consistent curvature on the same graph.
        if orc_consistent is not None:
            Kc = orc_consistent.compute(W)
            vc = Kc[iu]
            sc = spectrum_scalars(vc[np.isfinite(vc)], scfg)
            row.update({f"{k}_hop": v for k, v in sc.items()})
        # Graph-free action-marginal controls and the action-side V_eff.
        am = action_marginal_scalars(A[t - agcfg.window:t], agcfg.null_action)
        row.update(am)
        row["veff_actions"] = float(np.exp(am["act_entropy"]))

        Kf = augmented_forman_ricci(W)
        vf = Kf[iu]
        vf = vf[np.isfinite(vf)]
        row["afr3"] = float(vf.mean()) if vf.size else 0.0

        if flowcfg is not None:
            fd = flow_diagnostics(W, flowcfg, orc)
            row["tau_sing"] = fd["tau_sing"]
            row["tau_sing_censored"] = fd["censored"]
            row["neck_margin"] = fd["neck_margin"]
        else:
            row["tau_sing"] = float("nan")
            row["tau_sing_censored"] = float("nan")
            row["neck_margin"] = float("nan")

        times.append(t)
        rows.append(row)
        t += snap_every

    snap_times = np.asarray(times, dtype=int)
    signals = {k: np.asarray([r.get(k, np.nan) for r in rows], dtype=float)
               for k in GEOMETRY_SIGNAL_NAMES}
    return snap_times, signals


def run_trajectory(cfg: ExperimentConfig, sweep_value: float, seed: int) -> TraceRecord:
    out = simulate(cfg, sweep_value, seed)
    a = cfg.alarm_rule
    agcfg = AgentGraphConfig(**{k: getattr(a.agent_graph, k) for k in AGENT_GRAPH_KEYS})
    orc = OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,
                                 sinkhorn_reg=a.curvature.sinkhorn_reg,
                                 sinkhorn_max_iter=a.curvature.sinkhorn_max_iter)
    scfg = SignDecompositionConfig(a.sign_decomposition.kappa_plus,
                                   a.sign_decomposition.kappa_minus)
    rf = a.ricci_flow
    flowcfg = RicciFlowConfig(eps=rf.eps, max_iter=rf.max_iter,
                              neck_kappa=rf.neck_kappa,
                              weight_sigma=rf.weight_sigma,
                              curvature=rf.curvature,
                              heavy_quantile=rf.heavy_quantile,
                              normalise=rf.normalise) if rf.enabled else None

    orc_c = None
    if a.curvature.consistent_metric != "none":
        orc_c = OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,
                                       sinkhorn_reg=a.curvature.sinkhorn_reg,
                                       sinkhorn_max_iter=a.curvature.sinkhorn_max_iter,
                                       metric=a.curvature.consistent_metric)

    A = out.actions
    snap_times, signals = geometry_signals(A, agcfg, a.snap_every, orc, scfg, flowcfg,
                                           orc_consistent=orc_c)
    signals.update(oracle_signals(out.order_parameter, snap_times, agcfg.window))
    signals.update(block_oracle_signals(out.block_order, snap_times))

    have = {"actions"}
    if out.returns is not None:
        have.add("returns")
    if out.trades is not None:
        have.add("trades")
    ctx = {"actions": A, "returns": out.returns, "trades": out.trades,
           "window": agcfg.window, "snap_every": a.snap_every,
           "corr_threshold": a.corr_graph.threshold,
           "curv_method": a.curvature.method, "alpha": a.curvature.alpha}
    for name in runnable(cfg.enabled_baselines, have):
        try:
            sig = np.asarray(get_baseline(name).fn(ctx), dtype=float)
            if sig.size == snap_times.size:
                signals[name] = sig
        except Exception:  # a failed comparator must not kill the trace
            signals[name] = np.full(snap_times.size, np.nan)

    if out.returns is not None:
        # "veff" is the submitted (look-ahead) statistic, kept for before/after.
        ve = veff_trajectory(out.returns, window=agcfg.window, step=a.snap_every)
        if ve["veff"].size == snap_times.size:
            signals["veff"] = ve["veff"]
        vc = veff_trajectory(out.returns, window=agcfg.window, step=a.snap_every,
                             causal=True)
        if vc["veff"].size == snap_times.size:
            signals["veff_returns_causal"] = vc["veff"]

    ev = out.event_time(cfg.substrate.theta_event, kind=cfg.substrate.event_kind)
    return TraceRecord(
        snap_times=snap_times, signals=signals,
        order_parameter=np.asarray(out.order_parameter, dtype=float),
        event_t=int(ev), sweep_value=float(sweep_value), seed=int(seed),
        supercritical=bool(out.meta.get("supercritical", False)),
        meta={**out.meta, "n_snapshots": int(snap_times.size),
              "realised_event": bool(ev >= 0),
              "signal_schema": SIGNAL_SCHEMA_VERSION,
              "flow_curvature": (flowcfg.curvature if flowcfg else None),
              "min_component": int(agcfg.min_component),
              "include_null_action": bool(agcfg.include_null_action)},
    )


