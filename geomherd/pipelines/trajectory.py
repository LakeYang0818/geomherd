"""One trajectory -> one cached trace.

This is the only place geometry is computed. Everything downstream reads the
cache. Adding a detector, an operating point or a table must never bring us
back here.
"""

from __future__ import annotations

import numpy as np

from geomherd.baselines import get as get_baseline
from geomherd.baselines import runnable
from geomherd.cache import TraceRecord
from geomherd.geometry.agent_graph import AgentGraphConfig, build_agent_graph
from geomherd.geometry.ollivier_ricci import OllivierRicciCurvature, augmented_forman_ricci
from geomherd.geometry.sign_decomposition import (
    SignDecompositionConfig,
    beta_minus,
    kappa_bar,
    kappa_pos_mean,
)
from geomherd.pipelines.config import ExperimentConfig
from geomherd.signals.veff import veff_trajectory
from geomherd.substrates import CwsParams, CwsSimulator, VicsekParams, VicsekSimulator


def derive_seed(master: int, sweep_value: float, seed: int) -> int:
    """Per-unit seed derived by hashing, so no global RNG state is ever touched."""
    import hashlib
    h = hashlib.sha256(f"{master}|{sweep_value:g}|{seed}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def simulate(cfg: ExperimentConfig, sweep_value: float, seed: int):
    s = cfg.substrate
    rs = derive_seed(cfg.seed_policy.master_seed, sweep_value, seed)
    if s.name == "cws":
        p = CwsParams(n_noise=s.n_agents, n_assets=s.n_assets, horizon=s.horizon,
                      kappa_ratio=float(sweep_value), seed=rs,
                      n_fund=max(1, s.n_agents // 11), **(s.extra or {}))
        return CwsSimulator(p).simulate()
    if s.name == "vicsek":
        p = VicsekParams(n_agents=s.n_agents, horizon=s.horizon,
                         eta_ratio=float(sweep_value), seed=rs, **(s.extra or {}))
        return VicsekSimulator(p).simulate()
    raise NotImplementedError(
        f"substrate {s.name!r} is not built in. The llm_agent and realdata substrates "
        "need assets that are not part of this repository (an LLM response cache and a "
        "13F panel); see docs/SUBSTRATES.md.")


def run_trajectory(cfg: ExperimentConfig, sweep_value: float, seed: int) -> TraceRecord:
    out = simulate(cfg, sweep_value, seed)
    a = cfg.alarm_rule
    agcfg = AgentGraphConfig(**{k: getattr(a.agent_graph, k)
                                for k in ("edge_semantic", "edge_weight", "window",
                                          "sparsification", "threshold", "knn_k", "top_pct")})
    orc = OllivierRicciCurvature(method=a.curvature.method, alpha=a.curvature.alpha,
                                 sinkhorn_reg=a.curvature.sinkhorn_reg,
                                 sinkhorn_max_iter=a.curvature.sinkhorn_max_iter)
    scfg = SignDecompositionConfig(a.sign_decomposition.kappa_plus,
                                   a.sign_decomposition.kappa_minus)

    A = out.actions
    T = A.shape[0]
    times, kpm, bm, kb, dens, afr = [], [], [], [], [], []
    kmass, pfrac = [], []
    t = agcfg.window
    while t <= T:
        W = build_agent_graph(A[t - agcfg.window:t], agcfg)
        K = orc.compute(W)
        iu = np.triu_indices(W.shape[0], 1)
        v = K[iu]
        v = v[np.isfinite(v)]
        times.append(t)
        kpm.append(kappa_pos_mean(v, scfg))
        bm.append(beta_minus(v, scfg))
        kb.append(kappa_bar(v))
        dens.append(float((W[iu] > 0).mean()))
        # Positive-curvature MASS, not just its mean: a clique's mean curvature
        # saturates with size, so the mean alone cannot see a herd growing.
        pos = v[v > scfg.kappa_plus]
        kmass.append(float(pos.sum() / max(v.size, 1)))
        pfrac.append(float((v > scfg.kappa_plus).mean()) if v.size else 0.0)
        Kf = augmented_forman_ricci(W)
        vf = Kf[iu]
        vf = vf[np.isfinite(vf)]
        afr.append(float(vf.mean()) if vf.size else 0.0)
        t += a.snap_every

    signals = {
        "kappa_pos_mean": np.asarray(kpm), "beta_minus": np.asarray(bm),
        "kappa_bar": np.asarray(kb), "density": np.asarray(dens),
        "afr3": np.asarray(afr),
        "kappa_pos_mass": np.asarray(kmass), "kappa_pos_frac": np.asarray(pfrac),
    }
    snap_times = np.asarray(times, dtype=int)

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
        except Exception as exc:  # a failed comparator must not kill the trace
            signals[name] = np.full(snap_times.size, np.nan)
            signals[f"__error_{name}"] = np.zeros(1)
            del signals[f"__error_{name}"]

    if out.returns is not None:
        ve = veff_trajectory(out.returns, window=agcfg.window, step=a.snap_every)
        if ve["veff"].size == snap_times.size:
            signals["veff"] = ve["veff"]

    ev = out.event_time(cfg.substrate.theta_event)
    return TraceRecord(
        snap_times=snap_times, signals=signals,
        order_parameter=np.asarray(out.order_parameter, dtype=float),
        event_t=int(ev), sweep_value=float(sweep_value), seed=int(seed),
        supercritical=bool(out.meta.get("supercritical", False)),
        meta={**out.meta, "n_snapshots": int(snap_times.size),
              "realised_event": bool(ev >= 0)},
    )

