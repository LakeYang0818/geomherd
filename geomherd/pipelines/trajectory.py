"""Per-trajectory pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np

from geomherd.baselines import (
    AaMiConfig, CsadCckConfig, JiangConfig, LapCsadConfig,
    LsvConfig, SandhuConfig, SrinivasanConfig,
    aa_mi_alarm, csad_cck_alarm, jiang_alarm, lap_csad_alarm,
    lsv_alarm, sandhu_alarm, srinivasan_alarm,
)
from geomherd.detectors import OneSidedCUSUM
from geomherd.geometry import (
    AgentGraphConfig,
    CorrelationGraphConfig,
    OllivierRicciCurvature,
    SignDecompositionConfig,
    agent_graph_trajectory,
    beta_minus_trace,
    kappa_pos_mean_trace,
)
from geomherd.pipelines.config import ExperimentConfig
from geomherd.substrates.cws import CwsParams, CwsSimulator
from geomherd.substrates.vicsek import VicsekParams, VicsekSimulator


def build_substrate(
    cfg: ExperimentConfig,
    sweep_value: float,
    seed: int,
) -> dict[str, np.ndarray]:
    name = cfg.substrate.name.lower()
    if name == "cws":
        params = CwsParams(
            N_noise=cfg.substrate.n_agents,
            N_fund=max(1, cfg.substrate.n_agents // 10),
            n_assets=cfg.substrate.n_assets,
            T=cfg.substrate.horizon,
            kappa=sweep_value * cfg.substrate.n_assets,
            kappa_dynamic=False,
            seed=seed,
        )
        return CwsSimulator(params).simulate()
    if name == "vicsek":
        params = VicsekParams(
            N=cfg.substrate.n_agents,
            L=float(np.sqrt(cfg.substrate.n_agents)),
            eta=float(sweep_value) * 2.0 * np.pi,
            T=cfg.substrate.horizon,
            seed=seed,
        )
        out = VicsekSimulator(params).simulate()
        T = out["actions"].shape[0]
        polarization = out["polarization"]
        prices = 100.0 * np.exp(np.cumsum(
            np.column_stack([polarization, polarization, polarization, polarization])
            * 0.001 - 0.0005, axis=0,
        ))
        return {
            "actions": out["actions"],
            "prices": np.vstack([prices[:1], prices]),
            "returns": np.diff(np.log(prices), axis=0, prepend=np.log(prices[:1])),
            "kappa_history": polarization,
        }
    raise NotImplementedError(
        f"substrate {cfg.substrate.name!r} not yet wired in this build; "
        "supported: 'cws', 'vicsek'. LLM and CTZ are scheduled for follow-up."
    )


def _agent_alarm(
    actions: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[int, float, np.ndarray, np.ndarray]:
    agent_cfg = AgentGraphConfig(
        edge_semantic=cfg.alarm_rule.agent_graph.edge_semantic,
        edge_weight=cfg.alarm_rule.agent_graph.edge_weight,
        window=cfg.alarm_rule.agent_graph.window,
        sparsification=cfg.alarm_rule.agent_graph.sparsification,
        threshold=cfg.alarm_rule.agent_graph.threshold,
        knn_k=cfg.alarm_rule.agent_graph.knn_k,
        top_pct=cfg.alarm_rule.agent_graph.top_pct,
    )
    sign_cfg = SignDecompositionConfig(
        kappa_plus=cfg.alarm_rule.sign_decomposition.kappa_plus,
        kappa_minus=cfg.alarm_rule.sign_decomposition.kappa_minus,
    )
    orc = OllivierRicciCurvature(
        method=cfg.alarm_rule.curvature.method,
        alpha=cfg.alarm_rule.curvature.alpha,
        sinkhorn_reg=cfg.alarm_rule.curvature.sinkhorn_reg,
        sinkhorn_max_iter=cfg.alarm_rule.curvature.sinkhorn_max_iter,
    )
    traj = agent_graph_trajectory(
        actions, snap_every=cfg.alarm_rule.snap_every,
        cfg=agent_cfg, orc=orc,
        kappa_pos_threshold=sign_cfg.kappa_plus,
    )
    kpm = traj["kappa_pos_mean"]
    bm = beta_minus_trace(traj["full_curvatures"], sign_cfg)

    det = OneSidedCUSUM(
        direction=cfg.alarm_rule.cusum.direction,
        baseline_window=cfg.alarm_rule.cusum.baseline_window,
        k_sigma=cfg.alarm_rule.cusum.k_sigma,
        h_sigma=cfg.alarm_rule.cusum.h_sigma,
    )
    det.fit_baseline(kpm)
    result = det.detect(kpm)
    if result.alarm_idx is not None:
        alarm_idx = int(result.alarm_idx)
        alarm_t = int(traj["snap_times"][alarm_idx])
        alarm_kappa = float(kpm[alarm_idx]) if np.isfinite(kpm[alarm_idx]) else float("nan")
    else:
        alarm_t = -1
        alarm_kappa = float("nan")
    return alarm_t, alarm_kappa, kpm, bm


def _baselines(
    actions: np.ndarray,
    prices: np.ndarray,
    cfg: ExperimentConfig,
    baseline_T: int,
) -> dict[str, int]:
    n_assets = prices.shape[1] if prices.ndim == 2 else 1
    out: dict[str, int] = {}
    if cfg.baselines.csad_cck and n_assets >= 4:
        out["csad_cck"] = int(csad_cck_alarm(prices, baseline_T)["alarm_t"])
    if cfg.baselines.lsv:
        out["lsv"] = int(lsv_alarm(actions, baseline_T, cfg=LsvConfig())["alarm_t"])
    if cfg.baselines.sandhu and n_assets >= 4:
        out["sandhu"] = int(sandhu_alarm(prices, baseline_T)["alarm_t"])
    if cfg.baselines.srinivasan and n_assets >= 4:
        out["srinivasan"] = int(srinivasan_alarm(prices, baseline_T)["alarm_t"])
    if cfg.baselines.lap_csad and n_assets >= 4:
        out["lap_csad"] = int(lap_csad_alarm(prices, baseline_T)["alarm_t"])
    if cfg.baselines.jiang:
        out["jiang"] = int(jiang_alarm(actions, baseline_T)["alarm_t"])
    if cfg.baselines.aa_mi:
        out["aa_mi"] = int(aa_mi_alarm(actions, baseline_T)["alarm_t"])
    return out


def _detect_event_onset(
    kappa_history: np.ndarray,
    n_assets: int,
    baseline_T: int,
) -> int:
    kc = float(n_assets)
    threshold = 1.5 * kc
    for t in range(baseline_T, len(kappa_history)):
        if kappa_history[t] > threshold:
            return int(t)
    return -1


def run_one_trajectory(
    cfg: ExperimentConfig,
    sweep_value: float,
    seed_index: int,
    baseline_T: int | None = None,
) -> dict[str, Any]:
    seed = hash((cfg.seed_policy.master_seed, sweep_value, seed_index)) & 0xFFFF_FFFF
    out = build_substrate(cfg, sweep_value, int(seed))
    actions = out["actions"]
    prices = out["prices"][:-1]
    kappa_history = out.get("kappa_history", np.full(actions.shape[0], np.nan))

    bt = baseline_T if baseline_T is not None else actions.shape[0] // 3

    geom_alarm_t, geom_alarm_kappa, _kpm, _bm = _agent_alarm(actions, cfg)
    baseline_alarms = _baselines(actions, prices, cfg, bt)
    event_onset = _detect_event_onset(kappa_history, cfg.substrate.n_assets, bt)

    record = {
        "experiment_id": cfg.experiment_id,
        "sweep_value": float(sweep_value),
        "seed_index": int(seed_index),
        "seed_used": int(seed),
        "baseline_T": int(bt),
        "horizon": int(actions.shape[0]),
        "event_onset_t": int(event_onset),
        "geomherd_alarm_t": int(geom_alarm_t),
        "geomherd_alarm_kappa": float(geom_alarm_kappa),
    }
    for name, t in baseline_alarms.items():
        record[f"{name}_alarm_t"] = int(t)
    return record
