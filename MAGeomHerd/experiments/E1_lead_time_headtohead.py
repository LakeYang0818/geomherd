"""
E1 — Head-to-head lead-time experiment  (Paper 1 §4.1; Table 1)
v2: post-debug rewrite.

Changes from v1:
  - Per-substrate ABM dispatch: ctz uses ChenAsymmetricABM, cws uses
    OnVectorABM, both via `_step_timestep` + `action_history` interface.
  - Actions extraction now reads `model.action_history` directly (which
    Patches 1 + 2 added). No more bogus `np.sign(returns).repeat(N)`
    fallback that was making baselines fire -1.
  - Sweep dispatch: cws sweeps κ via `kappa_t`; ctz sweeps `max_group_size`
    via a multiplier interpretation (since CTZ has no explicit κ knob).
  - `compute_delta` now emits explicit NaN + diagnostics.json instead of
    silently dropping pairs when one side has no detection.
  - Quick-mode override propagates to BOTH ABM families (was OnVectorABM-only).

THE LOAD-BEARING EXPERIMENT.

Compares the same Ricci machinery applied to two substrates side-by-side
on every trajectory:
  * GeomHerd (agent graph)         — causal upstream
  * Srinivasan 2026 (corr graph)   — causal downstream

Plus the full baseline grid:
  csad_simple, sandhu2016, gong2023, tessera2026
  (bury2021 + persistent_homology deferred to Sprint 3)

Reports per-trajectory alarm time, per-substrate lead-time over CSAD, and
the headline metric:

    Δ := lead_time(agent_graph τ_sing) - lead_time(corr_graph Srinivasan)

with cluster-bootstrap 95% CI on Δ. Go/no-go gate: Δ ≥ 5 sim steps, CI
not crossing zero.

Outputs
-------
<output_dir>/   (from YAML; canonical paper run: MAGeomHerd/results/E1_v34c_cws_scale2/)
    per_trajectory.csv          — every (substrate, sweep, seed, diag) row
    lead_times_summary.json     — median + BCa CI per (substrate, diag)
    delta_agent_vs_corr.json    — headline number Δ
    auroc_at_horizons.json
    paired_bootstrap.json
    diagnostics_health.json     — NEW: detection rates per diagnostic per
                                    substrate, surfacing baselines that
                                    failed to fire so we can debug their
                                    thresholds without re-running E1.
    config_used.yaml            — the resolved config

Usage
-----
    python -m MAGeomHerd.experiments.E1_lead_time_headtohead --config E1_headtohead
    python -m MAGeomHerd.experiments.E1_lead_time_headtohead --quick
    python -m MAGeomHerd.experiments.E1_lead_time_headtohead --config MAGeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml \\
        --quick --n-seeds-per-value 5 --kappa-bar-k-sigma 2.0 --kappa-bar-direction up \\
        --output-suffix _calib_k2.0_up
"""

from __future__ import annotations

import os
import sys

# macOS + conda: pin BLAS/OpenMP *before* NumPy / SciPy / POT load.  Otherwise
# `libc++abi: mutex lock failed: Invalid argument` can abort when POT's LP
# backend and MKL/OpenBLAS both initialize OpenMP (E1 is often run directly,
# unlike parallel_seed_runner which already sets these in its parent).
_BLAS_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _k in _BLAS_ENV_VARS:
    os.environ.setdefault(_k, "1")
# Intel OpenMP duplicate-runtime guard (harmless if unused).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import importlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.baselines import (
    Gong2023Config, gong2023_alarm,
    Sandhu2016Config, sandhu2016_alarm,
    Srinivasan2026Config, srinivasan2026_alarm,
    Tessera2026Config, tessera2026_alarm,
)
from common.baselines.jiang2023 import Jiang2023Detector
from common.baselines.lsv1992 import LSVDetector
from common.geometry.agent_graph import (
    AgentGraphConfig,
    agent_graph_trajectory,
    tau_sing_agent_graph,
)
from common.geometry.correlation_graph import CorrelationGraphConfig
from common.geometry.pinch_points import PinchConfig
from common.utils import (
    cluster_bootstrap_lead,
    auroc_ews,
    paired_bootstrap_test,
    csad_measure,
)


# =============================================================================
# Substrate dispatch — return a model that exposes `_step_timestep`,
# `return_history`, `price_history`, `action_history` after manual stepping.
# =============================================================================


def build_abm_for_seed(
    sub_cfg: Dict, seed: int, sweep_value: float, ramp_cfg: Dict,
) -> Tuple[Any, Dict]:
    """Instantiate the substrate ABM for a single seed.

    Returns
    -------
    model        : instantiated ABM (already containing per-step state)
    seed_info    : dict with metadata used by run_one_trajectory:
                       T, baseline_T, n_assets, kappa_ramp_fn (callable
                       (t) -> float, or None if substrate has no κ knob)
    """
    abm_module = importlib.import_module(sub_cfg["abm_module"])
    abm_class = getattr(abm_module, sub_cfg["abm_class"])
    params = dict(sub_cfg["params"])
    sweep_kind = sub_cfg.get("sweep_kind", "kappa_over_kc")

    # ---- OnVectorABM (CWS) ------------------------------------------------
    if sub_cfg["abm_class"] == "OnVectorABM":
        from common.abm import OnVectorABMParams
        p = OnVectorABMParams(**{**params, "seed": seed})
        n_assets = p.n_assets
        kappa_c = float(n_assets)
        if sweep_kind == "kappa_over_kc":
            s_base = float(ramp_cfg["s_base"])
            s_post = float(ramp_cfg["s_post"]) * float(sweep_value) / 1.3
            # ramp interpolates from s_base to s_post * (sweep / 1.3) so a
            # sweep value of 1.3 reproduces the v1 default; sweep > 1.3
            # creates a stronger post-ramp κ.

            def kappa_fn(t: int) -> float:
                if t < ramp_cfg["baseline_T"]:
                    return s_base * kappa_c
                frac = min(1.0, (t - ramp_cfg["baseline_T"])
                           / max(p.T - ramp_cfg["baseline_T"], 1))
                return (s_base + (s_post - s_base) * frac) * kappa_c
        else:
            kappa_fn = None
        model = abm_class(p)
        return model, {"T": p.T, "n_assets": n_assets, "kappa_fn": kappa_fn,
                        "abm_kind": "cws"}

    # ---- ChenAsymmetricABM (CTZ) -----------------------------------------
    if sub_cfg["abm_class"] == "ChenAsymmetricABM":
        from common.abm.chen2013 import ChenABMParams
        p_dict = dict(params)
        # Map sweep_value (which we interpret as κ/κ_c-like in [0.5..2.5])
        # to a max_group_size multiplier. Sweep=2.5 → strongly herding (cap
        # large); sweep=0.5 → very fragmented (cap small).
        if sweep_kind == "max_group_size_multiplier":
            base_cap = int(p_dict.get("max_group_size", 50))
            new_cap = max(5, int(round(base_cap * float(sweep_value))))
            p_dict["max_group_size"] = new_cap
        elif sweep_kind == "kappa_over_kc":
            # Chen has no κ; treat sweep as max_group_size multiplier as
            # the closest analogue.
            base_cap = int(p_dict.get("max_group_size", 50))
            new_cap = max(5, int(round(base_cap * float(sweep_value))))
            p_dict["max_group_size"] = new_cap
        p_dict["seed"] = seed
        cp = ChenABMParams(**p_dict)
        model = abm_class(cp)
        # Chen has no κ ramp — sweep is in the constructor; kappa_fn = None.
        return model, {"T": cp.T, "n_assets": cp.n_assets, "kappa_fn": None,
                        "abm_kind": "ctz"}

    if sub_cfg["abm_class"] == "LLMAgentSimulator":
        from common.abm.llm_agent import (
            LLMAgentSimulator,
            LLMAgentSimulatorConfig,
            SemanticCacheConfig,
        )
        from common.abm.llm_market_clearing import MarketClearingConfig
        from common.abm.llm_client import LLMClientConfig

        p_dict = dict(params)

        p_dict["behavioral_uniformity"] = float(sweep_value)

        p_dict["population_seed"] = int(p_dict.get("population_seed", 42)) + seed
        p_dict["abm_seed"] = seed

        market_block = p_dict.pop("market", {})
        cache_block = p_dict.pop("cache", {})
        llm_block = p_dict.pop("llm", {})

        # Disk-cache / Bedrock knobs live under params.cache in Sprint YAML.
        if cache_block.get("cache_dir"):
            llm_block.setdefault("cache_dir", cache_block["cache_dir"])
        if cache_block.get("ledger_path") and not llm_block.get("cost_ledger_path"):
            llm_block["cost_ledger_path"] = cache_block["ledger_path"]
        if "readonly" in cache_block:
            llm_block.setdefault("cache_readonly", bool(cache_block["readonly"]))
        if cache_block.get("on_miss"):
            llm_block.setdefault("on_miss", str(cache_block["on_miss"]))

        cache_semantic = {
            k: v
            for k, v in cache_block.items()
            if k not in ("cache_dir", "ledger_path", "readonly", "on_miss")
        }

        # >>> sprint2_fix::market_block_filter >>>
        import dataclasses as _dc
        import sys as _sys

        def _normalize_llm_market_yaml(block: Dict[str, Any]) -> Dict[str, Any]:
            b = dict(block)
            if "clearing_mode" in b:
                cm = str(b.pop("clearing_mode")).lower().replace("-", "_")
                mode_map = {
                    "uniform_price": "linear_impact",
                    "linear_impact": "linear_impact",
                    "square_root_impact": "square_root_impact",
                    "proportional_share": "proportional_share",
                }
                b.setdefault("mechanism", mode_map.get(cm, "linear_impact"))
            if "impact_coefficient" in b:
                ic = float(b.pop("impact_coefficient"))
                if ic > 0 and math.isfinite(ic):
                    b.setdefault("market_depth", 1.0 / ic)
            return b

        def _filter_known(block, cls, name):
            try:
                known = {f.name for f in _dc.fields(cls)}
            except TypeError:
                return dict(block)
            unknown = [k for k in block if k not in known]
            if unknown:
                print(
                    f"  [build_abm_for_seed] {name}: dropping unknown YAML "
                    f"keys {unknown}",
                    file=_sys.stderr,
                )
            return {k: v for k, v in block.items() if k in known}

        market_block = _filter_known(
            _normalize_llm_market_yaml(market_block),
            MarketClearingConfig,
            "market",
        )
        cache_block = _filter_known(cache_semantic, SemanticCacheConfig, "cache")
        llm_block = _filter_known(llm_block, LLMClientConfig, "llm")
        # <<< sprint2_fix::market_block_filter <<<

        market_cfg = MarketClearingConfig(**market_block)
        cache_cfg = SemanticCacheConfig(**cache_block)
        llm_cfg = LLMClientConfig(**llm_block)

        sim_cfg = LLMAgentSimulatorConfig(
            market_cfg=market_cfg,
            cache_cfg=cache_cfg,
            llm_cfg=llm_cfg,
            **p_dict,
        )
        model = LLMAgentSimulator(sim_cfg)
        return model, {
            "T": sim_cfg.T,
            "n_assets": 1,
            "kappa_fn": None,
            "abm_kind": "llm_agent",
        }

    raise ValueError(f"Unknown abm_class: {sub_cfg['abm_class']}")


# =============================================================================
# Single-trajectory runner
# =============================================================================


def detect_event_onset(
    returns: np.ndarray,
    baseline_T: int,
    k_sigma: float,
    event_window: int = 20,
) -> int:
    """Phase-transition onset via rolling mean of |R_m|, not single-step.

    Single-step criterion is easily triggered by independent noise spikes.
    The rolling-mean criterion requires the trailing ``event_window`` average
    of |R_m| to exceed k_sigma * baseline σ — a sustained high-volatility regime.
    """
    rm = returns.mean(axis=1) if returns.ndim > 1 else returns
    base = rm[:baseline_T]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return -1
    sigma = float(np.std(base) + 1e-12)
    threshold = float(k_sigma * sigma)

    abs_rm = np.abs(rm)
    if len(abs_rm) < baseline_T + event_window:
        return -1

    cs = np.cumsum(abs_rm, dtype=float)
    rolling = np.empty_like(abs_rm)
    rolling[:event_window] = np.nan
    rolling[event_window:] = (
        (cs[event_window:] - cs[:-event_window]) / event_window
    )

    for t in range(baseline_T + event_window, len(rolling)):
        if rolling[t] > threshold:
            return int(t)
    return -1


def detect_event_onset_llm_agent(
    actions: np.ndarray,
    majority_threshold: float = 0.6,
    persist_steps: int = 5,
    skip_initial: int = 100,
) -> int:
    """LLM-agent cascade onset: persistent same-sign action majority.

    Defines τ* as the first t after `skip_initial` where the fraction of
    agents with same-sign action exceeds `majority_threshold` for at least
    `persist_steps` consecutive steps.

    Mirrors the heuristic in common/abm/llm_tau_star.py so that the
    ground-truth definition is consistent across E1 and standalone
    LLM-agent runs.

    Parameters
    ----------
    actions : (T, N) int8 array of {-1, 0, +1}
    majority_threshold : float in (0.5, 1.0)
        Fraction of agents acting in the same direction needed to declare
        majority. Default 0.6.
    persist_steps : int
        How many consecutive steps the majority must hold.
    skip_initial : int
        Skip the first this-many steps to avoid bootstrap volatility being
        flagged as cascade.

    Returns
    -------
    int   first t where the cascade begins, or -1 if none.
    """
    if actions.ndim != 2:
        return -1
    T, N = actions.shape
    if T < skip_initial + persist_steps:
        return -1

    pos_frac = (actions == 1).sum(axis=1) / float(N)
    neg_frac = (actions == -1).sum(axis=1) / float(N)
    majority = np.maximum(pos_frac, neg_frac)

    consecutive = 0
    for t in range(skip_initial, T):
        if majority[t] >= majority_threshold:
            consecutive += 1
            if consecutive >= persist_steps:
                return int(t - persist_steps + 1)
        else:
            consecutive = 0
    return -1


def detect_event_onset_llm_order_parameter(
    actions: np.ndarray,
    skip_initial: int,
    *,
    baseline_window: int = 200,
    k_sigma: float = 2.5,
    persist_steps: int = 3,
) -> int:
    """CWS-style z-score on M(t) = mean signed action (supercritical onset).

    Matches sprint2 ``llm_event_definition._order_parameter_event``: baseline (μ, σ)
    on ``M[skip_initial:skip_initial+baseline_window]``, then sustained crossing.
    """
    M = np.sign(actions).mean(axis=1)
    ps = max(1, int(persist_steps))
    start_scan = skip_initial + int(baseline_window)
    if M.size <= start_scan:
        return -1
    base = M[skip_initial : skip_initial + int(baseline_window)]
    mu = float(base.mean())
    sd = float(base.std() + 1e-9)
    thr = float(k_sigma * sd)
    run = 0
    for t in range(start_scan, M.size):
        if abs(M[t] - mu) > thr:
            run += 1
            if run >= ps:
                return int(t - ps + 1)
        else:
            run = 0
    return -1


def detect_event_onset_llm_cumulative_drift(
    actions: np.ndarray,
    skip_initial: int,
    k_sigma: float = 2.0,
) -> int:
    """Cumulative drift of signed-action mean crosses baseline σ."""
    M = np.sign(actions).mean(axis=1)
    if M.size <= skip_initial + 50:
        return -1
    cum = np.cumsum(M - M[skip_initial : skip_initial + 30].mean())
    base = cum[skip_initial : skip_initial + 30]
    sd = float(base.std() + 1e-9)
    for t in range(skip_initial + 30, cum.size):
        if abs(cum[t]) > k_sigma * sd:
            return int(t)
    return -1


def run_one_trajectory(
    seed: int,
    sub_cfg: Dict,
    sweep_value: float,
    ramp_cfg: Dict,
) -> Dict:
    """Run one ABM trajectory to completion and harvest per-step state.

    Returns
    -------
    dict with:
        prices  : (T+1, n_assets)  — note: T+1 because index 0 is initial
        returns : (T, n_assets)
        actions : (T, N) int8
        event_t : int  — first t where rolling-mean |R_m| exceeds threshold (-1 if none)
        baseline_T : int
        seed : int
        T, n_assets, abm_kind
    """
    model, info = build_abm_for_seed(sub_cfg, seed, sweep_value, ramp_cfg)
    T = info["T"]
    n_assets = info["n_assets"]
    kappa_fn = info["kappa_fn"]

    for t in range(T):
        if kappa_fn is not None:
            model.kappa_t = kappa_fn(t)
        model._step_timestep(t)
    if hasattr(model, "_step_index"):
        model._step_index = T

    returns = np.asarray(model.return_history)        # (T, n_assets)
    prices = np.asarray(model.price_history)          # (T+1, n_assets)
    actions = np.asarray(model.action_history)        # (T, N) int8

    abm_kind = info["abm_kind"]
    if abm_kind == "llm_agent":
        llm_baseline_T = int(ramp_cfg.get("baseline_T_llm",
                                           ramp_cfg["baseline_T"]))
        llm_event_cfg = ramp_cfg.get("llm_agent_event", {})
        skip_initial = int(llm_event_cfg.get("skip_initial", 100))
        det_raw = llm_event_cfg.get("detector") or llm_event_cfg.get(
            "definition", "majority"
        )
        det = str(det_raw).lower()
        if det == "order_parameter":
            event_t = detect_event_onset_llm_order_parameter(
                actions,
                skip_initial,
                baseline_window=int(llm_event_cfg.get("baseline_window", 200)),
                k_sigma=float(llm_event_cfg.get("k_sigma", 2.5)),
                persist_steps=int(
                    llm_event_cfg.get(
                        "order_parameter_persist_steps",
                        llm_event_cfg.get("op_persist_steps", 3),
                    )
                ),
            )
        elif det in ("cumulative_drift", "cum_drift"):
            event_t = detect_event_onset_llm_cumulative_drift(
                actions,
                skip_initial=skip_initial,
                k_sigma=float(llm_event_cfg.get("k_sigma", 2.0)),
            )
        else:
            event_t = detect_event_onset_llm_agent(
                actions,
                majority_threshold=float(llm_event_cfg.get("majority_threshold", 0.6)),
                persist_steps=int(llm_event_cfg.get("persist_steps", 5)),
                skip_initial=skip_initial,
            )
        fb = str(llm_event_cfg.get("fallback_on_no_event", "minus_one")).lower()
        if event_t < 0 and fb == "skip_initial":
            event_t = skip_initial
        traj_baseline_T = llm_baseline_T
    else:
        event_t = detect_event_onset(
            returns,
            int(ramp_cfg["baseline_T"]),
            float(ramp_cfg["k_sigma_event"]),
            event_window=int(ramp_cfg.get("event_window", 20)),
        )
        traj_baseline_T = int(ramp_cfg["baseline_T"])

    return {
        "seed": int(seed),
        "prices": prices,
        "returns": returns,
        "actions": actions,
        "event_t": int(event_t),
        "baseline_T": int(traj_baseline_T),
        "T": int(T),
        "n_assets": int(n_assets),
        "abm_kind": info["abm_kind"],
    }


# =============================================================================
# Diagnostic dispatcher
# =============================================================================


def normalize_agent_graph_cfg(d: Optional[Dict]) -> AgentGraphConfig:
    """Map YAML aliases (threshold_w0, continuous edges) to AgentGraphConfig."""
    if not d:
        return AgentGraphConfig()
    d2 = dict(d)
    if "threshold_w0" in d2 and "threshold" not in d2:
        d2["threshold"] = float(d2.pop("threshold_w0"))
    if d2.get("edge_weight") == "continuous":
        d2["edge_weight"] = "cosine"
    return AgentGraphConfig(**d2)


def diag_csad_simple(
    traj: Dict,
    baseline_T: int,
    k_sigma: float,
    warmup_steps: Optional[int] = None,
) -> Dict:
    csad = csad_measure(traj["returns"])["csad"]
    bt = int(warmup_steps) if warmup_steps is not None else int(baseline_T)
    base = csad[:bt]
    base = base[np.isfinite(base)]
    if len(base) < 4:
        return {"alarm_t": -1, "method": "csad_simple"}
    threshold = float(base.mean() + k_sigma * base.std(ddof=1))
    for t in range(bt, len(csad)):
        if csad[t] > threshold:
            return {"alarm_t": int(t), "threshold": threshold,
                    "method": "csad_simple"}
    return {"alarm_t": -1, "threshold": threshold, "method": "csad_simple"}


def diag_geomherd_tau_sing(traj: Dict, baseline_T: int,
                           agent_graph_cfg: AgentGraphConfig,
                           snap_every: int,
                           k_sigma: float = 3.0,
                           warmup_steps: Optional[int] = None) -> Dict:
    eff_bt = (
        max(int(baseline_T), int(warmup_steps))
        if warmup_steps is not None
        else int(baseline_T)
    )
    _ = k_sigma  # reserved for future pinch/threshold wiring from YAML
    out = tau_sing_agent_graph(
        traj["actions"], baseline_T=eff_bt, snap_every=snap_every,
        cfg=agent_graph_cfg,
    )
    return {"alarm_t": int(out["alarm_t"]),
            "kappa_star": float(out["kappa_star"]),
            "method": "geomherd_tau_sing"}


def diag_geomherd_kappa_bar(traj: Dict, baseline_T: int,
                             agent_graph_cfg: AgentGraphConfig,
                             snap_every: int, k_sigma: float = 3.0,
                             warmup_steps: Optional[int] = None,
                             direction: str = "up",
                             detector_kind: str = "zscore",
                             ewma_alpha: float = 0.1,
                             kendall_window: int = 50,
                             kendall_threshold: float = 0.5,
                             curvature_scalar: str = "kappa_bar",
                             cusum_slack_sigma: float = 0.5,
                             cusum_h_sigma: float = 4.0) -> Dict:
    """v34d ablation: dispatch κ̄_OR alarm by ``detector_kind``.

    ``detector_kind`` ∈ {"zscore", "cusum", "ewma", "kendall_tau"}.
    Default ``"zscore"`` preserves legacy production behavior.

    ``curvature_scalar`` selects which per-snapshot series feeds the rule:
    ``kappa_bar`` (global mean over edges) or ``kappa_pos_mean`` (mean over
    edges with κ_OR>0 only; §4.2 κ̄⁺_OR headline path).

    For ``detector_kind=="cusum"``, Page's rule uses slack ``k`` and decision
    interval ``h`` in baseline-σ units (see ``OneSidedCUSUM``). These are
    **not** the same as z-score ``k_sigma``; pass ``cusum_slack_sigma`` and
    ``cusum_h_sigma`` explicitly (defaults 0.5 / 4.0). Older YAML mistakenly
    reused ``k_sigma`` as CUSUM slack, yielding ``k≈2σ`` and near-never fires.
    """
    eff_bt = (
        max(int(baseline_T), int(warmup_steps))
        if warmup_steps is not None
        else int(baseline_T)
    )
    tr = agent_graph_trajectory(traj["actions"], snap_every=snap_every,
                                 cfg=agent_graph_cfg)
    snap_times = tr["snap_times"]
    cs = str(curvature_scalar or "kappa_bar").strip()
    if cs not in ("kappa_bar", "kappa_pos_mean"):
        cs = "kappa_bar"
    kbar = np.asarray(tr[cs], dtype=np.float64)
    base_mask = snap_times < eff_bt
    base_vals = kbar[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {"alarm_t": -1, "method": "geomherd_kappa_bar",
                "detector_kind": detector_kind}
    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    direction = str(direction or "up").lower().strip()
    detector_kind = str(detector_kind or "zscore").lower().strip()

    # ---- z-score (legacy default) ------------------------------------------
    if detector_kind == "zscore":
        thr_hi = mu + k_sigma * sigma
        thr_lo = mu - k_sigma * sigma

        def _fires(v: float) -> bool:
            if not np.isfinite(v):
                return False
            if direction == "down":
                return bool(v <= thr_lo)
            if direction == "abs":
                return bool(abs(v - mu) >= k_sigma * sigma)
            return bool(v >= thr_hi)

        threshold = float(thr_hi if direction != "down" else thr_lo)
        for i, t_snap in enumerate(snap_times):
            if t_snap < eff_bt:
                continue
            if _fires(float(kbar[i])):
                return {"alarm_t": int(t_snap), "threshold": threshold,
                        "method": "geomherd_kappa_bar",
                        "detector_kind": "zscore"}
        return {"alarm_t": -1, "threshold": threshold,
                "method": "geomherd_kappa_bar",
                "detector_kind": "zscore"}

    # ---- CUSUM (Page 1954, via OneSidedCUSUM) -----------------------------
    if detector_kind == "cusum":
        try:
            from common.diagnostics.cusum_slope_detector import OneSidedCUSUM
        except Exception as exc:
            print(f"[diag_geomherd_kappa_bar] WARN: CUSUM unavailable "
                  f"({exc}); falling back to z-score.", flush=True)
            return diag_geomherd_kappa_bar(
                traj, baseline_T, agent_graph_cfg, snap_every,
                k_sigma=k_sigma, warmup_steps=warmup_steps,
                direction=direction, detector_kind="zscore",
                curvature_scalar=cs)
        trace = np.asarray(kbar, dtype=np.float64)
        n_base = int(np.sum(base_mask))
        if n_base < 4:
            return {"alarm_t": -1, "method": "geomherd_kappa_bar",
                    "detector_kind": "cusum"}
        cusum_dir = "up" if direction != "down" else "down"
        k_slack = float(cusum_slack_sigma)
        h_dec = float(cusum_h_sigma)
        if k_slack < 0 or not np.isfinite(k_slack):
            k_slack = 0.5
        if h_dec <= 0 or not np.isfinite(h_dec):
            h_dec = 4.0
        det = OneSidedCUSUM(
            direction=cusum_dir,
            baseline_window=n_base,
            k_sigma=k_slack,
            h_sigma=h_dec,
        )
        alarm_idx = det.compute_alarm_t(trace)
        if alarm_idx is None:
            return {"alarm_t": -1, "method": "geomherd_kappa_bar",
                    "detector_kind": "cusum"}
        alarm_idx = int(alarm_idx)
        if 0 <= alarm_idx < len(snap_times):
            return {"alarm_t": int(snap_times[alarm_idx]),
                    "method": "geomherd_kappa_bar",
                    "detector_kind": "cusum"}
        return {"alarm_t": -1, "method": "geomherd_kappa_bar",
                "detector_kind": "cusum"}

    # ---- EWMA --------------------------------------------------------------
    if detector_kind == "ewma":
        alpha = float(ewma_alpha)
        if not (0 < alpha <= 1):
            alpha = 0.1
        sigma_ewma = sigma * np.sqrt(alpha / max(2.0 - alpha, 1e-9))
        ewma = mu
        for i, t_snap in enumerate(snap_times):
            if t_snap < eff_bt:
                continue
            v = float(kbar[i])
            if not np.isfinite(v):
                continue
            ewma = (1 - alpha) * ewma + alpha * v
            dev = ewma - mu
            if direction == "down":
                fires = dev <= -k_sigma * sigma_ewma
            elif direction == "abs":
                fires = abs(dev) >= k_sigma * sigma_ewma
            else:
                fires = dev >= k_sigma * sigma_ewma
            if fires:
                return {"alarm_t": int(t_snap),
                        "method": "geomherd_kappa_bar",
                        "detector_kind": "ewma"}
        return {"alarm_t": -1, "method": "geomherd_kappa_bar",
                "detector_kind": "ewma"}

    # ---- Kendall-τ slope-only ---------------------------------------------
    if detector_kind == "kendall_tau":
        try:
            from common.diagnostics.cusum_slope_detector import _kendall_tau
        except Exception as exc:
            print(f"[diag_geomherd_kappa_bar] WARN: kendall unavailable "
                  f"({exc}); falling back to z-score.", flush=True)
            return diag_geomherd_kappa_bar(
                traj, baseline_T, agent_graph_cfg, snap_every,
                k_sigma=k_sigma, warmup_steps=warmup_steps,
                direction=direction, detector_kind="zscore",
                curvature_scalar=cs)
        win = int(kendall_window)
        thr = float(kendall_threshold)
        for i, t_snap in enumerate(snap_times):
            if t_snap < eff_bt:
                continue
            if i < win:
                continue
            window = kbar[i - win + 1: i + 1]
            tau = _kendall_tau(np.asarray(window, dtype=np.float64))
            if direction == "down":
                fires = tau <= -thr
            elif direction == "abs":
                fires = abs(tau) >= thr
            else:
                fires = tau >= thr
            if fires:
                return {"alarm_t": int(t_snap),
                        "method": "geomherd_kappa_bar",
                        "detector_kind": "kendall_tau"}
        return {"alarm_t": -1, "method": "geomherd_kappa_bar",
                "detector_kind": "kendall_tau"}

    print(f"[diag_geomherd_kappa_bar] WARN: unknown detector_kind="
          f"{detector_kind!r}; falling back to z-score.", flush=True)
    return diag_geomherd_kappa_bar(
        traj, baseline_T, agent_graph_cfg, snap_every,
        k_sigma=k_sigma, warmup_steps=warmup_steps,
        direction=direction, detector_kind="zscore",
        curvature_scalar=cs)


def diag_srinivasan2026(traj: Dict, baseline_T: int, cfg_dict: Dict,
                         snap_every: int) -> Dict:
    cfg = Srinivasan2026Config(
        corr_cfg=CorrelationGraphConfig(**cfg_dict.get("corr_cfg", {})),
        pinch_cfg=PinchConfig(),
        snap_every=snap_every,
    )
    res = srinivasan2026_alarm(traj["prices"][:traj["T"]], baseline_T, cfg)
    return {"alarm_t": int(res["alarm_t"]), "method": "srinivasan2026"}


def diag_sandhu2016(traj: Dict, baseline_T: int, cfg_dict: Dict,
                     snap_every: int) -> Dict:
    cfg = Sandhu2016Config(
        corr_cfg=CorrelationGraphConfig(**cfg_dict.get("corr_cfg", {})),
        snap_every=snap_every,
        k_sigma=float(cfg_dict.get("k_sigma", 3.0)),
        direction=str(cfg_dict.get("direction", "down")),
    )
    res = sandhu2016_alarm(traj["prices"][:traj["T"]], baseline_T, cfg)
    return {"alarm_t": int(res["alarm_t"]), "method": "sandhu2016"}


def diag_gong2023(traj: Dict, baseline_T: int, cfg_dict: Dict,
                   snap_every: int) -> Dict:
    cfg = Gong2023Config(
        corr_cfg=CorrelationGraphConfig(**cfg_dict.get("corr_cfg", {})),
        snap_every=snap_every,
        k_sigma=float(cfg_dict.get("k_sigma", 3.0)),
    )
    res = gong2023_alarm(traj["prices"][:traj["T"]], baseline_T, cfg)
    return {"alarm_t": int(res["alarm_t"]), "method": "gong2023"}


def diag_tessera2026(traj: Dict, baseline_T: int, cfg_dict: Dict,
                      snap_every: int) -> Dict:
    # v34d patch: propagate `degenerate` and `baseline_cv` so the diagnostics
    # aggregator can distinguish "detector never fired because threshold
    # never crossed" from "detector cannot fire because the saturated
    # baseline made σ collapse below numerical resolution".
    cfg = Tessera2026Config(
        agent_graph_cfg=normalize_agent_graph_cfg(
            cfg_dict.get("agent_graph_cfg")),
        snap_every=snap_every,
        k_sigma=float(cfg_dict.get("k_sigma", 3.0)),
        direction=str(cfg_dict.get("direction", "up")),
    )
    res = tessera2026_alarm(traj["actions"], baseline_T, cfg)
    mu = res.get("baseline_mean", float("nan"))
    sigma_floored = res.get("sigma_floored", float("nan"))
    if mu == mu and sigma_floored == sigma_floored and abs(mu) > 1e-12:
        baseline_cv = float(sigma_floored / abs(mu))
    else:
        baseline_cv = float("nan")
    return {
        "alarm_t": int(res["alarm_t"]),
        "method": "tessera2026",
        "degenerate": bool(res.get("degenerate", False)),
        "baseline_cv": baseline_cv,
    }


def diag_jiang2023(traj: Dict, baseline_T: int, cfg_dict: Dict,
                   snap_every: int) -> Dict:
    """Jiang et al. (2023) Ricci-on-cross-excitation baseline (see jiang2023.py)."""
    _ = baseline_T, snap_every
    det = Jiang2023Detector(
        window=int(cfg_dict.get("window", 100)),
        stride=int(cfg_dict.get("stride", 5)),
        threshold=float(cfg_dict.get("threshold", 0.3)),
        alpha_lazy=float(cfg_dict.get("alpha_lazy", 0.5)),
        baseline_window=int(cfg_dict.get("baseline_window", 200)),
        k_sigma=float(cfg_dict.get("k_sigma", 2.0)),
        direction=str(cfg_dict.get("direction", "down")),
    )
    alarm_t = det.compute_alarm_t(
        np.asarray(traj["actions"], dtype=np.float64))
    return {"alarm_t": int(alarm_t) if alarm_t is not None else -1,
            "method": "jiang2023"}


def diag_lsv1992(traj: Dict, baseline_T: int, cfg_dict: Dict,
                  snap_every: int) -> Dict:
    """LSV trading-overlap statistic on the action stream (see lsv1992.py)."""
    _ = snap_every
    _ = baseline_T
    actions = np.asarray(traj["actions"], dtype=np.float64)
    if actions.ndim == 2:
        actions = actions[..., np.newaxis]
    det = LSVDetector(
        window=int(cfg_dict.get("window", 100)),
        baseline_window=int(cfg_dict.get("baseline_window", 200)),
        k_sigma=float(cfg_dict.get("k_sigma", 2.0)),
        direction=str(cfg_dict.get("direction", "up")),
    )
    alarm_t = det.compute_alarm_t(actions)
    return {"alarm_t": int(alarm_t) if alarm_t is not None else -1,
            "method": "lsv1992"}


# =============================================================================
# Per-trajectory diagnostic dispatch
# =============================================================================


def lead_time(alarm_t: int, event_t: int) -> float:
    if alarm_t < 0 or event_t < 0:
        return float("nan")
    return float(event_t - alarm_t)


DIAG_DISPATCH = {
    "csad_simple": lambda traj, b, c, s: diag_csad_simple(
        traj, b, float(c.get("k_sigma", 3.0)),
        warmup_steps=c.get("warmup_steps")),
    "geomherd_tau_sing": lambda traj, b, c, s: diag_geomherd_tau_sing(
        traj, b, normalize_agent_graph_cfg(c.get("agent_graph_cfg")), s,
        k_sigma=float(c.get("k_sigma", 3.0)),
        warmup_steps=c.get("warmup_steps")),
    "geomherd_kappa_bar": lambda traj, b, c, s: diag_geomherd_kappa_bar(
        traj, b, normalize_agent_graph_cfg(c.get("agent_graph_cfg")), s,
        k_sigma=float(c.get("k_sigma", 3.0)),
        warmup_steps=c.get("warmup_steps"),
        direction=str(c.get("direction", "up")),
        detector_kind=str(c.get("detector_kind", "zscore")),
        ewma_alpha=float(c.get("ewma_alpha", 0.1)),
        kendall_window=int(c.get("kendall_window", 50)),
        kendall_threshold=float(c.get("kendall_threshold", 0.5)),
        curvature_scalar=str(c.get("curvature_scalar", "kappa_bar")),
        cusum_slack_sigma=float(
            c.get("cusum_slack_sigma", c.get("cusum_k_sigma", 0.5))),
        cusum_h_sigma=float(
            c.get("cusum_h_sigma",
                  c.get("cusum_threshold_sigma", 4.0))),
    ),
    "srinivasan2026": lambda traj, b, c, s: diag_srinivasan2026(traj, b, c, s),
    "sandhu2016":     lambda traj, b, c, s: diag_sandhu2016(traj, b, c, s),
    "gong2023":       lambda traj, b, c, s: diag_gong2023(traj, b, c, s),
    "tessera2026":    lambda traj, b, c, s: diag_tessera2026(traj, b, c, s),
    "lsv1992":        lambda traj, b, c, s: diag_lsv1992(traj, b, c, s),
    "jiang2023":    lambda traj, b, c, s: diag_jiang2023(traj, b, c, s),
}


def run_diagnostics_on_trajectory(
    traj: Dict, diag_cfg: Dict, snap_every: int,
) -> Dict[str, Dict[str, float]]:
    baseline_T = traj["baseline_T"]
    event_t = traj["event_t"]
    out: Dict[str, Dict[str, float]] = {}
    for name, dcfg in diag_cfg.items():
        if not dcfg.get("enabled", False):
            continue
        if name not in DIAG_DISPATCH:
            continue
        try:
            d = DIAG_DISPATCH[name](traj, baseline_T, dcfg, snap_every)
        except Exception as e:
            d = {"alarm_t": -1, "error": str(e), "method": name}
        out[name] = {"alarm_t": d["alarm_t"],
                      "lead_t": lead_time(d["alarm_t"], event_t)}
        if "error" in d:
            out[name]["error"] = d["error"]
        for k in ("degenerate", "baseline_cv"):
            if k in d:
                out[name][k] = d[k]
    return out


# =============================================================================
# Aggregation
# =============================================================================


def aggregate_lead_times(per_traj_results: List[Dict],
                          supercrit_cutoff: float = 1.5) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    by_substrate: Dict[str, Dict[str, List[float]]] = {}
    for r in per_traj_results:
        if r["sweep_value"] < supercrit_cutoff:
            continue
        sub = r["substrate"]
        by_substrate.setdefault(sub, {})
        for diag, dval in r["diags"].items():
            by_substrate[sub].setdefault(diag, []).append(dval["lead_t"])
    for sub, diags in by_substrate.items():
        summary[sub] = {}
        for diag, leads in diags.items():
            arr = np.asarray(leads, dtype=float)
            cb = cluster_bootstrap_lead(arr, n_boot=2000)
            summary[sub][diag] = {
                "median_lead": cb["median_lead"],
                "ci_lower": cb["ci_lower"],
                "ci_upper": cb["ci_upper"],
                "detection_rate": cb["detection_rate"],
                "n": int(np.sum(np.isfinite(arr))),
                "n_total": int(len(arr)),
            }
    return summary


def compute_delta(per_traj_results: List[Dict],
                   supercrit_cutoff: float = 1.5) -> Dict[str, Any]:
    """Headline Δ. Returns per-substrate dict, ALWAYS with full keys (NaN
    when paired data is unavailable) — caller can then surface health info
    separately."""
    paired_diffs: Dict[str, List[float]] = {}
    n_eligible: Dict[str, int] = {}
    for r in per_traj_results:
        if r["sweep_value"] < supercrit_cutoff:
            continue
        sub = r["substrate"]
        diags = r["diags"]
        n_eligible[sub] = n_eligible.get(sub, 0) + 1
        if "geomherd_tau_sing" not in diags or "srinivasan2026" not in diags:
            continue
        tau_lead = diags["geomherd_tau_sing"]["lead_t"]
        sri_lead = diags["srinivasan2026"]["lead_t"]
        if not (np.isfinite(tau_lead) and np.isfinite(sri_lead)):
            continue
        paired_diffs.setdefault(sub, []).append(tau_lead - sri_lead)

    out: Dict[str, Any] = {}
    for sub, n_total in n_eligible.items():
        diffs = paired_diffs.get(sub, [])
        if len(diffs) < 3:
            out[sub] = {
                "n_paired": int(len(diffs)),
                "n_eligible_supercritical": int(n_total),
                "median_delta": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "ci_excludes_zero": False,
                "note": "insufficient paired detections; check baseline thresholds",
            }
            continue
        arr = np.asarray(diffs, dtype=float)
        rng = np.random.default_rng(42)
        boots = np.array([
            np.median(rng.choice(arr, size=len(arr), replace=True))
            for _ in range(5000)
        ])
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
        out[sub] = {
            "n_paired": int(len(diffs)),
            "n_eligible_supercritical": int(n_total),
            "median_delta": float(np.median(arr)),
            "ci_lower": float(ci_lo),
            "ci_upper": float(ci_hi),
            "ci_excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
        }
    return out


def diagnostics_health(
    per_traj_results: List[Dict],
    supercrit_cutoff: Optional[float] = None,
) -> Dict[str, Any]:
    """Per-(substrate, diagnostic) detection rate, used to spot baselines
    that failed to fire — surfaces threshold-tuning issues without re-running
    everything.

    When ``supercrit_cutoff`` is set, also report fire rates split by
    sweep_value >= cutoff (supercritical) vs below (subcritical) for
    calibration sweeps on κ̄_OR.
    """
    per_sub: Dict[str, Dict[str, Dict[str, int]]] = {}
    per_sub_super: Dict[str, Dict[str, Dict[str, int]]] = {}
    per_sub_sub: Dict[str, Dict[str, Dict[str, int]]] = {}
    for r in per_traj_results:
        sub = r["substrate"]
        per_sub.setdefault(sub, {})
        if supercrit_cutoff is not None:
            per_sub_super.setdefault(sub, {})
            per_sub_sub.setdefault(sub, {})
        is_super = (
            supercrit_cutoff is not None
            and float(r["sweep_value"]) >= float(supercrit_cutoff)
        )
        for diag, dval in r["diags"].items():
            d_dict = per_sub[sub].setdefault(
                diag, {"fired": 0, "total": 0, "events": 0, "degenerate": 0})
            d_dict["total"] += 1
            if dval["alarm_t"] >= 0:
                d_dict["fired"] += 1
            if dval.get("degenerate", False):
                d_dict["degenerate"] += 1
            if r["event_t"] >= 0:
                d_dict["events"] += 1
            if supercrit_cutoff is not None:
                bucket_super = per_sub_super[sub].setdefault(
                    diag, {"fired": 0, "total": 0, "events": 0, "degenerate": 0})
                bucket_sub = per_sub_sub[sub].setdefault(
                    diag, {"fired": 0, "total": 0, "events": 0, "degenerate": 0})
                if is_super:
                    b = bucket_super
                else:
                    b = bucket_sub
                b["total"] += 1
                if dval["alarm_t"] >= 0:
                    b["fired"] += 1
                if dval.get("degenerate", False):
                    b["degenerate"] += 1
                if r["event_t"] >= 0:
                    b["events"] += 1
    out: Dict[str, Any] = {}
    for sub, diags in per_sub.items():
        out[sub] = {}
        for diag, dct in diags.items():
            n_deg = dct.get("degenerate", 0)
            row = {
                "fire_rate": dct["fired"] / max(dct["total"], 1),
                "event_rate": dct["events"] / max(dct["total"], 1),
                "n_fired": dct["fired"],
                "n_total": dct["total"],
                "n_degenerate": n_deg,
                "degenerate_rate": n_deg / max(dct["total"], 1),
            }
            if supercrit_cutoff is not None:
                ds = per_sub_super.get(sub, {}).get(diag, {"fired": 0, "total": 0, "degenerate": 0})
                db = per_sub_sub.get(sub, {}).get(diag, {"fired": 0, "total": 0, "degenerate": 0})
                row["fire_rate_supercritical"] = ds["fired"] / max(ds["total"], 1)
                row["n_fired_supercritical"] = ds["fired"]
                row["n_total_supercritical"] = ds["total"]
                row["n_degenerate_supercritical"] = ds.get("degenerate", 0)
                row["fire_rate_subcritical"] = db["fired"] / max(db["total"], 1)
                row["n_fired_subcritical"] = db["fired"]
                row["n_total_subcritical"] = db["total"]
                row["n_degenerate_subcritical"] = db.get("degenerate", 0)
            out[sub][diag] = row
    return out


# =============================================================================
# Main
# =============================================================================


def load_config(path: Path) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_sprint4_s1_override(cfg: Dict[str, Any], key: str, raw: str) -> None:
    """Single ``KEY=VALUE`` from ``--override`` (Sprint 4 App E sweeps)."""
    key = key.strip()
    raw = raw.strip()
    if key == "N":
        n = int(float(raw))
        cws = cfg.get("substrates", {}).get("cws", {})
        if not cws.get("enabled", False):
            return
        p = cws.setdefault("params", {})
        p["N_noise"] = n
        p["N_fund"] = max(1, n // 10)
    elif key == "T_w":
        w = int(float(raw))
        for d in cfg.get("diagnostics", {}).values():
            if not isinstance(d, dict):
                continue
            cc = d.get("corr_cfg")
            if isinstance(cc, dict) and "window" in cc:
                cc["window"] = w
            ag = d.get("agent_graph_cfg")
            if isinstance(ag, dict) and "window" in ag:
                ag["window"] = w
    elif key == "sigma":
        sig = float(raw)
        cws = cfg.get("substrates", {}).get("cws", {})
        if cws.get("enabled", False):
            cws.setdefault("params", {})["kappa_sigma"] = sig
    elif key == "theta_LLM":
        t = float(raw)
        llm = cfg.get("substrates", {}).get("llm_agent", {})
        params = llm.setdefault("params", {})
        params.setdefault("llm", {})["temperature"] = t
    else:
        raise SystemExit(
            f"Unknown --override key {key!r} "
            f"(expected N, T_w, sigma, theta_LLM)")


def apply_quick(cfg: Dict) -> Dict:
    """Apply ``quick:`` overrides; propagates snap_every, knn_k, event_window."""
    q = cfg.get("quick", {})
    cfg["sweep"]["n_seeds_per_value"] = q.get("n_seeds_per_value", 3)
    cfg["ramp"]["baseline_T"] = q.get("baseline_T", 200)

    if "snap_every" in q:
        cfg["snap_every"] = int(q["snap_every"])

    if "knn_k" in q:
        knn_k = int(q["knn_k"])
        for diag_cfg in cfg.get("diagnostics", {}).values():
            ag_cfg = diag_cfg.get("agent_graph_cfg")
            if ag_cfg is None:
                continue
            ag_cfg["sparsification"] = "knn"
            ag_cfg["knn_k"] = knn_k

    if "event_window" in q:
        cfg["ramp"]["event_window"] = int(q["event_window"])

    for sub in cfg["substrates"].values():
        if not sub.get("enabled", False):
            continue
        params = sub["params"]
        params["T"] = q.get("T", 600)
        if sub["abm_class"] == "OnVectorABM":
            params["N_noise"] = q.get("N_noise", 100)
            params["N_fund"] = max(2, params["N_noise"] // 10)
        elif sub["abm_class"] == "ChenAsymmetricABM":
            params["N"] = q.get("N_chen", 200)
            params["n_assets"] = q.get("n_assets", params.get("n_assets", 4))
        elif sub["abm_class"] == "LLMAgentSimulator":
            params["N"] = q.get("N_llm", 20)
            params["T"] = q.get("T_llm", 500)
            if q.get("llm_agent_use_mock", True):
                params["use_mock_llm"] = True
            else:
                params["use_mock_llm"] = False

    # Per-substrate baseline_T override for LLM-agent
    if "baseline_T_llm" in q:
        sub = cfg["substrates"].get("llm_agent", {})
        if sub.get("enabled", False):
            cfg["ramp"]["baseline_T_llm"] = int(q["baseline_T_llm"])

    return cfg


def main():
    ap = argparse.ArgumentParser(
        description="Paper 1 §4.1 — head-to-head lead-time experiment (v2).")
    ap.add_argument("--config", type=str,
                     default="MAGeomHerd/configs/E1_headtohead.yaml")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--quick", action="store_true", help="Tiny smoke run.")
    ap.add_argument(
        "--n-seeds-per-value",
        type=int,
        default=None,
        help="Override sweep.n_seeds_per_value after --quick (calibration).",
    )
    ap.add_argument(
        "--n-seeds",
        type=int,
        default=None,
        help="Alias for --n-seeds-per-value (Sprint 4 S1 launcher).",
    )
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable App E sensitivity override (N, T_w, sigma, theta_LLM).",
    )
    ap.add_argument(
        "--kappa-bar-k-sigma",
        type=float,
        default=None,
        help="Override diagnostics.geomherd_kappa_bar.k_sigma.",
    )
    ap.add_argument(
        "--kappa-bar-direction",
        type=str,
        default=None,
        choices=("up", "down", "abs"),
        help="Override diagnostics.geomherd_kappa_bar.direction.",
    )
    ap.add_argument(
        "--output-suffix",
        type=str,
        default=None,
        help="Append to output_dir basename (e.g. _calib_k2.0_up).",
    )
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        cfg_path = (Path(__file__).resolve().parents[1] / "configs"
                    / "E1_headtohead.yaml")
    cfg = load_config(cfg_path)
    if args.quick:
        cfg = apply_quick(cfg)
    seeds_override = (
        args.n_seeds_per_value
        if args.n_seeds_per_value is not None
        else args.n_seeds
    )
    if seeds_override is not None:
        cfg.setdefault("sweep", {})["n_seeds_per_value"] = int(seeds_override)

    for spec in args.override or []:
        if "=" not in spec:
            raise SystemExit(f"--override expects KEY=VALUE, got {spec!r}")
        o_key, o_val = spec.split("=", 1)
        apply_sprint4_s1_override(cfg, o_key, o_val)

    kb = cfg.get("diagnostics", {}).get("geomherd_kappa_bar")
    if kb is not None:
        if args.kappa_bar_k_sigma is not None:
            kb["k_sigma"] = float(args.kappa_bar_k_sigma)
        if args.kappa_bar_direction is not None:
            kb["direction"] = str(args.kappa_bar_direction)

    base_out = Path(args.out_dir or cfg["output_dir"])
    if args.output_suffix:
        base_out = Path(str(base_out) + str(args.output_suffix))
    out_dir = base_out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    snap_every = int(cfg.get("snap_every", 50))
    diag_cfg = cfg.get("diagnostics", {})

    # Build (substrate, sweep, seed) job grid
    remap = cfg["sweep"].get("sweep_value_remap", {})
    jobs: List[Tuple[str, float, int]] = []
    for sub_name, sub in cfg["substrates"].items():
        if not sub.get("enabled", False):
            continue
        sub_remap = remap.get(sub_name, {})
        for v in cfg["sweep"]["values"]:
            v_for_substrate = (
                float(sub_remap.get(v, v)) if sub_remap else float(v)
            )
            for s in range(cfg["sweep"]["n_seeds_per_value"]):
                jobs.append((sub_name, v_for_substrate, s))
    print(f"[E1] {len(jobs)} trajectory jobs")

    per_traj_results: List[Dict] = []
    for j_idx, (sub_name, sweep_val, s) in enumerate(jobs):
        sub = cfg["substrates"][sub_name]
        seed = s * 1000 + int(sweep_val * 100)
        traj = run_one_trajectory(
            seed=seed, sub_cfg=sub, sweep_value=sweep_val,
            ramp_cfg=cfg["ramp"],
        )
        diag_results = run_diagnostics_on_trajectory(traj, diag_cfg, snap_every)
        per_traj_results.append({
            "substrate": sub_name,
            "sweep_value": sweep_val,
            "seed": s,
            "event_t": traj["event_t"],
            "diags": diag_results,
            "abm_kind": traj["abm_kind"],
        })
        diag_summary = {n: int(d["alarm_t"]) for n, d in diag_results.items()}
        print(f"   [{j_idx+1}/{len(jobs)}] sub={sub_name} sweep={sweep_val} "
              f"seed={s} event_t={traj['event_t']} alarms={diag_summary}")

    # Persist per-trajectory CSV
    rows = []
    for r in per_traj_results:
        for diag, dval in r["diags"].items():
            rows.append({
                "substrate": r["substrate"],
                "sweep_value": r["sweep_value"],
                "seed": r["seed"],
                "diag": diag,
                "alarm_t": dval["alarm_t"],
                "event_t": r["event_t"],
                "lead_t": dval["lead_t"],
                "abm_kind": r["abm_kind"],
            })
    import csv
    with open(out_dir / "per_trajectory.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    # Summary tables
    sc = float(cfg.get("report", {}).get("supercritical_cutoff", 1.5))
    summary = aggregate_lead_times(per_traj_results, supercrit_cutoff=sc)
    delta = compute_delta(per_traj_results, supercrit_cutoff=sc)
    health = diagnostics_health(per_traj_results, supercrit_cutoff=sc)

    (out_dir / "lead_times_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    (out_dir / "delta_agent_vs_corr.json").write_text(
        json.dumps(delta, indent=2, default=str))
    (out_dir / "diagnostics_health.json").write_text(
        json.dumps(health, indent=2, default=str))

    # AUROC at horizons
    auroc: Dict[str, Any] = {}
    for sub_name in {r["substrate"] for r in per_traj_results}:
        diag_name = "geomherd_tau_sing"
        alarms = []; events = []
        for r in per_traj_results:
            if r["substrate"] != sub_name or diag_name not in r["diags"]:
                continue
            a = r["diags"][diag_name]["alarm_t"]
            e = r["event_t"]
            alarms.append(float(a) if a >= 0 else np.nan)
            events.append(float(e) if e >= 0 else np.nan)
        if not alarms:
            continue
        alarms_a = np.asarray(alarms); events_a = np.asarray(events)
        sub_auroc: Dict[str, Any] = {}
        for h in cfg["report"].get("auroc_horizons", [4, 8, 12, 16]):
            try:
                sub_auroc[f"horizon_{h}"] = auroc_ews(
                    alarms_a, events_a, horizon=int(h))
            except Exception as e:
                sub_auroc[f"horizon_{h}"] = {"error": str(e)}
        auroc[sub_name] = sub_auroc
    (out_dir / "auroc_at_horizons.json").write_text(
        json.dumps(auroc, indent=2, default=str))

    # Paired bootstrap
    paired_all: Dict[str, Any] = {}
    base_diag = cfg["report"].get("paired_bootstrap_against",
                                    "geomherd_tau_sing")
    for sub_name in {r["substrate"] for r in per_traj_results}:
        sub_paired: Dict[str, Any] = {}
        for diag in diag_cfg:
            if diag == base_diag or not diag_cfg[diag].get("enabled", False):
                continue
            base_leads = []; comp_leads = []
            for r in per_traj_results:
                if r["substrate"] != sub_name or r["sweep_value"] < sc:
                    continue
                if base_diag not in r["diags"] or diag not in r["diags"]:
                    continue
                base_leads.append(r["diags"][base_diag]["lead_t"])
                comp_leads.append(r["diags"][diag]["lead_t"])
            if len(base_leads) >= 3:
                try:
                    sub_paired[diag] = paired_bootstrap_test(
                        np.asarray(base_leads), np.asarray(comp_leads),
                        n_boot=2000)
                except Exception as e:
                    sub_paired[diag] = {"error": str(e)}
        paired_all[sub_name] = sub_paired
    (out_dir / "paired_bootstrap.json").write_text(
        json.dumps(paired_all, indent=2, default=str))

    # Seven-axis panel for `build_ablation_table.py` (lazy import avoids cycles).
    from MAGeomHerd.driver import write_extended_metrics_panel

    write_extended_metrics_panel(per_traj_results, out_dir, cfg)

    # Headline print
    print("\n[E1] HEADLINE")
    for sub, s in summary.items():
        print(f"   substrate={sub}")
        for diag, v in s.items():
            print(f"     {diag:>22s}  median lead = {v['median_lead']:>6.2f}  "
                  f"CI=[{v['ci_lower']:>6.2f}, {v['ci_upper']:>6.2f}]  "
                  f"det={v['detection_rate']:.2f}  n={v['n']}/{v['n_total']}")
    print("\n[E1] DIAGNOSTICS HEALTH (fire-rate by substrate)")
    for sub, diags in health.items():
        print(f"   substrate={sub}")
        for diag, h in diags.items():
            warn = " ⚠" if h["fire_rate"] < 0.2 else ""
            print(f"     {diag:>22s}  fire={h['fire_rate']:.2f}  "
                  f"({h['n_fired']}/{h['n_total']}){warn}")
    print("\n[E1] Δ_agent_vs_corr  (geomherd_tau_sing − srinivasan2026)")
    for sub, d in delta.items():
        if not np.isfinite(d["median_delta"]):
            print(f"   substrate={sub}: Δ NA  ({d.get('note', '')})  "
                  f"n_paired={d['n_paired']}/{d['n_eligible_supercritical']}")
        else:
            excl = "✓" if d["ci_excludes_zero"] else "✗"
            print(f"   substrate={sub}: median Δ = {d['median_delta']:+.2f}  "
                  f"CI=[{d['ci_lower']:+.2f}, {d['ci_upper']:+.2f}]  "
                  f"excludes_zero={excl}  n_paired={d['n_paired']}")

    # Go/no-go gate
    gate = cfg.get("gate", {})
    threshold = float(gate.get("threshold", 5.0))
    pass_any = any(np.isfinite(d["median_delta"])
                    and d["median_delta"] >= threshold
                    and d["ci_excludes_zero"]
                    for d in delta.values())
    print(f"\n[E1] go/no-go gate: threshold Δ ≥ {threshold} & CI excludes 0  "
          f"=> {'PASS' if pass_any else 'FAIL (Ricci-headline framing not yet supported)'}")


if __name__ == "__main__":
    main()
