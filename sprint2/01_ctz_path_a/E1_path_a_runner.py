"""
Path-A-aware E1 driver.

Sprint 2 Priority A. The standard E1 driver
(`MAGeomHerd/experiments/E1_lead_time_headtohead.py`) uses
`agent_graph_trajectory(action_history, ...)` to compute κ̄_OR and τ_sing
on the binary windowed-agreement edge weight. For CTZ at high herding
strength, this saturates and produces no signal.

This driver:

  1. Loads the v35_ctz_path_a config.
  2. For each (sweep, seed) trajectory:
       (a) instantiates a ChenAsymmetricABM,
       (b) wraps it with `wrap_chen_to_record_multi_asset` so the per-step
           multi-asset action vector is captured,
       (c) steps the trajectory T times,
       (d) constructs the Path-A trajectory using the captured tensor, and
       (e) runs τ_sing / κ̄_OR detection on the Path-A trajectory.
  3. Reuses the standard E1 baselines (srinivasan2026, sandhu2016, gong2023,
     csad_simple, tessera2026) on the same trajectory's price stream so that
     the head-to-head Δ statistic is computed on identical seeds.
  4. Writes per-trajectory results, paired-bootstrap Δ, and a `summary.json`
     to `output_dir`.

The standard E1 statistical post-processing (paired bootstrap, BCa CI,
detection rate) is reused verbatim — only the Path-A graph construction
changes.

Usage
-----
    python -m sprint2.01_ctz_path_a.E1_path_a_runner \
        --config sprint2/01_ctz_path_a/E1_headtohead_v35_ctz_path_a.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from agent_graph_path_a import (  # noqa: E402
    PathAAgentGraphConfig,
    extract_ctz_multi_asset_actions,
    extract_cws_spin_history,
    tau_sing_path_a,
    wrap_chen_to_record_multi_asset,
)
from common.abm.chen2013 import ChenABMParams, ChenAsymmetricABM  # noqa: E402
from common.abm.cividino_sornette import OnVectorABM, OnVectorABMParams  # noqa: E402
from common.baselines import (  # noqa: E402
    Gong2023Config, gong2023_alarm,
    Sandhu2016Config, sandhu2016_alarm,
    Srinivasan2026Config, srinivasan2026_alarm,
    Tessera2026Config, tessera2026_alarm,
)
from common.geometry.correlation_graph import CorrelationGraphConfig  # noqa: E402
from common.geometry.pinch_points import PinchConfig  # noqa: E402
from common.utils import (  # noqa: E402
    cluster_bootstrap_lead,
    csad_measure,
    paired_bootstrap_test,
)


# =============================================================================
# Single-trajectory worker
# =============================================================================


def _build_ctz(
    sweep_value: float,
    seed: int,
    params_template: dict,
    ramp_cfg: dict,
) -> Tuple[ChenAsymmetricABM, dict]:
    """Build CTZ with baseline → supercritical ramp on ``max_group_size``.

    Without ramp, ``max_group_size = base_cap * sweep_value`` is pinned at
    construction, leaving no pre-herding baseline window. With ramp (default),
    construction uses a baseline cap and the trajectory loop mutates
    ``model.params.max_group_size`` each step via ``cap_fn(t)``, analogous to
    ``kappa_fn`` for CWS.
    """
    p = dict(params_template)
    base_cap = int(p.get("max_group_size", 50))
    target_cap = max(5, int(round(base_cap * float(sweep_value))))

    ctz_ramp = (ramp_cfg or {}).get("ctz", {}) or {}
    ramp_enabled = bool(ctz_ramp.get("enabled", True))
    pre_mult = float(ctz_ramp.get("pre_baseline_multiplier", 0.6))
    transition_steps = int(ctz_ramp.get("transition_steps", 0))
    baseline_cap = max(5, int(round(base_cap * pre_mult)))
    baseline_T = int(ramp_cfg["baseline_T"]) if ramp_cfg else 0

    if ramp_enabled:
        p["max_group_size"] = baseline_cap
    else:
        p["max_group_size"] = target_cap

    p["seed"] = seed
    cp = ChenABMParams(**p)
    model = ChenAsymmetricABM(cp)
    wrap_chen_to_record_multi_asset(model)

    if ramp_enabled and transition_steps <= 0:

        def cap_fn(t: int) -> int:
            return baseline_cap if t < baseline_T else target_cap

    elif ramp_enabled and transition_steps > 0:

        def cap_fn(t: int) -> int:
            if t < baseline_T:
                return baseline_cap
            if t >= baseline_T + transition_steps:
                return target_cap
            frac = (t - baseline_T) / transition_steps
            return max(5, int(round(baseline_cap + frac * (target_cap - baseline_cap))))

    else:

        def cap_fn(t: int) -> int:
            return target_cap

    return model, {
        "T": cp.T,
        "n_assets": cp.n_assets,
        "abm_kind": "ctz",
        "cap_fn": cap_fn,
        "ctz_baseline_cap": baseline_cap,
        "ctz_target_cap": target_cap,
    }


def _build_cws(sweep_value: float, seed: int, params_template: dict, ramp_cfg: dict) -> Tuple[OnVectorABM, dict]:
    p = OnVectorABMParams(**{**params_template, "seed": seed})
    n_assets = p.n_assets
    kappa_c = float(n_assets)
    s_base = float(ramp_cfg["s_base"])
    s_post = float(ramp_cfg["s_post"]) * float(sweep_value) / 1.3

    def kappa_fn(t: int) -> float:
        if t < ramp_cfg["baseline_T"]:
            return s_base * kappa_c
        frac = min(1.0, (t - ramp_cfg["baseline_T"]) / max(p.T - ramp_cfg["baseline_T"], 1))
        return (s_base + (s_post - s_base) * frac) * kappa_c

    model = OnVectorABM(p)
    return model, {"T": p.T, "n_assets": n_assets, "kappa_fn": kappa_fn, "abm_kind": "cws"}


def _detect_event_t(returns: np.ndarray, baseline_T: int, k_sigma: float, event_window: int) -> int:
    """Rolling-mean event onset, mirrors the E1 driver's detector."""
    rm = returns.mean(axis=1) if returns.ndim > 1 else returns
    base = rm[:baseline_T][np.isfinite(rm[:baseline_T])]
    if len(base) < 4:
        return -1
    sigma = float(np.std(base) + 1e-12)
    threshold = k_sigma * sigma
    abs_rm = np.abs(rm)
    if len(abs_rm) < baseline_T + event_window:
        return -1
    cs = np.cumsum(abs_rm, dtype=float)
    rolling = np.empty_like(abs_rm)
    rolling[:event_window] = np.nan
    rolling[event_window:] = (cs[event_window:] - cs[:-event_window]) / event_window
    for t in range(baseline_T, len(rolling)):
        if np.isfinite(rolling[t]) and rolling[t] > threshold:
            return int(t)
    return -1


def _run_one_trajectory(args: dict) -> dict:
    """Worker for one (sweep, seed) trajectory.

    All non-pickleable objects are constructed inside the worker.
    """
    cfg = args["cfg"]
    sweep_value = float(args["sweep_value"])
    seed = int(args["seed"])

    sub_name = args["substrate_name"]
    sub_cfg = cfg["substrates"][sub_name]
    if sub_name == "ctz":
        model, info = _build_ctz(
            sweep_value, seed, sub_cfg["params"], cfg.get("ramp", {})
        )
    elif sub_name == "cws":
        model, info = _build_cws(sweep_value, seed, sub_cfg["params"], cfg["ramp"])
    else:
        raise ValueError(f"unsupported substrate for Path-A E1: {sub_name}")

    T = info["T"]
    for t in range(T):
        if info["abm_kind"] == "cws" and info.get("kappa_fn") is not None:
            model.kappa_t = float(info["kappa_fn"](t))
        if info["abm_kind"] == "ctz" and info.get("cap_fn") is not None:
            model.params.max_group_size = int(info["cap_fn"](t))
        model._step_timestep(t)

    prices = np.asarray(model.price_history)[:T]                  # (T, n_assets)
    returns = np.asarray(model.return_history)[:T]                # (T, n_assets)

    baseline_T = int(cfg["ramp"]["baseline_T"])
    event_t = _detect_event_t(
        returns,
        baseline_T=baseline_T,
        k_sigma=float(cfg["ramp"]["k_sigma_event"]),
        event_window=int(cfg["ramp"].get("event_window", 10)),
    )

    # ---- Path A geomherd_kappa_bar / geomherd_tau_sing -------------------
    pinch_cfg = PinchConfig()
    snap_every = int(cfg.get("snap_every", 50))
    diag_cfg = cfg["diagnostics"]
    path_a_block = diag_cfg["geomherd_kappa_bar"]["path_a"]
    pa_cfg = PathAAgentGraphConfig(
        substrate=path_a_block.get("substrate", info["abm_kind"]),
        window=int(path_a_block.get("window", 100)),
        sparsification=str(path_a_block.get("sparsification", "knn")),
        knn_k=int(path_a_block.get("knn_k", 10)),
        threshold=float(path_a_block.get("threshold", 0.5)),
    )

    if info["abm_kind"] == "ctz":
        state_stream = extract_ctz_multi_asset_actions(model)         # (T, N, n_assets) int8
    else:
        state_stream = extract_cws_spin_history(model)                # (T, N, n_assets) float

    pa_res = tau_sing_path_a(
        state_stream,
        baseline_T=baseline_T,
        snap_every=snap_every,
        cfg=pa_cfg,
        pinch_cfg=pinch_cfg,
    )
    kappa_p_arr = np.asarray(pa_res["traj"]["kappa_p"], dtype=float)
    snap_t_arr = np.asarray(pa_res["traj"]["snap_times"], dtype=int)

    # Apply κ̄⁺ (or κ̄ fallback) k_sigma threshold on the curvature trajectory,
    # mirroring the CWS E1 driver's detector on a flow-step-relative z-score.
    #
    # Headline scalar is κ̄⁺ (mean curvature over positive-curvature edges)
    # per DATA_SHEET §2.10, which migrated CWS from kappa_bar to
    # kappa_pos_mean on 2026-05-04 and lifted recall from 0.046 → 0.458.
    # CTZ Path A inherits the same migration via the next two lines:
    # the κ̄⁺ scalar comes from the Path-A trajectory builder if present,
    # falling back to the global mean for caches generated before this patch.
    _traj = pa_res["traj"]
    _scalar_key = "kappa_pos_mean" if "kappa_pos_mean" in _traj else "kappa_bar"
    kb_arr = np.asarray(_traj[_scalar_key], dtype=float)
    baseline_mask = snap_t_arr < baseline_T
    kb_baseline = kb_arr[baseline_mask][np.isfinite(kb_arr[baseline_mask])]
    kappa_bar_alarm_t = -1
    if len(kb_baseline) >= 3:
        mu = float(kb_baseline.mean())
        sd = float(kb_baseline.std() + 1e-9)
        thr = mu + float(diag_cfg["geomherd_kappa_bar"]["k_sigma"]) * sd
        for i in range(len(snap_t_arr)):
            if snap_t_arr[i] < baseline_T:
                continue
            if np.isfinite(kb_arr[i]) and kb_arr[i] > thr:
                kappa_bar_alarm_t = int(snap_t_arr[i])
                break

    tau_sing_alarm_t = int(pa_res["alarm_t"])

    # ---- Correlation-graph baselines (identical to E1) -------------------
    cg = CorrelationGraphConfig(**diag_cfg["srinivasan2026"]["corr_cfg"])
    sri_res = srinivasan2026_alarm(prices, baseline_T,
                                   Srinivasan2026Config(corr_cfg=cg, snap_every=snap_every,
                                                        pinch_cfg=pinch_cfg))
    san_res = sandhu2016_alarm(
        prices, baseline_T,
        Sandhu2016Config(
            corr_cfg=CorrelationGraphConfig(**diag_cfg["sandhu2016"]["corr_cfg"]),
            k_sigma=float(diag_cfg["sandhu2016"]["k_sigma"]),
            direction=diag_cfg["sandhu2016"]["direction"],
            snap_every=snap_every,
        ),
    )
    gong_res = gong2023_alarm(
        prices, baseline_T,
        Gong2023Config(
            corr_cfg=CorrelationGraphConfig(**diag_cfg["gong2023"]["corr_cfg"]),
            k_sigma=float(diag_cfg["gong2023"]["k_sigma"]),
            snap_every=snap_every,
        ),
    )

    # ---- CSAD-simple ------------------------------------------------------
    csad_t_series = np.array([
        float(np.mean(np.abs(returns[:t + 1] - returns[:t + 1].mean(axis=1, keepdims=True))))
        if t > 0 else float("nan")
        for t in range(T)
    ])
    csad_warmup = int(diag_cfg["csad_simple"].get("warmup_steps", 200))
    csad_base = csad_t_series[csad_warmup:baseline_T]
    csad_base = csad_base[np.isfinite(csad_base)]
    csad_alarm_t = -1
    if len(csad_base) >= 8:
        mu = float(csad_base.mean())
        sd = float(csad_base.std() + 1e-9)
        thr = mu + float(diag_cfg["csad_simple"]["k_sigma"]) * sd
        for t in range(baseline_T, T):
            if np.isfinite(csad_t_series[t]) and csad_t_series[t] > thr:
                csad_alarm_t = int(t)
                break

    return {
        "substrate": sub_name,
        "sweep_value": sweep_value,
        "seed": seed,
        "event_t": int(event_t),
        "alarms": {
            "geomherd_kappa_bar": int(kappa_bar_alarm_t),
            "geomherd_tau_sing": int(tau_sing_alarm_t),
            "srinivasan2026": int(sri_res["alarm_t"]),
            "sandhu2016": int(san_res["alarm_t"]),
            "gong2023": int(gong_res["alarm_t"]),
            "csad_simple": int(csad_alarm_t),
        },
        "supercritical": bool(sweep_value >= float(
            cfg.get("report", {}).get("supercritical_cutoff", 1.0)
        )),
    }


# =============================================================================
# Aggregator
# =============================================================================


def _aggregate(rows: List[dict], cfg: dict) -> dict:
    super_rows = [r for r in rows if r["supercritical"]]
    n_super = len(super_rows)
    n_sub = len(rows) - n_super

    diags = list(rows[0]["alarms"].keys()) if rows else []
    health = {}
    for d in diags:
        super_fires = sum(
            1 for r in super_rows
            if r["alarms"][d] >= 0 and r["event_t"] >= 0 and r["alarms"][d] <= r["event_t"]
        )
        sub_fires = sum(
            1 for r in rows if not r["supercritical"]
            and r["alarms"][d] >= 0
        )
        health[d] = {
            "TPR": super_fires / max(n_super, 1),
            "FPR": sub_fires / max(n_sub, 1),
            "n_fires_super": super_fires,
            "n_super": n_super,
            "n_fires_sub": sub_fires,
            "n_sub": n_sub,
        }

    # Lead time vs event_t
    lead_per_diag = {}
    for d in diags:
        leads = []
        for r in super_rows:
            a = r["alarms"][d]
            e = r["event_t"]
            if a >= 0 and e >= 0 and a <= e:
                leads.append(e - a)
            else:
                leads.append(np.nan)
        lead_arr = np.asarray(leads, dtype=float)
        cb = cluster_bootstrap_lead(lead_arr, n_boot=int(cfg["report"]["bootstrap"]["n_boot"]))
        lead_per_diag[d] = cb

    # Paired Δ vs each baseline (κ̄_OR Path A − baseline)
    delta = {}
    base_diag = "geomherd_kappa_bar"
    for d in cfg["report"]["paired_bootstrap_baselines"]:
        paired = []
        for r in super_rows:
            a_kappa = r["alarms"][base_diag]
            a_base = r["alarms"][d]
            e = r["event_t"]
            if a_kappa >= 0 and a_base >= 0 and e >= 0 and a_kappa <= e and a_base <= e:
                paired.append((e - a_kappa) - (e - a_base))                    # = a_base - a_kappa
        paired = np.asarray(paired, dtype=float)
        if len(paired) < 3:
            delta[d] = {"n_paired": int(len(paired)), "median": float("nan"),
                        "ci_lower": float("nan"), "ci_upper": float("nan"),
                        "ci_excludes_zero": False}
            continue
        n_boot = int(cfg["report"]["bootstrap"]["n_boot"])
        ci = float(cfg["report"]["bootstrap"]["ci"])
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(paired), size=len(paired))
            boots.append(float(np.median(paired[idx])))
        boots = np.asarray(boots)
        alpha = (1 - ci) / 2
        lo, hi = float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))
        delta[d] = {
            "n_paired": int(len(paired)),
            "median": float(np.median(paired)),
            "ci_lower": lo,
            "ci_upper": hi,
            "ci_excludes_zero": bool((lo > 0) or (hi < 0)),
        }

    # ----- Gate ---------------------------------------------------------
    # Mode-aware. Default 'v34c_legacy' preserves prior behaviour exactly.
    gate_cfg = cfg.get("gate", {})
    gate_mode = str(gate_cfg.get("mode", "v34c_legacy"))
    headline_baseline = "srinivasan2026"
    fire_rate = health.get(base_diag, {}).get("TPR", 0.0)
    headline_delta = delta.get(headline_baseline, {})
    base_lead = lead_per_diag.get(base_diag, {}) or {}
    marginal_lead = base_lead.get("median_lead", float("nan"))
    marginal_lead_ci_lo = base_lead.get("ci_lower", float("nan"))
    marginal_lead_ci_hi = base_lead.get("ci_upper", float("nan"))

    gate_block: dict = {
        "mode": gate_mode,
        "fire_rate": float(fire_rate),
        "marginal_cond_median_lead": (
            float(marginal_lead) if np.isfinite(marginal_lead) else None
        ),
        "marginal_cond_lead_ci": [
            float(marginal_lead_ci_lo) if np.isfinite(marginal_lead_ci_lo) else None,
            float(marginal_lead_ci_hi) if np.isfinite(marginal_lead_ci_hi) else None,
        ],
    }

    if gate_mode == "v34c_legacy":
        fire_rate_floor = float(gate_cfg.get("fire_rate_floor", 0.0))
        delta_threshold = float(gate_cfg.get("threshold", 5))
        gate_pass_delta = (
            headline_delta.get("median", 0) >= delta_threshold
            and bool(headline_delta.get("ci_excludes_zero", False))
        )
        gate_pass_fire = bool(fire_rate >= fire_rate_floor)
        gate_block.update({
            "fire_rate_floor": fire_rate_floor,
            "fire_rate_pass": gate_pass_fire,
            "delta_pass": gate_pass_delta,
            "delta_threshold": delta_threshold,
            "verdict": "PASS" if (gate_pass_delta and gate_pass_fire) else "FAIL",
        })

    elif gate_mode == "v34d_sparse":
        marginal_lead_floor = float(gate_cfg.get("marginal_lead_floor", 0.0))
        fire_rate_floor_sparse = float(
            gate_cfg.get("fire_rate_floor_sparse",
                         gate_cfg.get("fire_rate_floor", 0.0))
        )
        gate_pass_lead = bool(
            np.isfinite(marginal_lead) and marginal_lead > marginal_lead_floor
        )
        gate_pass_fire = bool(fire_rate >= fire_rate_floor_sparse)
        gate_block.update({
            "marginal_lead_floor": marginal_lead_floor,
            "fire_rate_floor": fire_rate_floor_sparse,
            "fire_rate_pass": gate_pass_fire,
            "lead_pass": gate_pass_lead,
            "verdict": "PASS" if (gate_pass_lead and gate_pass_fire) else "FAIL",
        })

    else:
        gate_block.update({
            "verdict": "FAIL",
            "error": (
                f"unknown gate.mode={gate_mode!r}; "
                "expected 'v34c_legacy' or 'v34d_sparse'"
            ),
        })

    return {
        "n_total": len(rows),
        "n_supercritical": n_super,
        "n_subcritical": n_sub,
        "diagnostic_health": health,
        "lead_time_per_diag": lead_per_diag,
        "delta_vs_baselines": delta,
        "headline_delta": delta.get(headline_baseline, {}),
        "gate": gate_block,
    }


# =============================================================================
# Entrypoint
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--substrate", default="ctz", choices=["ctz", "cws"])
    ap.add_argument("--max-trajectories", type=int, default=None,
                    help="cap trajectories for smoke-testing")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    sweep_values = cfg["sweep"]["values"]
    n_seeds = int(cfg["sweep"]["n_seeds_per_value"])
    n_workers = int(cfg.get("parallel", {}).get("n_workers", 8))

    work: List[dict] = []
    for sv in sweep_values:
        for s in range(n_seeds):
            work.append({
                "cfg": cfg,
                "substrate_name": args.substrate,
                "sweep_value": float(sv),
                "seed": int(s),
            })
    if args.max_trajectories is not None:
        work = work[:args.max_trajectories]

    print(f"[E1 Path A] running {len(work)} trajectories on {n_workers} workers")
    t0 = time.time()
    rows: List[dict] = []
    if n_workers <= 1:
        for w in work:
            rows.append(_run_one_trajectory(w))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_one_trajectory, w) for w in work]
            for i, f in enumerate(as_completed(futs)):
                rows.append(f.result())
                if (i + 1) % 50 == 0:
                    print(f"  done {i + 1} / {len(work)}")
    elapsed = time.time() - t0
    print(f"[E1 Path A] {len(rows)} trajectories in {elapsed:.1f}s")

    # Persist per-trajectory rows
    per_traj_path = out_dir / "per_trajectory.json"
    per_traj_path.write_text(json.dumps(rows, indent=2))

    # Aggregate
    agg = _aggregate(rows, cfg)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(agg, indent=2, default=str))

    # Print verdict
    print("=" * 72)
    print(f"  CTZ Path A E1 verdict: {agg['gate']['verdict']}")
    hd = agg["headline_delta"]
    print(f"  Δ vs srinivasan2026: median={hd.get('median'):.1f} "
          f"CI=[{hd.get('ci_lower'):.1f}, {hd.get('ci_upper'):.1f}] "
          f"n_paired={hd.get('n_paired')}")
    if agg["gate"].get("mode") == "v34d_sparse":
        ml = agg["gate"].get("marginal_cond_median_lead")
        ci_ml = agg["gate"].get("marginal_cond_lead_ci") or [None, None]
        lo, hi = (ci_ml[0], ci_ml[1]) if len(ci_ml) >= 2 else (None, None)
        if ml is not None and np.isfinite(ml):
            lo_s = f"{lo:.1f}" if lo is not None and np.isfinite(lo) else str(lo)
            hi_s = f"{hi:.1f}" if hi is not None and np.isfinite(hi) else str(hi)
            print(f"  Marginal cond. median lead (κ̄_OR fires only): "
                  f"median={ml:.1f} CI=[{lo_s}, {hi_s}]")
        else:
            print("  Marginal cond. median lead (κ̄_OR fires only): —")
    g = agg["gate"]
    fr = float(g.get("fire_rate", float("nan")))
    ff = g.get("fire_rate_floor")
    if ff is not None and np.isfinite(float(ff)):
        print(f"  κ̄_OR fire rate (super): {fr:.3f} (floor {float(ff):.3f})")
    else:
        print(f"  κ̄_OR fire rate (super): {fr:.3f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
