"""
Thin facade for parallel_seed_runner and tooling: one trajectory + CSV/JSON
aggregation mirroring ``E1_lead_time_headtohead.main()`` without argparse.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from typing import Any, Dict, List

import numpy as np

from MAGeomHerd.experiments.E1_lead_time_headtohead import (
    aggregate_lead_times,
    compute_delta,
    diagnostics_health,
    paired_bootstrap_test,
    run_diagnostics_on_trajectory,
    run_one_trajectory,
)
from common.utils import auroc_ews


def run_single_trajectory(
    *,
    substrate: str,
    sweep_value: float,
    seed: int,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Match E1 job formula: RNG seed ``s * 1000 + int(sweep * 100)``."""
    sub_cfg = cfg["substrates"][substrate]
    rng_seed = int(seed) * 1000 + int(float(sweep_value) * 100)
    traj = run_one_trajectory(
        seed=rng_seed,
        sub_cfg=sub_cfg,
        sweep_value=float(sweep_value),
        ramp_cfg=cfg["ramp"],
    )
    snap_every = int(cfg.get("snap_every", 50))
    diag_results = run_diagnostics_on_trajectory(
        traj, cfg.get("diagnostics", {}), snap_every,
    )
    alarms = {k: int(v["alarm_t"]) for k, v in diag_results.items()}
    return {
        "substrate": substrate,
        "sweep_value": float(sweep_value),
        "seed": int(seed),
        "event_t": int(traj["event_t"]),
        "alarms": alarms,
        "diags": diag_results,
        "abm_kind": traj["abm_kind"],
        "ok": True,
    }


def _per_traj_rows(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in results:
        if not r.get("ok", True):
            continue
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
    return rows


def write_per_trajectory_csv(results: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    rows = _per_traj_rows(results)
    path = out_dir / "per_trajectory.csv"
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_diagnostics_health(results: List[Dict[str, Any]], out_dir: Path) -> None:
    per_traj = [
        {
            "substrate": r["substrate"],
            "sweep_value": r["sweep_value"],
            "seed": r["seed"],
            "event_t": r["event_t"],
            "diags": r["diags"],
            "abm_kind": r["abm_kind"],
        }
        for r in results
        if r.get("ok", True)
    ]
    h = diagnostics_health(per_traj)
    (out_dir / "diagnostics_health.json").write_text(
        json.dumps(h, indent=2, default=str))


def write_lead_times_summary(results: List[Dict[str, Any]], out_dir: Path,
                             cfg: Dict[str, Any]) -> None:
    per_traj = [
        {
            "substrate": r["substrate"],
            "sweep_value": r["sweep_value"],
            "seed": r["seed"],
            "event_t": r["event_t"],
            "diags": r["diags"],
            "abm_kind": r["abm_kind"],
        }
        for r in results
        if r.get("ok", True)
    ]
    sc = float(cfg.get("report", {}).get("supercritical_cutoff", 1.5))
    summary = aggregate_lead_times(per_traj, supercrit_cutoff=sc)
    (out_dir / "lead_times_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))


def write_paired_bootstrap(results: List[Dict[str, Any]], out_dir: Path,
                           cfg: Dict[str, Any]) -> None:
    per_traj = [
        {
            "substrate": r["substrate"],
            "sweep_value": r["sweep_value"],
            "seed": r["seed"],
            "event_t": r["event_t"],
            "diags": r["diags"],
            "abm_kind": r["abm_kind"],
        }
        for r in results
        if r.get("ok", True)
    ]
    diag_cfg = cfg.get("diagnostics", {})
    base_diag = cfg["report"].get("paired_bootstrap_against",
                                   "geomherd_tau_sing")
    sc = float(cfg.get("report", {}).get("supercritical_cutoff", 1.5))
    paired_all: Dict[str, Any] = {}
    for sub_name in {r["substrate"] for r in per_traj}:
        sub_paired: Dict[str, Any] = {}
        for diag in diag_cfg:
            if diag == base_diag or not diag_cfg[diag].get("enabled", False):
                continue
            base_leads: List[float] = []
            comp_leads: List[float] = []
            for r in per_traj:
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


def write_auroc_at_horizons(results: List[Dict[str, Any]], out_dir: Path,
                            cfg: Dict[str, Any]) -> None:
    per_traj = [r for r in results if r.get("ok", True)]
    auroc: Dict[str, Any] = {}
    diag_name = "geomherd_tau_sing"
    for sub_name in {r["substrate"] for r in per_traj}:
        alarms: List[float] = []
        events: List[float] = []
        for r in per_traj:
            if r["substrate"] != sub_name or diag_name not in r["diags"]:
                continue
            a = r["diags"][diag_name]["alarm_t"]
            e = r["event_t"]
            alarms.append(float(a) if a >= 0 else np.nan)
            events.append(float(e) if e >= 0 else np.nan)
        if not alarms:
            continue
        alarms_a = np.asarray(alarms)
        events_a = np.asarray(events)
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


def write_delta_agent_vs_corr(results: List[Dict[str, Any]], out_dir: Path,
                              cfg: Dict[str, Any]) -> None:
    per_traj = [
        {
            "substrate": r["substrate"],
            "sweep_value": r["sweep_value"],
            "seed": r["seed"],
            "event_t": r["event_t"],
            "diags": r["diags"],
            "abm_kind": r["abm_kind"],
        }
        for r in results
        if r.get("ok", True)
    ]
    sc = float(cfg.get("report", {}).get("supercritical_cutoff", 1.5))
    delta = compute_delta(per_traj, supercrit_cutoff=sc)
    (out_dir / "delta_agent_vs_corr.json").write_text(
        json.dumps(delta, indent=2, default=str))


def print_headline(results: List[Dict[str, Any]], cfg: Dict[str, Any]) -> None:
    per_traj = [
        {
            "substrate": r["substrate"],
            "sweep_value": r["sweep_value"],
            "seed": r["seed"],
            "event_t": r["event_t"],
            "diags": r["diags"],
            "abm_kind": r["abm_kind"],
        }
        for r in results
        if r.get("ok", True)
    ]
    sc = float(cfg.get("report", {}).get("supercritical_cutoff", 1.5))
    summary = aggregate_lead_times(per_traj, supercrit_cutoff=sc)
    delta = compute_delta(per_traj, supercrit_cutoff=sc)
    health = diagnostics_health(per_traj)
    print("\n[E1] HEADLINE (driver aggregation)")
    for sub, s in summary.items():
        print(f"   substrate={sub}")
        for diag, v in s.items():
            print(f"     {diag:>22s}  median lead = {v['median_lead']:>6.2f}  "
                  f"CI=[{v['ci_lower']:>6.2f}, {v['ci_upper']:>6.2f}]  "
                  f"det={v['detection_rate']:.2f}  n={v['n']}/{v['n_total']}")
    print("\n[E1] Δ_agent_vs_corr")
    for sub, d in delta.items():
        if not np.isfinite(d["median_delta"]):
            print(f"   substrate={sub}: Δ NA  ({d.get('note', '')})  "
                  f"n_paired={d['n_paired']}/{d['n_eligible_supercritical']}")
        else:
            excl = "✓" if d["ci_excludes_zero"] else "✗"
            print(f"   substrate={sub}: median Δ = {d['median_delta']:+.2f}  "
                  f"CI=[{d['ci_lower']:+.2f}, {d['ci_upper']:+.2f}]  "
                  f"excludes_zero={excl}  n_paired={d['n_paired']}")
    print("\n[E1] DIAGNOSTICS HEALTH")
    for sub, diags in health.items():
        print(f"   substrate={sub}")
        for diag, h in diags.items():
            warn = " ⚠" if h["fire_rate"] < 0.2 else ""
            print(f"     {diag:>22s}  fire={h['fire_rate']:.2f}  "
                  f"({h['n_fired']}/{h['n_total']}){warn}")
