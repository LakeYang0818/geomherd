"""
Single-trajectory κ̄_OR trace for CWS (wires into repo agent_graph).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from MAGeomHerd.experiments.E1_lead_time_headtohead import (  # noqa: E402
    build_abm_for_seed,
    detect_event_onset,
    normalize_agent_graph_cfg,
)
from common.geometry.agent_graph import agent_graph_trajectory  # noqa: E402


def run_one(cfg: dict, sweep_value: float, seed: int) -> dict:
    sub_cfg = cfg["substrates"]["cws"]
    ramp = cfg["ramp"]
    model, info = build_abm_for_seed(sub_cfg, seed, sweep_value, ramp)
    T = info["T"]
    kappa_fn = info["kappa_fn"]

    for t in range(T):
        if kappa_fn is not None:
            model.kappa_t = kappa_fn(t)
        model._step_timestep(t)

    returns = np.asarray(model.return_history)
    actions = np.asarray(model.action_history)

    event_t = detect_event_onset(
        returns,
        int(ramp["baseline_T"]),
        float(ramp["k_sigma_event"]),
        event_window=int(ramp.get("event_window", 20)),
    )

    diag_cfg = cfg["diagnostics"]["geomherd_kappa_bar"]
    graph_cfg = normalize_agent_graph_cfg(diag_cfg.get("agent_graph_cfg"))
    k_sigma = float(diag_cfg["k_sigma"])
    snap_every = int(cfg["snap_every"])
    warmup_steps = diag_cfg.get("warmup_steps")
    eff_bt = int(cfg["ramp"]["baseline_T"])
    if warmup_steps is not None:
        eff_bt = max(eff_bt, int(warmup_steps))

    tr = agent_graph_trajectory(
        actions, snap_every=snap_every, cfg=graph_cfg,
    )
    snap_times = np.asarray(tr["snap_times"])
    kappa_bar = np.asarray(tr["kappa_bar"], dtype=float)

    mu_line = []
    sig_line = []
    alarm_line = []
    for i, t_snap in enumerate(snap_times):
        mask = (snap_times < eff_bt) & (snap_times <= t_snap)
        base = kappa_bar[mask]
        base = base[np.isfinite(base)]
        if len(base) < 4:
            mu = float(np.nanmean(kappa_bar[np.isfinite(kappa_bar)]))
            sd = float(np.nanstd(kappa_bar[np.isfinite(kappa_bar)]) + 1e-12)
        else:
            mu = float(base.mean())
            sd = float(base.std(ddof=1) + 1e-12)
        mu_line.append(mu)
        sig_line.append(sd)
        alarm_line.append(mu + k_sigma * sd)

    fired_at = -1
    for i, t_snap in enumerate(snap_times):
        if t_snap < eff_bt:
            continue
        if np.isfinite(kappa_bar[i]) and kappa_bar[i] >= alarm_line[i]:
            fired_at = int(t_snap)
            break

    return {
        "times": snap_times.tolist(),
        "kappa_bar": kappa_bar.tolist(),
        "running_mean": mu_line,
        "running_sigma": sig_line,
        "alarm_line": alarm_line,
        "event_t": int(event_t),
        "fired_at": int(fired_at),
    }


def plot_trace(trace: dict, out_path: str, sweep_value: float, seed: int) -> None:
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    t = trace["times"]
    ax[0].plot(t, trace["kappa_bar"], label=r"$\bar\kappa_{OR}(t)$", color="C0")
    ax[0].plot(t, trace["alarm_line"], label=r"alarm $\mu + k\sigma$",
               color="C3", linestyle="--")
    if trace["event_t"] >= 0:
        ax[0].axvline(trace["event_t"], color="k", linestyle=":",
                      label=f"event t={trace['event_t']}")
    if trace["fired_at"] >= 0:
        ax[0].axvline(trace["fired_at"], color="C2", linestyle=":",
                      label=f"alarm t={trace['fired_at']}")
    ax[0].set_ylabel(r"$\bar\kappa_{OR}$")
    ax[0].set_title(f"CWS  sweep={sweep_value}  seed={seed}")
    ax[0].legend(loc="best")
    ax[0].grid(alpha=0.3)

    ax[1].plot(t, trace["running_sigma"], color="C1")
    ax[1].set_ylabel(r"running $\sigma$")
    ax[1].set_xlabel("simulator step")
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"→ wrote {out_path}")


def diagnose_pathology(trace: dict) -> str:
    kb = np.asarray(trace["kappa_bar"], dtype=float)
    if not np.isfinite(kb).all():
        return "PATHOLOGY (c): non-finite κ̄_OR"
    rng = float(np.nanmax(kb) - np.nanmin(kb))
    if rng < 1e-3:
        return (
            "PATHOLOGY (a): trace essentially flat. Try cosine edges + "
            "threshold sparsification."
        )
    if trace["fired_at"] < 0:
        return (
            "PATHOLOGY (b): trace moves but no alarm. Reduce k_sigma."
        )
    return f"OK: alarm at t={trace['fired_at']} (event at t={trace['event_t']})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sweep", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="kappa_bar_trace.png")
    ap.add_argument("--json", default="kappa_bar_trace.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    print(f"[diag] running CWS sweep={args.sweep} seed={args.seed}")
    trace = run_one(cfg, args.sweep, args.seed)

    Path(args.json).write_text(json.dumps(trace, indent=2))
    plot_trace(trace, args.out, args.sweep, args.seed)
    print(diagnose_pathology(trace))


if __name__ == "__main__":
    main()
