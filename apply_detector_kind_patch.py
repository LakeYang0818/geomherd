#!/usr/bin/env python3
"""
apply_detector_kind_patch.py — wire detector_kind into diag_geomherd_kappa_bar.

In this repo the implementation lives in ``MAGeomHerd/experiments/E1_lead_time_headtohead.py``
(not ``driver.py``). YAML ``detector_kind`` ∈ {zscore, cusum, ewma, kendall_tau}.

Idempotent. Backup: ``E1_lead_time_headtohead.py.detector.bak``.

Usage:
    python apply_detector_kind_patch.py --check
    python apply_detector_kind_patch.py
    python apply_detector_kind_patch.py --revert
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[0]
TARGET = REPO_ROOT / "MAGeomHerd" / "experiments" / "E1_lead_time_headtohead.py"


NEW_FUNC = '''def diag_geomherd_kappa_bar(traj: Dict, baseline_T: int,
                             agent_graph_cfg: AgentGraphConfig,
                             snap_every: int, k_sigma: float = 3.0,
                             warmup_steps: Optional[int] = None,
                             direction: str = "up",
                             detector_kind: str = "zscore",
                             ewma_alpha: float = 0.1,
                             kendall_window: int = 50,
                             kendall_threshold: float = 0.5) -> Dict:
    """v34d ablation: dispatch κ̄_OR alarm by ``detector_kind``.

    ``detector_kind`` ∈ {"zscore", "cusum", "ewma", "kendall_tau"}.
    Default ``"zscore"`` preserves legacy production behavior.
    """
    eff_bt = (
        max(int(baseline_T), int(warmup_steps))
        if warmup_steps is not None
        else int(baseline_T)
    )
    tr = agent_graph_trajectory(traj["actions"], snap_every=snap_every,
                                 cfg=agent_graph_cfg)
    snap_times = tr["snap_times"]; kbar = tr["kappa_bar"]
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
                direction=direction, detector_kind="zscore")
        trace = np.asarray(kbar, dtype=np.float64)
        n_base = int(np.sum(base_mask))
        if n_base < 4:
            return {"alarm_t": -1, "method": "geomherd_kappa_bar",
                    "detector_kind": "cusum"}
        cusum_dir = "up" if direction != "down" else "down"
        det = OneSidedCUSUM(
            direction=cusum_dir,
            baseline_window=n_base,
            k_sigma=float(k_sigma),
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
                direction=direction, detector_kind="zscore")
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
        direction=direction, detector_kind="zscore")'''


OLD_FUNC = '''def diag_geomherd_kappa_bar(traj: Dict, baseline_T: int,
                             agent_graph_cfg: AgentGraphConfig,
                             snap_every: int, k_sigma: float = 3.0,
                             warmup_steps: Optional[int] = None,
                             direction: str = "up") -> Dict:
    eff_bt = (
        max(int(baseline_T), int(warmup_steps))
        if warmup_steps is not None
        else int(baseline_T)
    )
    tr = agent_graph_trajectory(traj["actions"], snap_every=snap_every,
                                 cfg=agent_graph_cfg)
    snap_times = tr["snap_times"]; kbar = tr["kappa_bar"]
    base_mask = snap_times < eff_bt
    base_vals = kbar[base_mask]
    base_vals = base_vals[np.isfinite(base_vals)]
    if len(base_vals) < 4:
        return {"alarm_t": -1, "method": "geomherd_kappa_bar"}
    mu = float(base_vals.mean())
    sigma = float(base_vals.std(ddof=1) + 1e-12)
    direction = str(direction or "up").lower().strip()
    thr_hi = mu + k_sigma * sigma
    thr_lo = mu - k_sigma * sigma

    def _fires(v: float) -> bool:
        if not np.isfinite(v):
            return False
        if direction == "down":
            return bool(v <= thr_lo)
        if direction == "abs":
            return bool(abs(v - mu) >= k_sigma * sigma)
        # "up" and any unknown → upper-tail (legacy default)
        return bool(v >= thr_hi)

    threshold = float(thr_hi if direction != "down" else thr_lo)
    for i, t_snap in enumerate(snap_times):
        if t_snap < eff_bt:
            continue
        v = float(kbar[i])
        if _fires(v):
            return {"alarm_t": int(t_snap), "threshold": threshold,
                    "method": "geomherd_kappa_bar"}
    return {"alarm_t": -1, "threshold": threshold,
            "method": "geomherd_kappa_bar"}'''


OLD_DISPATCH = '''    "geomherd_kappa_bar": lambda traj, b, c, s: diag_geomherd_kappa_bar(
        traj, b, normalize_agent_graph_cfg(c.get("agent_graph_cfg")), s,
        k_sigma=float(c.get("k_sigma", 3.0)),
        warmup_steps=c.get("warmup_steps"),
        direction=str(c.get("direction", "up"))),'''

NEW_DISPATCH = '''    "geomherd_kappa_bar": lambda traj, b, c, s: diag_geomherd_kappa_bar(
        traj, b, normalize_agent_graph_cfg(c.get("agent_graph_cfg")), s,
        k_sigma=float(c.get("k_sigma", 3.0)),
        warmup_steps=c.get("warmup_steps"),
        direction=str(c.get("direction", "up")),
        detector_kind=str(c.get("detector_kind", "zscore")),
        ewma_alpha=float(c.get("ewma_alpha", 0.1)),
        kendall_window=int(c.get("kendall_window", 50)),
        kendall_threshold=float(c.get("kendall_threshold", 0.5)),
    ),'''

PATCHES = [
    ("diag_geomherd_kappa_bar with detector_kind dispatch", OLD_FUNC, NEW_FUNC),
    ("DIAG_DISPATCH forwards detector_kind kwargs", OLD_DISPATCH, NEW_DISPATCH),
]


def apply_one(text: str, label: str, old: str, new: str):
    if new in text and old not in text:
        return text, "already"
    if old not in text:
        return text, "missing"
    return text.replace(old, new, 1), "applied"


def revert_one(text: str, label: str, old: str, new: str):
    if old in text and new not in text:
        return text, "already"
    if new not in text:
        return text, "missing"
    return text.replace(new, old, 1), "reverted"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--target", type=Path, default=TARGET)
    args = ap.parse_args()

    if not args.target.exists():
        print(f"ERROR: {args.target} not found", file=sys.stderr)
        return 2

    text = args.target.read_text()
    op = revert_one if args.revert else apply_one
    new_text = text
    statuses = []
    for label, old, new in PATCHES:
        new_text, status = op(new_text, label, old, new)
        statuses.append((label, status))

    print(f"  patch target: {args.target}")
    print(f"  mode        : {'revert' if args.revert else ('check' if args.check else 'apply')}")
    for label, status in statuses:
        marker = {"applied": "✓", "reverted": "✓", "already": "·",
                  "missing": "✗"}[status]
        print(f"  {marker} [{status:>8}] {label}")

    if any(s == "missing" for _, s in statuses):
        print("\nFAIL: at least one chunk did not match.", file=sys.stderr)
        return 1

    if args.check:
        return 0
    if new_text == text:
        print("\nNo changes (already patched).")
        return 0

    backup = args.target.with_suffix(args.target.suffix + ".detector.bak")
    if not backup.exists():
        backup.write_text(text)
        print(f"  backup      : {backup}")
    args.target.write_text(new_text)
    print(f"  WROTE       : {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
