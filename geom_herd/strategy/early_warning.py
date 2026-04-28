"""
Early Warning System (Application 1)
=====================================
Combines multiple geometric/information-theoretic signals into a
unified fragility score for cascade prediction.

Signals:
  1. τ_sing — Ricci flow singularity timing (C1)
  2. V_eff — Vocabulary collapse rate (C3)
  3. dκ̄/dt — Curvature acceleration (C1)
  4. Magnetization |m| — Order parameter (O(n) model)

Fragility score: F_t = w₁·S(τ_sing) + w₂·S(V_eff) + w₃·S(dκ̄/dt) + w₄·S(|m|)
where S(·) normalizes each signal to [0,1].
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class EarlyWarningConfig:
    # Signal weights
    w_tau_sing: float = 0.30
    w_veff: float = 0.25
    w_curvature_accel: float = 0.25
    w_magnetization: float = 0.20

    # Thresholds
    tau_critical: float = 10.0  # τ_sing < this → CRITICAL
    tau_warning: float = 30.0  # τ_sing < this → WARNING
    veff_collapse_rate: float = -0.05  # dV/dt < this → WARNING
    curvature_accel_warn: float = 0.01  # dκ̄/dt > this → WARNING
    mag_critical: float = 0.5  # |m| > this → synchronized (CRITICAL)

    # Lookback for trends
    lookback: int = 20


class FragilitySignal:
    """Single signal in the early warning system."""

    def __init__(self, name: str, values: np.ndarray, danger_direction: str = "high"):
        """
        Parameters
        ----------
        name : str
        values : array of raw signal values
        danger_direction : 'high' means large values = danger, 'low' means small = danger
        """
        self.name = name
        self.values = np.asarray(values, dtype=float)
        self.danger_direction = danger_direction

    def normalize(self) -> np.ndarray:
        """Normalize to [0,1] where 1 = most dangerous."""
        v = self.values.copy()
        v = v[np.isfinite(v)]
        if len(v) < 2:
            return np.zeros_like(self.values)

        vmin, vmax = np.percentile(v, 2), np.percentile(v, 98)
        if vmax - vmin < 1e-10:
            return np.zeros_like(self.values)

        normed = np.clip((self.values - vmin) / (vmax - vmin), 0, 1)

        if self.danger_direction == "low":
            normed = 1.0 - normed  # Flip: low values = danger

        return np.where(np.isfinite(normed), normed, 0.0)


class EarlyWarningSystem:
    """
    Multi-modal early warning system for herding cascades.

    Usage:
        ews = EarlyWarningSystem()
        ews.update(t, tau_sing=15, v_eff=30.0, kappa_mean=0.2, magnetization=0.3)
        alert = ews.get_alert()
        score = ews.fragility_score()
    """

    def __init__(self, config: Optional[EarlyWarningConfig] = None):
        self.config = config or EarlyWarningConfig()
        self.history = {
            "time": [],
            "tau_sing": [],
            "v_eff": [],
            "kappa_mean": [],
            "magnetization": [],
            "fragility": [],
            "alert_level": [],
        }

    def update(
        self,
        t: int,
        tau_sing: float = None,
        v_eff: float = None,
        kappa_mean: float = None,
        magnetization: float = None,
    ):
        """Add a new observation to the early warning system."""
        self.history["time"].append(t)
        self.history["tau_sing"].append(tau_sing if tau_sing is not None else np.nan)
        self.history["v_eff"].append(v_eff if v_eff is not None else np.nan)
        self.history["kappa_mean"].append(kappa_mean if kappa_mean is not None else np.nan)
        self.history["magnetization"].append(magnetization if magnetization is not None else np.nan)

        # Compute fragility
        frag = self._compute_fragility()
        self.history["fragility"].append(frag)

        # Determine alert level
        alert = self._determine_alert(frag)
        self.history["alert_level"].append(alert)

    def _compute_fragility(self) -> float:
        """Compute composite fragility score ∈ [0,1]."""
        c = self.config
        scores = []
        weights = []

        # 1. Singularity timing
        tau = self.history["tau_sing"][-1]
        if np.isfinite(tau):
            # Low tau = danger → normalize inversely
            s_tau = max(0, 1.0 - tau / c.tau_warning)
            scores.append(s_tau)
            weights.append(c.w_tau_sing)

        # 2. V_eff (vocabulary collapse rate)
        veffs = self.history["v_eff"]
        if len(veffs) >= 2:
            recent = np.array(veffs[-min(c.lookback, len(veffs)) :])
            recent = recent[np.isfinite(recent)]
            if len(recent) >= 2:
                dv = recent[-1] - recent[0]
                # Negative dV = collapsing = danger
                s_veff = max(0, min(1, -dv / max(abs(c.veff_collapse_rate * c.lookback), 0.01)))
                scores.append(s_veff)
                weights.append(c.w_veff)

        # 3. Curvature acceleration
        kappas = self.history["kappa_mean"]
        if len(kappas) >= 3:
            recent = np.array(kappas[-min(c.lookback, len(kappas)) :])
            recent = recent[np.isfinite(recent)]
            if len(recent) >= 3:
                # Second derivative of curvature (acceleration)
                dk = np.diff(recent)
                accel = dk[-1] - dk[0] if len(dk) >= 2 else 0
                s_curv = max(0, min(1, accel / max(c.curvature_accel_warn, 0.001)))
                scores.append(s_curv)
                weights.append(c.w_curvature_accel)

        # 4. Magnetization
        mag = self.history["magnetization"][-1]
        if np.isfinite(mag):
            s_mag = min(1.0, mag / c.mag_critical)
            scores.append(s_mag)
            weights.append(c.w_magnetization)

        if not scores:
            return 0.0

        weights = np.array(weights)
        weights /= weights.sum()
        return float(np.dot(weights, scores))

    def _determine_alert(self, fragility: float) -> str:
        """Map fragility score to alert level."""
        if fragility > 0.7:
            return "CRITICAL"
        elif fragility > 0.4:
            return "WARNING"
        elif fragility > 0.2:
            return "ELEVATED"
        else:
            return "SAFE"

    def get_alert(self) -> str:
        """Get current alert level."""
        if self.history["alert_level"]:
            return self.history["alert_level"][-1]
        return "UNKNOWN"

    def fragility_score(self) -> float:
        """Get current fragility score."""
        if self.history["fragility"]:
            return self.history["fragility"][-1]
        return 0.0

    def get_timeseries(self) -> Dict[str, np.ndarray]:
        """Get all history as numpy arrays."""
        return {k: np.array(v) for k, v in self.history.items()}

    def summary(self) -> str:
        """Print current status."""
        frag = self.fragility_score()
        alert = self.get_alert()
        n = len(self.history["time"])

        lines = [
            f"Early Warning System Status (t={self.history['time'][-1] if n else '?'})",
            f"  Fragility score: {frag:.3f}",
            f"  Alert level: {alert}",
            f"  τ_sing: {self.history['tau_sing'][-1] if n else 'N/A'}",
            f"  V_eff: {self.history['v_eff'][-1]:.2f}"
            if n and np.isfinite(self.history["v_eff"][-1])
            else "  V_eff: N/A",
            f"  κ̄: {self.history['kappa_mean'][-1]:.4f}"
            if n and np.isfinite(self.history["kappa_mean"][-1])
            else "  κ̄: N/A",
            f"  |m|: {self.history['magnetization'][-1]:.3f}"
            if n and np.isfinite(self.history["magnetization"][-1])
            else "  |m|: N/A",
        ]
        return "\n".join(lines)


def backtest_early_warning(
    returns: np.ndarray,
    fragility_ts: np.ndarray,
    threshold: float = 0.5,
    cascade_threshold: float = 0.05,
    lead_time: int = 10,
) -> Dict:
    """
    Backtest early warning signals against actual cascades.

    A 'cascade' is defined as |r_t| > cascade_threshold (extreme return).
    We check if fragility > threshold predicted the cascade within lead_time steps.

    Returns precision, recall, F1, and average lead time.
    """
    T = min(len(returns), len(fragility_ts))
    r = returns[:T]
    f = fragility_ts[:T]

    # Identify cascades
    cascades = np.where(np.abs(r) > cascade_threshold)[0]

    # Identify warnings
    warnings = np.where(f > threshold)[0]

    if len(cascades) == 0:
        return {
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "n_cascades": 0,
            "n_warnings": len(warnings),
        }

    # True positives: warning within lead_time before a cascade
    tp = 0
    lead_times = []
    for c in cascades:
        # Was there a warning in [c-lead_time, c)?
        preceding_warnings = warnings[(warnings >= c - lead_time) & (warnings < c)]
        if len(preceding_warnings) > 0:
            tp += 1
            lead_times.append(c - preceding_warnings[-1])

    # False positives: warnings not followed by cascade within lead_time
    fp = 0
    for w in warnings:
        future_cascades = cascades[(cascades > w) & (cascades <= w + lead_time)]
        if len(future_cascades) == 0:
            fp += 1

    fn = len(cascades) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_cascades": len(cascades),
        "n_warnings": len(warnings),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "avg_lead_time": np.mean(lead_times) if lead_times else 0,
    }


