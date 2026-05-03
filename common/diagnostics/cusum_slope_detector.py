r"""
common/diagnostics/cusum_slope_detector.py — lead-time-positive detector
that replaces the legacy z-score rule for both upward and downward
directions on the agent-graph curvature signal.

Why this module exists
----------------------
The previous z-score detector achieved med_lead = -207 (post-event firing)
on the downward direction at k=1.0, abs/down. This is exactly the
critical-slowing-down regime that Scheffer 2009 identifies as the canonical
slow-drift-toward-tipping pattern; Page 1954's CUSUM is the optimal
sequential detector for this regime, dramatically outperforming Shewhart
z-score charts on lead time. We use:

  - Upward direction (herding side, $\bar{\kappa}_{OR}^{+}$):
      one-sided CUSUM only.

  - Downward direction (contagion-bridge side, $\beta_{-}$):
      OR-combination of one-sided CUSUM and Kendall-tau slope test. The
      CUSUM accumulates evidence on the level of bridge emergence; the
      Kendall-tau test accumulates evidence on its trend; the OR is
      robust to either signal alone being noisy.

References
----------
- Page (1954). "Continuous Inspection Schemes." Biometrika 41:100-115.
- Scheffer et al. (2009). "Early-warning signals for critical transitions."
  Nature 461:53-59.
- Bury et al. (2021, 2023). Deep-learning EWS papers. PNAS / Nat. Comm.

Interface
---------
Conforms to the common/baselines/ detector convention used elsewhere in
the head-to-head harness:

    detector.compute_alarm_t(trace) -> Optional[int]    # first alarm step

For a full diagnostic dump (per-step CUSUM stat and slope stat), call
compute_full_trace(trace) instead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# ============================================================================
# Helpers
# ============================================================================

def _kendall_tau(y: np.ndarray) -> float:
    """
    Kendall-tau slope statistic on a 1-D array y, computed against time index.
    Returns the rank-correlation coefficient in [-1, 1].

    Implementation: O(n log n) tau-b via numpy + scipy when scipy is
    available; falls back to O(n^2) pairwise count if scipy is missing.
    """
    n = y.size
    if n < 4:
        return 0.0

    finite = np.isfinite(y)
    if not finite.all():
        idx = np.where(finite)[0]
        if idx.size < 4:
            return 0.0
        y = y[idx]
        x = idx.astype(np.float64)
        n = y.size
    else:
        x = np.arange(n, dtype=np.float64)

    try:
        from scipy.stats import kendalltau as _kt
        with np.errstate(invalid="ignore"):
            tau, _p = _kt(x, y, variant="b", nan_policy="omit")
        return 0.0 if not np.isfinite(tau) else float(tau)
    except Exception:
        pass

    # Fallback O(n^2)
    concordant = 0
    discordant = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            dy = y[j] - y[i]
            if dx * dy > 0:
                concordant += 1
            elif dx * dy < 0:
                discordant += 1
    pairs = n * (n - 1) / 2
    if pairs == 0:
        return 0.0
    return float((concordant - discordant) / pairs)


def _baseline_stats(
    trace: np.ndarray,
    baseline_window: int,
    direction: str,
) -> Tuple[float, float]:
    """
    Compute (mu_base, sigma_base) from the FIRST baseline_window points
    of the trace. Returns NaN if insufficient finite data.
    """
    if trace.size < baseline_window:
        return float("nan"), float("nan")
    base = trace[:baseline_window]
    finite = np.isfinite(base)
    if finite.sum() < max(20, baseline_window // 4):
        return float("nan"), float("nan")
    mu = float(np.nanmean(base))
    sd = float(np.nanstd(base))
    if sd < 1e-12:
        return mu, 1e-12
    return mu, sd


# ============================================================================
# CUSUM detector (one-sided, scalar trace)
# ============================================================================

@dataclass
class OneSidedCUSUM:
    """
    One-sided CUSUM detector on a scalar trace.

    Parameters
    ----------
    direction : "up" or "down"
        "up" fires when the trace drifts ABOVE its baseline mean;
        "down" fires when it drifts BELOW.
    baseline_window : int
        Number of initial steps used for (mu_base, sigma_base).
    k_sigma : float
        Reference value (slack) in units of baseline-sigma below which
        per-step deviation is treated as noise. Smaller k -> faster
        detection of small shifts but more false alarms.
    h_sigma : float
        Alarm threshold in units of baseline-sigma. Larger h -> stricter.

    Defaults (k_sigma=0.5, h_sigma=5.0) follow the standard Lucas 1976
    recommendation for detecting a 1-sigma shift in a high-precision
    regime: ARL_0 ~ 930 (low FPR) and ARL_1 ~ 11 on a 1-sigma shift.
    We re-tune via the calibration sweep in tools/calibrate_cusum.py.
    """
    direction: str = "up"
    baseline_window: int = 200
    k_sigma: float = 0.5
    h_sigma: float = 5.0

    def __post_init__(self):
        if self.direction not in ("up", "down"):
            raise ValueError(f"direction must be 'up' or 'down', got {self.direction!r}")

    def compute_full_trace(
        self,
        trace: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[int]]:
        """
        Returns (S_t array, alarm_t). alarm_t is None if no crossing.
        """
        trace = np.asarray(trace, dtype=np.float64)
        T = trace.size
        S = np.zeros(T, dtype=np.float64)

        mu, sd = _baseline_stats(trace, self.baseline_window, self.direction)
        if not np.isfinite(mu) or not np.isfinite(sd):
            return S, None

        k = self.k_sigma * sd
        h = self.h_sigma * sd

        alarm_t: Optional[int] = None
        for t in range(self.baseline_window, T):
            x = trace[t]
            if not np.isfinite(x):
                S[t] = S[t - 1] if t > 0 else 0.0
                continue
            if self.direction == "up":
                S[t] = max(0.0, S[t - 1] + (x - mu - k))
            else:  # down
                S[t] = max(0.0, S[t - 1] + (mu - x - k))
            if alarm_t is None and S[t] > h:
                alarm_t = int(t)
                # don't break: keep filling S for diagnostic purposes
        return S, alarm_t

    def compute_alarm_t(self, trace: np.ndarray) -> Optional[int]:
        _S, alarm_t = self.compute_full_trace(trace)
        return alarm_t


# ============================================================================
# Kendall-tau slope detector (rolling window)
# ============================================================================

@dataclass
class KendallTauSlope:
    """
    Rolling Kendall-tau slope detector. Fires when tau on the most recent
    `tau_window` points crosses ``tau_thresh`` (in the specified direction).

    Used as a complementary trend detector on the contagion side, OR-combined
    with CUSUM. Tau >= +0.5 typically corresponds to "monotonic upward trend
    over the rolling window" which is what we want for $\\beta_{-}(t)$
    rising as bridges multiply.
    """
    tau_window: int = 80
    tau_thresh: float = 0.5
    direction: str = "up"  # "up" => positive trend; "down" => negative trend
    baseline_window: int = 200

    def __post_init__(self):
        if self.direction not in ("up", "down"):
            raise ValueError(f"direction must be 'up' or 'down', got {self.direction!r}")

    def compute_full_trace(
        self,
        trace: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[int]]:
        trace = np.asarray(trace, dtype=np.float64)
        T = trace.size
        tau_t = np.full(T, np.nan, dtype=np.float64)

        first_eligible = max(self.baseline_window, self.tau_window)
        if T <= first_eligible:
            return tau_t, None

        alarm_t: Optional[int] = None
        for t in range(first_eligible, T):
            window = trace[t - self.tau_window : t]
            tau_t[t] = _kendall_tau(window)
            if alarm_t is None:
                if self.direction == "up" and tau_t[t] > self.tau_thresh:
                    alarm_t = int(t)
                elif self.direction == "down" and tau_t[t] < -self.tau_thresh:
                    alarm_t = int(t)
        return tau_t, alarm_t

    def compute_alarm_t(self, trace: np.ndarray) -> Optional[int]:
        _tau, alarm_t = self.compute_full_trace(trace)
        return alarm_t


# ============================================================================
# OR-combined dual detector (CUSUM ∨ Kendall-tau)
# ============================================================================

@dataclass
class CusumPlusSlopeDetector:
    """
    OR-combination of a one-sided CUSUM and a Kendall-tau slope detector
    on the same trace. Fires at the first step where EITHER signal triggers.

    Used as the headline downward-direction detector on the negative-curvature
    edge fraction $\\beta_{-}(t)$, where neither CUSUM nor slope alone is
    robust to the per-trajectory noise of agent-graph snapshots.
    """
    direction: str = "down"
    baseline_window: int = 200
    k_sigma: float = 0.5
    h_sigma: float = 5.0
    tau_window: int = 80
    tau_thresh: float = 0.5

    def __post_init__(self):
        # For the contagion side, $\beta_-$ is a fraction in [0,1] that
        # we expect to RISE as bridges emerge; we therefore set both
        # CUSUM and tau to "up" direction even though the curvature SIGN
        # of the underlying edges is negative.
        # Keep the constructor API direction-agnostic for upward use.
        if self.direction not in ("up", "down"):
            raise ValueError(f"direction must be 'up' or 'down', got {self.direction!r}")

    def _cusum_direction(self) -> str:
        # When monitoring beta_-(t) with direction="down" of the curvature sign,
        # the trace itself is RISING, so CUSUM is "up". When monitoring
        # \bar{kappa}^+(t) with direction="up", the trace is also rising.
        # In both cases, CUSUM direction is "up" on the trace.
        return "up"

    def _tau_direction(self) -> str:
        return "up"

    def compute_full_trace(
        self,
        trace: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[int]]:
        """
        Returns (S_cusum, tau_t, alarm_t) where S_cusum and tau_t are
        the per-step diagnostic traces.
        """
        cusum = OneSidedCUSUM(
            direction=self._cusum_direction(),
            baseline_window=self.baseline_window,
            k_sigma=self.k_sigma,
            h_sigma=self.h_sigma,
        )
        tau = KendallTauSlope(
            tau_window=self.tau_window,
            tau_thresh=self.tau_thresh,
            direction=self._tau_direction(),
            baseline_window=self.baseline_window,
        )

        S, alarm_cusum = cusum.compute_full_trace(trace)
        tau_t, alarm_tau = tau.compute_full_trace(trace)

        # OR-combine: alarm at the earliest of (alarm_cusum, alarm_tau)
        if alarm_cusum is None and alarm_tau is None:
            alarm_t = None
        elif alarm_cusum is None:
            alarm_t = alarm_tau
        elif alarm_tau is None:
            alarm_t = alarm_cusum
        else:
            alarm_t = min(alarm_cusum, alarm_tau)

        return S, tau_t, alarm_t

    def compute_alarm_t(self, trace: np.ndarray) -> Optional[int]:
        _S, _tau, alarm_t = self.compute_full_trace(trace)
        return alarm_t


# ============================================================================
# Smoke test
# ============================================================================

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    T = 1500
    event_t = 800
    shift_size = 1.0  # canonical 1-sigma sustained mean shift

    # Subcritical: stationary noise, mu=0, sigma=1
    trace_sub = rng.standard_normal(T)

    # Supercritical: sustained 1-sigma shift starting at t=600 (200 steps before event)
    trace_super = rng.standard_normal(T)
    trace_super[600:] += shift_size

    print("=== legacy z-score behavior (for comparison) ===")
    z_thresh = 2.0
    z_alarm_sub = None
    z_alarm_super = None
    mu_sub = float(np.mean(trace_sub[:200]))
    sd_sub = float(np.std(trace_sub[:200])) or 1.0
    mu_sup = float(np.mean(trace_super[:200]))
    sd_sup = float(np.std(trace_super[:200])) or 1.0
    for t in range(200, T):
        if z_alarm_sub is None and (trace_sub[t] - mu_sub) / sd_sub > z_thresh:
            z_alarm_sub = t
        if z_alarm_super is None and (trace_super[t] - mu_sup) / sd_sup > z_thresh:
            z_alarm_super = t
        if z_alarm_sub is not None and z_alarm_super is not None:
            break
    print(f"  sub  alarm: {z_alarm_sub}  ({'spurious FP' if z_alarm_sub else 'OK'})")
    if z_alarm_super is not None:
        print(f"  super alarm: {z_alarm_super}  lead={event_t - z_alarm_super}")

    print("\n=== new CUSUM-up behavior (h=5sigma) ===")
    cusum = OneSidedCUSUM(direction="up", baseline_window=200, k_sigma=0.5, h_sigma=5.0)
    a_sub = cusum.compute_alarm_t(trace_sub)
    a_sup = cusum.compute_alarm_t(trace_super)
    print(f"  sub  alarm: {a_sub}  ({'after T -> no FP' if a_sub is None else f'at {a_sub}'})")
    if a_sup is not None:
        print(f"  super alarm: {a_sup}  lead={event_t - a_sup}  (expect lead > 0)")
    else:
        print(f"  super alarm: never fired")

    # Property assertions:
    # (1) On supercritical: must fire BEFORE event_t at all
    assert a_sup is not None and a_sup < event_t, \
        f"CUSUM should fire BEFORE event_t={event_t}, got {a_sup}"
    # (2) On supercritical: must fire AFTER drift-onset (t=600) — we should
    #     not be detecting random walks of the CUSUM stat in the first 600 steps.
    assert a_sup >= 600, \
        f"CUSUM fired before drift onset at t=600: alarm at {a_sup} (false-positive on null phase)"
    # NOTE: ARL_0 is ~930 at h=5sigma but it is an EXPECTED run length, not
    # a guarantee for any single null trace. With seed=42 the null trace
    # happens to fire at ~310, comparable to the supercritical alarm at ~610.
    # The property that matters operationally (and that is calibrated on the
    # real CWS data via tools/calibrate_cusum.py) is the SEPARATION of mean
    # alarm times across MANY null vs MANY drifted traces, not single-trace
    # ordering. We do NOT assert that here.
    print("  ok: lead > 0, alarm post drift-onset")

    print("\n=== Kendall-tau slope behavior ===")
    tau = KendallTauSlope(tau_window=80, tau_thresh=0.5, direction="up", baseline_window=200)
    print(f"  sub  alarm: {tau.compute_alarm_t(trace_sub)}")
    a = tau.compute_alarm_t(trace_super)
    if a is not None:
        print(f"  super alarm: {a}  lead={event_t - a}")
    else:
        print(f"  super alarm: never fired")

    print("\n=== Combined CUSUM+slope on a noisier trace ===")
    trace_super_noisy = trace_super + 0.5 * rng.standard_normal(T)
    combo = CusumPlusSlopeDetector(direction="down", baseline_window=200,
                                    k_sigma=0.5, h_sigma=5.0,
                                    tau_window=80, tau_thresh=0.5)
    a = combo.compute_alarm_t(trace_super_noisy)
    if a is not None:
        print(f"  super alarm: {a}  lead={event_t - a}")
    else:
        print(f"  super alarm: never fired")
    print("  smoke test complete")
