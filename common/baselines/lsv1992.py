"""
common/baselines/lsv1992.py — Lakonishok-Shleifer-Vishny herding statistic.

Reference
----------
Lakonishok, Shleifer, Vishny (1992). "The impact of institutional trading
on stock prices." JFE 32(1):23-43.

The classical LSV statistic is computed on stock-quarter panels:

    H_{i,t} = | p_{i,t} - p̄_t | - AF_{i,t}

where:
    p_{i,t}  = number of buyers in stock i, period t
              divided by number of active traders in stock i, period t
    p̄_t     = average buy fraction across all stocks in period t
    AF_{i,t} = E[ |p_{i,t} - p̄_t|  |  no-herd null]

The adjustment factor AF removes the random-overlap component that exists
even under independent decisions. We use the standard binomial-null
approximation AF_{i,t} ≈ √( p̄_t (1 - p̄_t) / n_{i,t} ).

High-frequency adaptation
--------------------------
LSV is naturally a quarterly statistic on 13F-style fund flows, but the
GeomHerd substrates produce per-step agent action streams. We therefore
compute LSV on a sliding window of T_w simulator steps:

  - In each window ending at t, each agent emits a net-buy / net-sell
    classification per asset (sign of cumulative net trades in the window).
  - p_{i,t} = fraction of agents net-buying asset i in window ending at t.
  - p̄_t = average of p_{i,t} across assets.
  - H_{i,t} = | p_{i,t} - p̄_t | - AF_{i,t}.
  - LSV(t) = mean of H_{i,t} across assets, then a rolling-window z-score
    against a pre-stress baseline gives the alarm signal.

Detector interface
-------------------
Conforms to the same lightweight interface used by other baselines in
common/baselines/ — exposes `compute_alarm_t(actions, prices, ...)` that
returns the first simulator step at which the LSV z-score crosses the
calibrated threshold, or None if no alarm fires.

We do NOT couple this module to a specific simulator data structure; the
adapter is responsible for handing us either:
    actions: (T, N, n_a) ternary array of {-1, 0, +1}  (sell / hold / buy)
        OR
    trades:  (T, N, n_a) signed trade volume

Usage
------

    from common.baselines.lsv1992 import LSVDetector

    det = LSVDetector(window=100, baseline_window=200, k_sigma=2.0)
    alarm_t = det.compute_alarm_t(actions=actions)   # actions ∈ {-1, 0, +1}
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# ----------------------------------------------------------------------------
# LSV core math
# ----------------------------------------------------------------------------

def _net_buy_classification(actions: np.ndarray) -> np.ndarray:
    """
    Convert raw action stream to per-window net-buy classification.

    Args:
        actions: array of shape (T, N, n_a) with values in {-1, 0, +1}
                 (or arbitrary signed values, sign() is applied).

    Returns:
        Same shape; entries in {-1, 0, +1} indicating the sign of the
        cumulative trade in this window.
    """
    return np.sign(actions).astype(np.int8)


def lsv_statistic_per_window(
    actions_window: np.ndarray,
) -> np.ndarray:
    """
    Compute the LSV statistic vector over assets for a single window.

    Args:
        actions_window: (T_w, N, n_a) ternary action stream.

    Returns:
        H: (n_a,) array of per-asset LSV statistics for the window.
    """
    if actions_window.ndim != 3:
        raise ValueError(
            f"expected (T_w, N, n_a), got shape {actions_window.shape}"
        )

    sign_arr = _net_buy_classification(actions_window)
    cumulative = sign_arr.sum(axis=0)  # (N, n_a) — net agent direction over window

    # Per (agent, asset) buy/sell label: +1 if agent net-bought this asset
    # in this window, -1 if net-sold, 0 if no trade.
    buy_label = (cumulative > 0).astype(np.float64)  # (N, n_a)
    active_label = (cumulative != 0).astype(np.float64)  # (N, n_a)

    n_active_per_asset = active_label.sum(axis=0)  # (n_a,)
    n_buyers_per_asset = buy_label.sum(axis=0)  # (n_a,)

    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(
            n_active_per_asset > 0,
            n_buyers_per_asset / n_active_per_asset,
            np.nan,
        )

    valid = np.isfinite(p)
    if not valid.any():
        return np.full(actions_window.shape[2], np.nan, dtype=np.float64)

    p_bar = float(np.nanmean(p))

    # AF_i ≈ √( p̄ (1 - p̄) / n_i ) -- binomial-null SD
    with np.errstate(divide="ignore", invalid="ignore"):
        af = np.where(
            n_active_per_asset > 0,
            np.sqrt(np.clip(p_bar * (1.0 - p_bar), 0.0, None) / n_active_per_asset),
            np.nan,
        )

    h = np.abs(p - p_bar) - af  # (n_a,)
    return h


def lsv_trace(
    actions: np.ndarray,
    window: int = 100,
    stride: int = 1,
) -> np.ndarray:
    """
    Compute the per-step LSV trace LSV(t) = mean over assets of H_{i,t}.

    Args:
        actions: (T, N, n_a) ternary action stream
        window: T_w window length in simulator steps
        stride: Step between consecutive windows. stride=1 gives a
                T-length trace (with NaN before window matures).

    Returns:
        lsv_t: (T,) trace; entries before t=window are NaN.
    """
    T = actions.shape[0]
    out = np.full(T, np.nan, dtype=np.float64)
    if T < window:
        return out

    for t in range(window, T + 1, stride):
        win = actions[t - window : t]
        h = lsv_statistic_per_window(win)
        out[t - 1] = float(np.nanmean(h))

    if stride > 1:
        # Forward-fill so the trace is dense for downstream alarm computation.
        last_val = np.nan
        for i in range(T):
            if np.isnan(out[i]):
                out[i] = last_val
            else:
                last_val = out[i]

    return out


# ----------------------------------------------------------------------------
# Detector interface
# ----------------------------------------------------------------------------

@dataclass
class LSVDetector:
    """
    LSV-based alarm detector. Computes the LSV trace and fires when the
    z-score against a rolling pre-stress baseline crosses k_sigma.

    Attributes:
        window: T_w window length for the LSV statistic (default 100 steps).
        baseline_window: rolling baseline length for the z-score (default 200).
        k_sigma: number of baseline-σ above baseline-μ for alarm (default 2.0).
        direction: "up" (high LSV = herding), "down", or "abs".
    """
    window: int = 100
    baseline_window: int = 200
    k_sigma: float = 2.0
    direction: str = "up"

    def compute_trace(self, actions: np.ndarray) -> np.ndarray:
        """Return the LSV(t) trace."""
        return lsv_trace(actions, window=self.window)

    def compute_alarm_t(
        self,
        actions: np.ndarray,
    ) -> Optional[int]:
        """
        Return the first simulator step at which LSV(t) crosses the
        calibrated threshold, or None.
        """
        trace = self.compute_trace(actions)

        # Build rolling baseline (μ, σ) from a left-window
        T = trace.size
        bw = self.baseline_window

        # Defensive: need at least one full baseline window past the
        # LSV maturation point.
        first_eligible = self.window + bw
        if T <= first_eligible:
            return None

        for t in range(first_eligible, T):
            base_lo = max(self.window, t - bw)
            base = trace[base_lo:t]
            if base.size < bw // 2 or not np.isfinite(base).any():
                continue
            mu = float(np.nanmean(base))
            sd = float(np.nanstd(base))
            if sd < 1e-12:
                continue
            x = trace[t]
            if not np.isfinite(x):
                continue
            z = (x - mu) / sd
            crossed = (
                (self.direction == "up" and z >= self.k_sigma)
                or (self.direction == "down" and z <= -self.k_sigma)
                or (self.direction == "abs" and abs(z) >= self.k_sigma)
            )
            if crossed:
                return int(t)
        return None


# ----------------------------------------------------------------------------
# Smoke test (run directly)
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    T, N, n_a = 1500, 64, 4

    # Subcritical: independent ternary actions, p ≈ 0.33 per category.
    a_sub = rng.choice([-1, 0, 1], size=(T, N, n_a), p=[0.33, 0.34, 0.33])

    # Supercritical: independent until t=800, then 80% buy on asset 0.
    a_super = rng.choice([-1, 0, 1], size=(T, N, n_a), p=[0.33, 0.34, 0.33])
    herd_mask = rng.random((T - 800, N)) < 0.8
    a_super[800:, :, 0] = np.where(herd_mask, 1, a_super[800:, :, 0])

    det = LSVDetector(window=100, baseline_window=200, k_sigma=2.0, direction="up")

    sub_alarm = det.compute_alarm_t(a_sub)
    super_alarm = det.compute_alarm_t(a_super)

    print(f"subcritical alarm_t:   {sub_alarm}")
    print(f"supercritical alarm_t: {super_alarm}  (event at t=800)")
    if super_alarm is not None and super_alarm < 800:
        print(f"  lead time: {800 - super_alarm} steps (early warning)")
    elif super_alarm is not None:
        print(f"  alarm fires AFTER event by {super_alarm - 800} steps")

    # Spot-check the trace at known windows
    trace = det.compute_trace(a_super)
    pre_med = float(np.nanmedian(trace[400:600]))
    post_med = float(np.nanmedian(trace[1000:1400]))
    print(f"\nLSV trace medians: pre-event {pre_med:.4f}, post-event {post_med:.4f}")
    print("(LSV should rise after the event onset if the herding produced "
          "directional trade overlap.)")
