"""GeomHerd/common/baselines/lsv1992.py — Lakonishok-Shleifer-Vishny herding statistic."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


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
    cumulative = sign_arr.sum(axis=0)

    buy_label = (cumulative > 0).astype(np.float64)
    active_label = (cumulative != 0).astype(np.float64)

    n_active_per_asset = active_label.sum(axis=0)
    n_buyers_per_asset = buy_label.sum(axis=0)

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

    with np.errstate(divide="ignore", invalid="ignore"):
        af = np.where(
            n_active_per_asset > 0,
            np.sqrt(np.clip(p_bar * (1.0 - p_bar), 0.0, None) / n_active_per_asset),
            np.nan,
        )

    h = np.abs(p - p_bar) - af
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
        last_val = np.nan
        for i in range(T):
            if np.isnan(out[i]):
                out[i] = last_val
            else:
                last_val = out[i]

    return out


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

        T = trace.size
        bw = self.baseline_window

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


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    T, N, n_a = 1500, 64, 4

    a_sub = rng.choice([-1, 0, 1], size=(T, N, n_a), p=[0.33, 0.34, 0.33])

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

    trace = det.compute_trace(a_super)
    pre_med = float(np.nanmedian(trace[400:600]))
    post_med = float(np.nanmedian(trace[1000:1400]))
    print(f"\nLSV trace medians: pre-event {pre_med:.4f}, post-event {post_med:.4f}")
    print("(LSV should rise after the event onset if the herding produced "
          "directional trade overlap.)")
