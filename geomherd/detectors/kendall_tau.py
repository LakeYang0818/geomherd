"""Rolling Kendall-tau slope detector."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


def _kendall_tau(y: np.ndarray) -> float:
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
    except ImportError:
        pass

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
    pairs = n * (n - 1) // 2
    if pairs == 0:
        return 0.0
    return float((concordant - discordant) / pairs)


class KendallTauSlope(AbstractDetector):

    def __init__(
        self,
        direction: str = "up",
        baseline_window: int = 200,
        tau_window: int = 80,
        tau_thresh: float = 0.5,
    ):
        super().__init__(direction=direction, baseline_window=baseline_window)
        if direction not in ("up", "down"):
            raise ValueError(f"KendallTauSlope direction must be 'up' or 'down'; got {direction!r}")
        self.tau_window = int(tau_window)
        self.tau_thresh = float(tau_thresh)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        trace = np.asarray(trace, dtype=np.float64)
        T = trace.size
        tau_t = np.full(T, np.nan, dtype=np.float64)

        if not self._fitted:
            self.fit_baseline(trace)

        first_eligible = max(self.baseline_window, self.tau_window)
        if T <= first_eligible:
            return DetectorResult(alarm_idx=None, statistic_trace=tau_t,
                                  threshold=self.tau_thresh,
                                  note="trace shorter than required windows")

        alarm_idx: int | None = None
        for t in range(first_eligible, T):
            window = trace[t - self.tau_window : t]
            tau_t[t] = _kendall_tau(window)
            if alarm_idx is None:
                if self.direction == "up" and tau_t[t] > self.tau_thresh:
                    alarm_idx = int(t)
                elif self.direction == "down" and tau_t[t] < -self.tau_thresh:
                    alarm_idx = int(t)
        return DetectorResult(
            alarm_idx=alarm_idx,
            statistic_trace=tau_t,
            threshold=self.tau_thresh,
        )
