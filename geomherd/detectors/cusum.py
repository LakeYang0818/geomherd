"""One-sided cumulative-sum (CUSUM) change-point detector."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class OneSidedCUSUM(AbstractDetector):

    def __init__(
        self,
        direction: str = "up",
        baseline_window: int = 200,
        k_sigma: float = 0.5,
        h_sigma: float = 5.0,
    ):
        super().__init__(direction=direction, baseline_window=baseline_window)
        if direction not in ("up", "down"):
            raise ValueError(f"CUSUM direction must be 'up' or 'down'; got {direction!r}")
        self.k_sigma = float(k_sigma)
        self.h_sigma = float(h_sigma)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        trace = np.asarray(trace, dtype=np.float64)
        T = trace.size
        S = np.zeros(T, dtype=np.float64)

        if not self._fitted:
            self.fit_baseline(trace)
        if not self._fitted:
            return DetectorResult(alarm_idx=None, statistic_trace=S, threshold=None,
                                  note="baseline insufficient")

        mu, sd = self._mu, self._sigma
        k = self.k_sigma * sd
        h = self.h_sigma * sd

        alarm_idx: int | None = None
        for t in range(self.baseline_window, T):
            x = trace[t]
            if not np.isfinite(x):
                S[t] = S[t - 1] if t > 0 else 0.0
                continue
            if self.direction == "up":
                S[t] = max(0.0, S[t - 1] + (x - mu - k))
            else:
                S[t] = max(0.0, S[t - 1] + (mu - x - k))
            if alarm_idx is None and S[t] > h:
                alarm_idx = int(t)
        return DetectorResult(
            alarm_idx=alarm_idx,
            statistic_trace=S,
            threshold=h,
        )
