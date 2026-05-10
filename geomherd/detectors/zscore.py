"""Rolling z-score / Shewhart change-point detector."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class ZScoreThreshold(AbstractDetector):
    def __init__(
        self,
        direction: str = "up",
        baseline_window: int = 200,
        k_sigma: float = 3.0,
    ):
        super().__init__(direction=direction, baseline_window=baseline_window)
        self.k_sigma = float(k_sigma)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        trace = np.asarray(trace, dtype=np.float64)
        T = trace.size
        z_t = np.full(T, np.nan, dtype=np.float64)

        if not self._fitted:
            self.fit_baseline(trace)
        if not self._fitted:
            return DetectorResult(alarm_idx=None, statistic_trace=z_t, threshold=None,
                                  note="baseline insufficient")

        mu, sd = self._mu, self._sigma
        thr = self.k_sigma * sd

        alarm_idx: int | None = None
        for t in range(self.baseline_window, T):
            x = trace[t]
            if not np.isfinite(x):
                continue
            z_t[t] = (x - mu) / sd
            if alarm_idx is not None:
                continue
            if self.direction == "up" and (x - mu) >= thr:
                alarm_idx = int(t)
            elif self.direction == "down" and (mu - x) >= thr:
                alarm_idx = int(t)
            elif self.direction == "abs" and abs(x - mu) >= thr:
                alarm_idx = int(t)
        return DetectorResult(
            alarm_idx=alarm_idx,
            statistic_trace=z_t,
            threshold=thr,
        )
