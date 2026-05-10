"""Exponentially weighted moving average control chart."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class EWMADetector(AbstractDetector):
    def __init__(
        self,
        direction: str = "up",
        baseline_window: int = 200,
        k_sigma: float = 3.0,
        ewma_alpha: float = 0.1,
    ):
        super().__init__(direction=direction, baseline_window=baseline_window)
        self.k_sigma = float(k_sigma)
        if not 0.0 < ewma_alpha <= 1.0:
            raise ValueError(f"ewma_alpha must be in (0, 1]; got {ewma_alpha}")
        self.ewma_alpha = float(ewma_alpha)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        trace = np.asarray(trace, dtype=np.float64)
        T = trace.size
        ewma_trace = np.full(T, np.nan, dtype=np.float64)

        if not self._fitted:
            self.fit_baseline(trace)
        if not self._fitted:
            return DetectorResult(alarm_idx=None, statistic_trace=ewma_trace,
                                  threshold=None, note="baseline insufficient")

        mu, sd = self._mu, self._sigma
        alpha = self.ewma_alpha
        sigma_ewma = sd * np.sqrt(alpha / max(2.0 - alpha, 1e-9))
        threshold = self.k_sigma * sigma_ewma

        ewma = mu
        alarm_idx: int | None = None
        for t in range(self.baseline_window, T):
            x = trace[t]
            if not np.isfinite(x):
                ewma_trace[t] = ewma
                continue
            ewma = (1.0 - alpha) * ewma + alpha * x
            ewma_trace[t] = ewma
            if alarm_idx is not None:
                continue
            dev = ewma - mu
            if self.direction == "up" and dev >= threshold:
                alarm_idx = int(t)
            elif self.direction == "down" and -dev >= threshold:
                alarm_idx = int(t)
            elif self.direction == "abs" and abs(dev) >= threshold:
                alarm_idx = int(t)
        return DetectorResult(
            alarm_idx=alarm_idx,
            statistic_trace=ewma_trace,
            threshold=threshold,
        )
