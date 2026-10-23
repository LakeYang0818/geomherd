
"""Kendall-tau slope test: fires on a slow monotone drift a CUSUM can miss."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau

from geomherd.detectors.base import AbstractDetector, DetectorResult


class KendallTauSlope(AbstractDetector):
    def __init__(self, direction: str = "up", baseline_window: int = 20,
                 tau_window: int = 30, tau_thresh: float = 0.5):
        super().__init__(baseline_window)
        self.direction = direction
        self.tau_window = int(tau_window)
        self.tau_thresh = float(tau_thresh)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        x = np.asarray(trace, dtype=float)
        stat = np.zeros(x.size)
        alarm = None
        for i in range(x.size):
            lo = i - self.tau_window + 1
            if lo < 0:
                continue
            w = x[lo:i + 1]
            if np.count_nonzero(np.isfinite(w)) < 4 or np.all(w == w[0]):
                continue
            t, _ = kendalltau(np.arange(w.size), w)
            t = 0.0 if not np.isfinite(t) else float(t)
            if self.direction == "down":
                t = -t
            stat[i] = t
            if alarm is None and i >= self.baseline_window and t > self.tau_thresh:
                alarm = i
        return DetectorResult(alarm, stat, self.tau_thresh, self.mu, self.sigma,
                              {"detector": "kendall_tau"})



