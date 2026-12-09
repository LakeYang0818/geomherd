
"""One-sided CUSUM (Page 1954), the primary detector."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class OneSidedCUSUM(AbstractDetector):
    def __init__(self, direction: str = "up", baseline_window: int = 20,
                 k_sigma: float = 2.0, h_sigma: float = 4.0):
        super().__init__(baseline_window)
        if direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")
        self.direction = direction
        self.k_sigma = float(k_sigma)
        self.h_sigma = float(h_sigma)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        x = np.asarray(trace, dtype=float)
        if not np.isfinite(self.mu):
            self.fit_baseline(x)
        z = (x - self.mu) / self.sigma
        if self.direction == "down":
            z = -z
        s = 0.0
        stat = np.zeros(x.size)
        alarm = None
        for i in range(x.size):
            zi = z[i] if np.isfinite(z[i]) else 0.0
            s = max(0.0, s + zi - self.k_sigma)
            stat[i] = s
            if alarm is None and i >= self.baseline_window and s > self.h_sigma:
                alarm = i
        return DetectorResult(alarm, stat, self.h_sigma, self.mu, self.sigma,
                              {"detector": "cusum", "k_sigma": self.k_sigma,
                               "h_sigma": self.h_sigma})



