
"""EWMA control chart -- detector ablation."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class EWMADetector(AbstractDetector):
    def __init__(self, direction: str = "up", baseline_window: int = 20,
                 lam: float = 0.2, l_sigma: float = 3.0):
        super().__init__(baseline_window)
        self.direction = direction
        self.lam = float(lam)
        self.l_sigma = float(l_sigma)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        x = np.asarray(trace, dtype=float)
        if not np.isfinite(self.mu):
            self.fit_baseline(x)
        z = (x - self.mu) / self.sigma
        if self.direction == "down":
            z = -z
        e = 0.0
        stat = np.zeros(x.size)
        alarm = None
        for i in range(x.size):
            zi = z[i] if np.isfinite(z[i]) else 0.0
            e = self.lam * zi + (1 - self.lam) * e
            lim = self.l_sigma * np.sqrt(self.lam / (2 - self.lam) * (1 - (1 - self.lam) ** (2 * (i + 1))))
            stat[i] = e
            if alarm is None and i >= self.baseline_window and e > lim:
                alarm = i
        return DetectorResult(alarm, stat, self.l_sigma, self.mu, self.sigma,
                              {"detector": "ewma"})



