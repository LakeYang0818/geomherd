
"""Rolling Shewhart z-score threshold -- the naive-detector ablation."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class ZScoreThreshold(AbstractDetector):
    def __init__(self, direction: str = "up", baseline_window: int = 20, z_thresh: float = 3.0):
        super().__init__(baseline_window)
        self.direction = direction
        self.z_thresh = float(z_thresh)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        x = np.asarray(trace, dtype=float)
        if not np.isfinite(self.mu):
            self.fit_baseline(x)
        z = (x - self.mu) / self.sigma
        if self.direction == "down":
            z = -z
        alarm = None
        for i in range(self.baseline_window, x.size):
            if np.isfinite(z[i]) and z[i] > self.z_thresh:
                alarm = i
                break
        return DetectorResult(alarm, np.nan_to_num(z), self.z_thresh, self.mu, self.sigma,
                              {"detector": "zscore"})



