
"""OR-combination of two detectors: fires at the earlier of the two alarms."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class CompositeOR(AbstractDetector):
    def __init__(self, a: AbstractDetector, b: AbstractDetector):
        super().__init__(a.baseline_window)
        self.a, self.b = a, b

    def fit_baseline(self, trace):
        self.a.fit_baseline(trace)
        self.b.fit_baseline(trace)
        self.mu, self.sigma = self.a.mu, self.a.sigma
        return self

    def detect(self, trace: np.ndarray) -> DetectorResult:
        ra, rb = self.a.detect(trace), self.b.detect(trace)
        idxs = [r.alarm_idx for r in (ra, rb) if r.alarm_idx is not None]
        alarm = min(idxs) if idxs else None
        return DetectorResult(alarm, ra.statistic_trace, ra.threshold, ra.baseline_mean,
                              ra.baseline_sigma,
                              {"detector": "composite_or",
                               "alarm_a": ra.alarm_idx, "alarm_b": rb.alarm_idx})



