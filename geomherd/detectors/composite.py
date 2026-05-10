"""Composite detector: OR-combine multiple detector outputs."""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


class CompositeORDetector(AbstractDetector):
    def __init__(self, *detectors: AbstractDetector):
        if not detectors:
            raise ValueError("CompositeORDetector requires at least one sub-detector")
        super().__init__(direction=detectors[0].direction,
                         baseline_window=max(d.baseline_window for d in detectors))
        self.detectors = detectors

    def fit_baseline(self, trace: np.ndarray) -> None:
        super().fit_baseline(trace)
        for d in self.detectors:
            d.fit_baseline(trace)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        trace = np.asarray(trace, dtype=np.float64)
        results = [d.detect(trace) for d in self.detectors]
        alarms = [r.alarm_idx for r in results if r.alarm_idx is not None]
        first_alarm = min(alarms) if alarms else None
        statistic_traces = [r.statistic_trace for r in results
                            if r.statistic_trace is not None]
        stack = np.stack(statistic_traces, axis=0) if statistic_traces else None
        return DetectorResult(
            alarm_idx=first_alarm,
            statistic_trace=stack,
            note="OR composite",
        )
