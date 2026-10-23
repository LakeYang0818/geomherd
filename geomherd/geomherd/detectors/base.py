
"""Sequential detectors.

A detector is causal: its decision at snapshot t depends only on the signal up
to t. That is what makes a measured lead an anticipation claim rather than a
coincidence claim.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np


@dataclass
class DetectorResult:
    alarm_idx: int | None
    statistic_trace: np.ndarray
    threshold: float = float("nan")
    baseline_mean: float = float("nan")
    baseline_sigma: float = float("nan")
    meta: dict = field(default_factory=dict)

    @property
    def fired(self) -> bool:
        return self.alarm_idx is not None


class AbstractDetector(abc.ABC):
    def __init__(self, baseline_window: int = 20):
        self.baseline_window = int(baseline_window)
        self.mu = float("nan")
        self.sigma = float("nan")

    def fit_baseline(self, trace: np.ndarray) -> "AbstractDetector":
        x = np.asarray(trace, dtype=float)
        b = x[: self.baseline_window]
        b = b[np.isfinite(b)]
        if b.size < 2:
            self.mu, self.sigma = 0.0, 1.0
            return self
        self.mu = float(b.mean())
        s = float(b.std(ddof=1))
        scale = float(np.nanstd(x[np.isfinite(x)])) if np.any(np.isfinite(x)) else 0.0
        # A flat baseline means "no variation seen yet", not infinite sensitivity.
        if not np.isfinite(s) or s < 1e-9 * max(scale, 1e-12):
            s = scale
        self.sigma = s if s > 1e-12 else 1e-12
        return self

    @abc.abstractmethod
    def detect(self, trace: np.ndarray) -> DetectorResult: ...



