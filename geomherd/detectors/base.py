"""Abstract base for change-point detectors."""

from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np


@dataclass
class DetectorResult:

    alarm_idx: int | None
    statistic_trace: np.ndarray | None = None
    threshold: float | None = None
    note: str | None = None


class AbstractDetector(abc.ABC):

    direction: str = "up"
    baseline_window: int = 200

    def __init__(self, direction: str = "up", baseline_window: int = 200):
        if direction not in ("up", "down", "abs"):
            raise ValueError(
                f"direction must be 'up', 'down', or 'abs'; got {direction!r}"
            )
        self.direction = direction
        self.baseline_window = int(baseline_window)
        self._mu: float = float("nan")
        self._sigma: float = float("nan")
        self._fitted = False

    def fit_baseline(self, trace: np.ndarray) -> None:
        trace = np.asarray(trace, dtype=np.float64)
        if trace.size < self.baseline_window:
            return
        base = trace[: self.baseline_window]
        finite = base[np.isfinite(base)]
        if finite.size < max(4, self.baseline_window // 4):
            return
        self._mu = float(finite.mean())
        sd = float(finite.std(ddof=1))
        self._sigma = max(sd, 1e-12)
        self._fitted = True

    @property
    def baseline_mu(self) -> float:
        return self._mu

    @property
    def baseline_sigma(self) -> float:
        return self._sigma

    @abc.abstractmethod
    def detect(self, trace: np.ndarray) -> DetectorResult:
        ...

    def compute_alarm_t(self, trace: np.ndarray) -> int | None:
        if not self._fitted:
            self.fit_baseline(trace)
        if not self._fitted:
            return None
        return self.detect(trace).alarm_idx
