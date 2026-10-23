
"""Critical slowing down (Scheffer 2009) -- the traditional early-warning control.

Fires only when *both* hallmarks appear together: lag-1 autocorrelation above
threshold AND variance inflated over baseline. Requiring both avoids the
well-known false-positive mode where a trend test on an autocorrelated but flat
indicator fires spuriously.
"""

from __future__ import annotations

import numpy as np

from geomherd.detectors.base import AbstractDetector, DetectorResult


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan")
    x = x - x.mean()
    d = float(x @ x)
    if d <= 1e-300:
        return float("nan")
    return float((x[:-1] @ x[1:]) / d)


class SchefferCSD(AbstractDetector):
    def __init__(self, baseline_window: int = 20, window: int = 30,
                 ar1_thresh: float = 0.6, var_ratio: float = 2.0):
        super().__init__(baseline_window)
        self.window = int(window)
        self.ar1_thresh = float(ar1_thresh)
        self.var_ratio = float(var_ratio)

    def detect(self, trace: np.ndarray) -> DetectorResult:
        x = np.asarray(trace, dtype=float)
        base = x[: self.baseline_window]
        base = base[np.isfinite(base)]
        base_var = float(base.var()) if base.size > 1 else 0.0
        stat = np.zeros(x.size)
        alarm = None
        for i in range(x.size):
            lo = i - self.window + 1
            if lo < 0:
                continue
            w = x[lo:i + 1]
            ar1 = lag1_autocorr(w)
            v = float(np.nanvar(w))
            stat[i] = ar1 if np.isfinite(ar1) else 0.0
            hot = (np.isfinite(ar1) and ar1 > self.ar1_thresh
                   and base_var > 0 and v > self.var_ratio * base_var)
            if alarm is None and i >= self.baseline_window and hot:
                alarm = i
        return DetectorResult(alarm, stat, self.ar1_thresh, float("nan"), float("nan"),
                              {"detector": "scheffer_csd"})



