"""Change-point detectors operating on scalar trajectories."""

from geomherd.detectors.base import AbstractDetector, DetectorResult
from geomherd.detectors.composite import CompositeORDetector
from geomherd.detectors.cusum import OneSidedCUSUM
from geomherd.detectors.ewma import EWMADetector
from geomherd.detectors.kendall_tau import KendallTauSlope
from geomherd.detectors.zscore import ZScoreThreshold

__all__ = [
    "AbstractDetector",
    "CompositeORDetector",
    "DetectorResult",
    "EWMADetector",
    "KendallTauSlope",
    "OneSidedCUSUM",
    "ZScoreThreshold",
]
