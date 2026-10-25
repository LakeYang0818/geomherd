
from geomherd.detectors.base import AbstractDetector, DetectorResult
from geomherd.detectors.composite import CompositeOR
from geomherd.detectors.cusum import OneSidedCUSUM
from geomherd.detectors.ewma import EWMADetector
from geomherd.detectors.kendall_tau import KendallTauSlope
from geomherd.detectors.scheffer_csd import SchefferCSD, lag1_autocorr
from geomherd.detectors.zscore import ZScoreThreshold

DETECTORS = {
    "cusum": OneSidedCUSUM,
    "kendall_tau": KendallTauSlope,
    "zscore": ZScoreThreshold,
    "ewma": EWMADetector,
    "scheffer": SchefferCSD,
}


def make_detector(kind: str, **kw) -> AbstractDetector:
    if kind not in DETECTORS:
        raise ValueError(f"unknown detector {kind!r}; have {sorted(DETECTORS)}")
    return DETECTORS[kind](**kw)


__all__ = ["AbstractDetector", "DetectorResult", "CompositeOR", "OneSidedCUSUM",
           "EWMADetector", "KendallTauSlope", "SchefferCSD", "ZScoreThreshold",
           "lag1_autocorr", "DETECTORS", "make_detector"]



