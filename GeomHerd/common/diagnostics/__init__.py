"""GeomHerd diagnostic building blocks (CUSUM, sign-decomposed curvature, …)."""

from GeomHerd.common.diagnostics.cusum_slope_detector import (
    CusumPlusSlopeDetector,
    KendallTauSlope,
    OneSidedCUSUM,
)
from GeomHerd.common.diagnostics.curvature_sign_decomposition import (
    TwoChannelDetector,
    decompose_curvature_per_snapshot,
    decompose_curvature_trace,
)

__all__ = [
    "CusumPlusSlopeDetector",
    "KendallTauSlope",
    "OneSidedCUSUM",
    "TwoChannelDetector",
    "decompose_curvature_per_snapshot",
    "decompose_curvature_trace",
]
