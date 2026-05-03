"""Geometric measurement pipeline.

Modules
-------
ollivier_ricci      — ORC via POT exact LP (default) or Sinkhorn, Ricci flow, τ_sing
csad_bridge         — Proposition 1 functional bridge + augmented CCK +
                      Granger causality + wild bootstrap (D4)
curvature_features  — robust 5-dim curvature feature set (mean, q10,
                      neg_edge_fraction, neckpinch_indicator, V_eff)
"""

from common.geometry.ollivier_ricci import (
    OllivierRicciCurvature,
    RicciFlow,
    agent_graph_to_networkx,
    compute_geometric_metrics,
    compute_singularity_timing,
)
from common.geometry.csad_bridge import (
    augmented_csad_regression,
    bootstrap_null,
    granger_causality_test,
    validate_csad_curvature_bridge,
    csad_curvature_theoretical,
    print_bridge_report,
)
from common.geometry.curvature_features import (
    GEO_DIM,
    GEO_NAMES,
)
from common.geometry.pinch_points import (
    PinchConfig,
    TauSingDetector,
    detect_pinch_points,
    multi_seed_lead_times,
)

__all__ = [
    # ORC + flow
    "OllivierRicciCurvature",
    "RicciFlow",
    "agent_graph_to_networkx",
    "compute_geometric_metrics",
    "compute_singularity_timing",
    # CSAD bridge (Proposition 1)
    "augmented_csad_regression",
    "bootstrap_null",
    "granger_causality_test",
    "validate_csad_curvature_bridge",
    "csad_curvature_theoretical",
    "print_bridge_report",
    # Robust feature set
    "GEO_DIM",
    "GEO_NAMES",
    # Pinch points and τ_sing
    "PinchConfig",
    "TauSingDetector",
    "detect_pinch_points",
    "multi_seed_lead_times",
]
