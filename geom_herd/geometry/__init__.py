"""Geometry: curvature, CSAD bridge, cross-token ORC, engineered geo features."""

from geom_herd.geometry.cross_token_orc import (
    SINKHORN_REG,
    compute_orc_for_graph,
    corr_matrix_from_window,
    edge_list_from_corr,
    rolling_corr_graphs,
)
from geom_herd.geometry.csad_bridge import (
    augmented_csad_regression,
    csad_curvature_theoretical,
    granger_causality_test,
    print_bridge_report,
    validate_csad_curvature_bridge,
)
from geom_herd.geometry.curvature import (
    OllivierRicciCurvature,
    agent_graph_to_networkx,
    compute_geometric_metrics,
)
from geom_herd.geometry.curvature_features import (
    GEO_DIM,
    GEO_NAMES,
    between_within_ratio,
    compute_geo_features,
    neckpinch_indicator,
    v_effective,
)
from geom_herd.geometry.geo_pipeline import (
    HIST_BIN_EDGES,
    extract_geo_features_timeseries,
    geo_vector_from_corr,
    geo_vector_from_window,
    rolling_mean_kappa,
)

__all__ = [
    # Curvature primitive
    "OllivierRicciCurvature",
    "agent_graph_to_networkx",
    "compute_geometric_metrics",
    # CSAD bridge
    "augmented_csad_regression",
    "csad_curvature_theoretical",
    "granger_causality_test",
    "print_bridge_report",
    "validate_csad_curvature_bridge",
    # Cross-token ORC
    "SINKHORN_REG",
    "compute_orc_for_graph",
    "corr_matrix_from_window",
    "edge_list_from_corr",
    "rolling_corr_graphs",
    # Engineered features
    "GEO_DIM",
    "GEO_NAMES",
    "between_within_ratio",
    "compute_geo_features",
    "neckpinch_indicator",
    "v_effective",
    # Pipeline
    "HIST_BIN_EDGES",
    "extract_geo_features_timeseries",
    "geo_vector_from_corr",
    "geo_vector_from_window",
    "rolling_mean_kappa",
]
