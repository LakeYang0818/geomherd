"""Utility functions: stylized facts, visualization."""

from geom_herd.utils.stylized_facts import (
    compute_all_stylized_facts,
    csad_measure,
    fat_tail_exponent,
    leverage_effect,
    print_stylized_facts_report,
    return_autocorrelation,
    stylized_facts_fidelity,
    volatility_clustering,
)
from geom_herd.utils.visualization import (
    plot_comprehensive_validation,
    plot_curvature_structure_validation,
    plot_price_series,
)

__all__ = [
    # Stylized facts
    "compute_all_stylized_facts",
    "csad_measure",
    "fat_tail_exponent",
    "leverage_effect",
    "print_stylized_facts_report",
    "return_autocorrelation",
    "stylized_facts_fidelity",
    "volatility_clustering",
    # Visualization
    "plot_comprehensive_validation",
    "plot_curvature_structure_validation",
    "plot_price_series",
]
