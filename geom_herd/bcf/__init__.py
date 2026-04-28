"""Behavioral Complexity Frontier (C4)."""

from geom_herd.bcf.complexity_frontier import (
    AgentPersona,
    compute_fidelity,
    fit_bcf_scaling_law,
    get_dimensions_at_k,
    run_bcf_sweep,
)

__all__ = [
    "AgentPersona",
    "compute_fidelity",
    "fit_bcf_scaling_law",
    "get_dimensions_at_k",
    "run_bcf_sweep",
]
