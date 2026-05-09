"""Utilities: stylized facts (Cont 2001), plotting, statistics."""

from GeomHerd.common.utils.stylized_facts import (
    compute_all_stylized_facts,
    csad_measure,
)
from GeomHerd.common.utils.statistics import (
    bca_ci,
    wilson_ci,
    cluster_bootstrap_lead,
    iaaft_surrogate,
    auroc_ews,
    vus_roc,
    arl0,
    mann_kendall,
    rolling_kendall_tau,
    cohens_d_with_ci,
    paired_bootstrap_test,
    performance_profile,
)

__all__ = [
    "compute_all_stylized_facts",
    "csad_measure",
    "bca_ci",
    "wilson_ci",
    "cluster_bootstrap_lead",
    "iaaft_surrogate",
    "auroc_ews",
    "vus_roc",
    "arl0",
    "mann_kendall",
    "rolling_kendall_tau",
    "cohens_d_with_ci",
    "paired_bootstrap_test",
    "performance_profile",
]
