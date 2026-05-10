"""Statistical machinery for paired tests, bootstrap CIs, AUROC, and HAC SE."""

from geomherd.statistics.auroc import auroc_mwu, auroc_with_bootstrap_ci
from geomherd.statistics.bootstrap import (
    bca_ci,
    cluster_bootstrap_lead,
    paired_bootstrap_diff,
    paired_bootstrap_median_diff,
    wilson_ci,
)
from geomherd.statistics.cluster_robust import cluster_robust_se, fit_pooled_ols_clustered
from geomherd.statistics.multiple_testing import benjamini_hochberg, bonferroni_holm
from geomherd.statistics.newey_west import newey_west_se

__all__ = [
    "auroc_mwu",
    "auroc_with_bootstrap_ci",
    "bca_ci",
    "benjamini_hochberg",
    "bonferroni_holm",
    "cluster_bootstrap_lead",
    "cluster_robust_se",
    "fit_pooled_ols_clustered",
    "newey_west_se",
    "paired_bootstrap_diff",
    "paired_bootstrap_median_diff",
    "wilson_ci",
]
