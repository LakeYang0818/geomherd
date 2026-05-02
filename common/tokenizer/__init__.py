"""Hierarchical VQ tokenizer and effective vocabulary V_eff.

Two-level VQ (coarse + fine + optional action) on the curvature field.
V_eff(t) = exp(H(p_t)) is the headline metric of Paper 1's Pillar C.
"""

from common.tokenizer.hierarchical_vq import (
    HierarchicalTokenizer,
    NumpyVectorQuantizer,
    TokenizerConfig,
    effective_vocabulary,
    tokenize_abm_output,
    vocabulary_collapse_curve,
)

__all__ = [
    "HierarchicalTokenizer",
    "NumpyVectorQuantizer",
    "TokenizerConfig",
    "effective_vocabulary",
    "tokenize_abm_output",
    "vocabulary_collapse_curve",
]
