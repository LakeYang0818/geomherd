"""Neural networks: curvature-conditioned Transformer (C5)."""

from geom_herd.neural.transformer import (
    HAS_TORCH,
    Transformer,
    TransformerConfig,
)

__all__ = ["HAS_TORCH", "Transformer", "TransformerConfig"]

if HAS_TORCH:
    from geom_herd.neural.transformer import CurvatureConditionedTransformer

    __all__ = list(__all__) + ["CurvatureConditionedTransformer"]
