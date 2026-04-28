"""GeomHerd: Geometric Quantification of Herding in Multi-Agent Financial Markets.

Top-level entry point. Submodules:
    geom_herd.abm        — agent-based market models
    geom_herd.bcf        — Behavioral Complexity Frontier
    geom_herd.data       — data adapters (Binance, Coinglass, Nansen, cache)
    geom_herd.geometry   — Ollivier-Ricci curvature, CSAD bridge, geo features
    geom_herd.neural     — curvature-conditioned Transformer
    geom_herd.strategy   — early warning, meta strategy, deflated Sharpe
    geom_herd.tokenizer  — hierarchical VQ + V_eff
    geom_herd.trading    — paper broker, risk gate
    geom_herd.utils      — stylized facts, visualization
"""

__version__ = "0.1.0"
