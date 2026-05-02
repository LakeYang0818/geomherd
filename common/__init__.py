"""
common: shared library for the GeomHerd 3-paper project.

Sub-packages
------------
common.abm       — calibrated agent-based market models (Chen 2013,
                   Cont-Bouchaud 2000, Cividino-Sornette O(n) 2023)
common.geometry  — Ollivier-Ricci curvature, CSAD bridge, curvature
                   features, Ricci flow with surgery, τ_sing
common.tokenizer — hierarchical VQ tokenizer + V_eff
common.utils     — stylized facts, plotting, statistics

This subset is **Paper 1 critical path**. Sub-packages that were used
by Paper 2/3 (LLM agents, neural transformer, strategy/trading, data
adapters) live in original/.archive/.
"""

__version__ = "1.0.0-p1"
