
"""Figure builders.

`plots.py` holds the two original trace plots and is re-exported so existing
imports keep working. `paper_figures.py` holds the claim-named builders, each a
pure function of a results CSV. `style.py` is the camera-ready style, moved here
from `scripts/` so it can be imported and tested rather than path-hacked.
"""

from .plots import *  # noqa: F401,F403
from . import paper_figures, style  # noqa: F401
from .paper_figures import (  # noqa: F401
    fig_ablation,
    fig_frontier,
    fig_incremental,
    fig_lead_is_event_time,
    fig_mechanism_reversal,
    fig_refinement,
)

__all__ = [
    "curvature_vs_order",
    "lead_violin",
    "style",
    "paper_figures",
    "fig_frontier",
    "fig_lead_is_event_time",
    "fig_mechanism_reversal",
    "fig_incremental",
    "fig_refinement",
    "fig_ablation",
]


