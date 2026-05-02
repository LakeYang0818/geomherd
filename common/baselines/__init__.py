"""Baseline diagnostics for the §4.1 head-to-head experiment.

Each baseline takes a single ABM trajectory (prices and/or actions) plus
the same pre-stress baseline window used by GeomHerd, and emits a single
*alarm time* (in simulator steps) — the first time the diagnostic crosses
its calibrated threshold. -1 means no alarm in the trajectory.

This unified API makes the §4.1 lead-time table a simple `for baseline in
baselines: alarm_t = baseline(trajectory)` loop in
MAGeomHerd/experiments/E1_lead_time_headtohead.py.

Available baselines
-------------------
srinivasan2026     — ORC + Ricci-flow neckpinch on correlation graph
                     (closest neighbor; differentiation = substrate)
sandhu2016         — Forman-Ricci on correlation graph (older retrospective
                     fragility indicator)
gong2023           — Laplacian-augmented CSAD regression (output-side
                     extension of CSAD with a network scalar)
tessera2026        — Action-action mutual information on the agent graph
                     (information-theoretic alternative to ORC)
csad_simple        — Vanilla CSAD threshold (Chiang & Zheng 2010)

Each baseline exposes an `alarm_time(trajectory, baseline_T) -> int` entry
point and a class-level config dataclass.
"""

from common.baselines.srinivasan2026 import (
    Srinivasan2026Config,
    srinivasan2026_alarm,
)
from common.baselines.sandhu2016 import (
    Sandhu2016Config,
    sandhu2016_alarm,
)
from common.baselines.gong2023 import (
    Gong2023Config,
    gong2023_alarm,
)
from common.baselines.tessera2026 import (
    Tessera2026Config,
    tessera2026_alarm,
)

__all__ = [
    "Srinivasan2026Config",
    "srinivasan2026_alarm",
    "Sandhu2016Config",
    "sandhu2016_alarm",
    "Gong2023Config",
    "gong2023_alarm",
    "Tessera2026Config",
    "tessera2026_alarm",
]
