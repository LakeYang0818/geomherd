"""ABM engines.

Three calibrated agent-based market models for Paper 1:

    Chen2013                 — asymmetric trading + multi-level herding
    ContBouchaud             — random-graph percolation herding
    CividinoSornette O(n)    — vector-spin Hamiltonian, O(n) phase transition

All three reproduce the canonical Cont (2001) stylized facts when
calibrated to S&P 500 / Nikkei / Shanghai parameters.

The `OnVectorABM` (CividinoSornette) is the workhorse for D2/D4/D5 because
it directly produces an interaction graph via spin alignment, which is
what the Paper 1 diagnostics measure.
"""

from common.abm.chen2013 import (
    ChenABMParams,
    ChenAsymmetricABM,
    SP500_PARAMS,
    NIKKEI_PARAMS,
    SHANGHAI_PARAMS,
    run_chen_validation,
)
from common.abm.cont_bouchaud import ContBouchaudModel, ContBouchaudParams
from common.abm.cividino_sornette import (
    OnVectorABM,
    OnVectorABMParams,
    run_phase_transition_sweep,
)
from common.abm.vicsek import VicsekModel, VicsekParams, eta_sweep

__all__ = [
    "ChenABMParams",
    "ChenAsymmetricABM",
    "SP500_PARAMS",
    "NIKKEI_PARAMS",
    "SHANGHAI_PARAMS",
    "run_chen_validation",
    "ContBouchaudModel",
    "ContBouchaudParams",
    "OnVectorABM",
    "OnVectorABMParams",
    "run_phase_transition_sweep",
    "VicsekModel",
    "VicsekParams",
    "eta_sweep",
]
