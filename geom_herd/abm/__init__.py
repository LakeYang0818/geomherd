"""Agent-based market models (ABM)."""

from geom_herd.abm.agent_populations import (
    AgentType,
    HeterogeneousABM,
    MarketPopulation,
)
from geom_herd.abm.chen_abm import (
    ChenABMParams,
    ChenAsymmetricABM,
    NIKKEI_PARAMS,
    SHANGHAI_PARAMS,
    SP500_PARAMS,
    run_chen_validation,
)
from geom_herd.abm.cont_bouchaud import (
    ContBouchaudModel,
    ContBouchaudParams,
)
from geom_herd.abm.llm_agents import (
    BedrockLLM,
    LLMAgentConfig,
    LLMAugmentedABM,
    LLMTrader,
)
from geom_herd.abm.on_vector_abm import (
    OnVectorABM,
    OnVectorABMParams,
    run_phase_transition_sweep,
)

__all__ = [
    # Agent populations
    "AgentType",
    "HeterogeneousABM",
    "MarketPopulation",
    # Chen et al. (2013) asymmetric ABM
    "ChenABMParams",
    "ChenAsymmetricABM",
    "NIKKEI_PARAMS",
    "SHANGHAI_PARAMS",
    "SP500_PARAMS",
    "run_chen_validation",
    # Cont & Bouchaud (2000)
    "ContBouchaudModel",
    "ContBouchaudParams",
    # LLM agents
    "BedrockLLM",
    "LLMAgentConfig",
    "LLMAugmentedABM",
    "LLMTrader",
    # Cividino, Westphal & Sornette (2023) O(n)
    "OnVectorABM",
    "OnVectorABMParams",
    "run_phase_transition_sweep",
]
