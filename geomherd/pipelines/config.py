"""Pydantic configuration schema for experiments."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SubstrateConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    name: str
    n_agents: int = 66
    n_assets: int = 1
    horizon: int = 1200
    sweep_param: str = "kappa_ratio"
    sweep_values: list[float] = Field(default_factory=lambda: [0.6, 1.2, 1.5, 1.8, 2.4])
    n_seeds: int = 80
    extra: dict[str, float | int | str | bool] = Field(default_factory=dict)


class AgentGraphRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edge_semantic: str = "action_corr"
    edge_weight: str = "binary"
    window: int = 100
    sparsification: str = "threshold"
    threshold: float = 0.5
    knn_k: int = 20
    top_pct: float = 0.10


class CorrelationGraphRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window: int = 100
    threshold: float = 0.3
    weight_fn: str = "abs"
    use_returns: bool = True


class CurvatureRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str = "lp"
    alpha: float = 0.5
    sinkhorn_reg: float = 0.1
    sinkhorn_max_iter: int = 200


class SignDecompositionRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kappa_plus: float = 0.1
    kappa_minus: float = -0.1


class CusumRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    direction: str = "up"
    baseline_window: int = 20
    k_sigma: float = 2.0
    h_sigma: float = 4.0


class KendallTauRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    direction: str = "up"
    baseline_window: int = 20
    tau_window: int = 30
    tau_thresh: float = 0.5


class AlarmRuleConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    snap_every: int = 50
    agent_graph: AgentGraphRuleConfig = Field(default_factory=AgentGraphRuleConfig)
    corr_graph: CorrelationGraphRuleConfig = Field(default_factory=CorrelationGraphRuleConfig)
    curvature: CurvatureRuleConfig = Field(default_factory=CurvatureRuleConfig)
    sign_decomposition: SignDecompositionRuleConfig = Field(default_factory=SignDecompositionRuleConfig)
    cusum: CusumRuleConfig = Field(default_factory=CusumRuleConfig)
    kendall_tau: KendallTauRuleConfig = Field(default_factory=KendallTauRuleConfig)


class BaselineSlate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    csad_cck: bool = True
    lsv: bool = False
    sandhu: bool = True
    srinivasan: bool = True
    lap_csad: bool = True
    jiang: bool = False
    aa_mi: bool = False


class SeedPolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_seed: int = 42
    numpy_thread_limit: int = 1
    cache_mode: str = "readonly_strict"
    cache_on_miss: str = "error"


class StatisticsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_bootstrap: int = 10_000
    paired_horizon: int = 50
    co_firing_only: bool = True


class ExperimentConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    description: str = ""
    substrate: SubstrateConfig
    alarm_rule: AlarmRuleConfig = Field(default_factory=AlarmRuleConfig)
    baselines: BaselineSlate = Field(default_factory=BaselineSlate)
    seed_policy: SeedPolicyConfig = Field(default_factory=SeedPolicyConfig)
    statistics: StatisticsConfig = Field(default_factory=StatisticsConfig)


def load_experiment_config(yaml_path: str) -> ExperimentConfig:
    import yaml
    from pathlib import Path

    text = Path(yaml_path).read_text()
    raw = yaml.safe_load(text)
    return ExperimentConfig.model_validate(raw)
