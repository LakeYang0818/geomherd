
"""Experiment configuration.

Plain dataclasses rather than pydantic: one less dependency, and the validation
these configs need is a handful of explicit checks that are easier to read than
a schema.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from geomherd.pipelines.schema import SIGNAL_SCHEMA_VERSION, schema_fingerprint


@dataclass
class AgentGraphCfg:
    edge_semantic: str = "action_corr"
    edge_weight: str = "binary"
    window: int = 100
    sparsification: str = "threshold"
    threshold: float = 0.25
    knn_k: int = 20
    top_pct: float = 0.10
    min_coactive: int = 1
    #: M-8: mutual inactivity is not agreement. Inert on CWS (the null action
    #: never occurs there); load-bearing on any sparse real substrate.
    include_null_action: bool = False
    null_action: int = 0
    #: M-7: components smaller than this are masked for the *_guarded scalars.
    min_component: int = 3


@dataclass
class CorrGraphCfg:
    window: int = 100
    threshold: float = 0.3
    weight_fn: str = "abs"
    use_returns: bool = True


@dataclass
class CurvatureCfg:
    method: str = "lp"
    alpha: float = 0.5
    sinkhorn_reg: float = 0.1
    sinkhorn_max_iter: int = 200
    #: [REBUTTAL FIX D1] Second curvature pass under a metric-consistent ground
    #: metric, emitted as *_hop. "none" skips it (halves the geometry cost).
    consistent_metric: str = "hop"


@dataclass
class SignCfg:
    kappa_plus: float = 0.1
    kappa_minus: float = -0.1


@dataclass
class RicciFlowCfg:
    """Contribution 3. Off before WO-4 because nothing called it.

    `curvature="afr3"` is the default for trajectory work: the flow needs a
    curvature evaluation per iteration, and driving it with Ollivier costs
    max_iter times the most expensive operation in the project. The WO-4 gate
    measures the agreement between the two backends on a subsample rather than
    assuming the substitution is free.
    """
    enabled: bool = True
    eps: float = 0.1
    max_iter: int = 30
    neck_kappa: float = 0.05
    weight_sigma: float = 2.0
    curvature: str = "afr3"
    heavy_quantile: float = 0.90
    normalise: bool = True


@dataclass
class CusumCfg:
    direction: str = "up"
    baseline_window: int = 20
    k_sigma: float = 2.0
    h_sigma: float = 4.0


@dataclass
class KendallCfg:
    direction: str = "up"
    baseline_window: int = 20
    tau_window: int = 30
    tau_thresh: float = 0.5


@dataclass
class AlarmRule:
    snap_every: int = 10
    agent_graph: AgentGraphCfg = field(default_factory=AgentGraphCfg)
    corr_graph: CorrGraphCfg = field(default_factory=CorrGraphCfg)
    curvature: CurvatureCfg = field(default_factory=CurvatureCfg)
    sign_decomposition: SignCfg = field(default_factory=SignCfg)
    ricci_flow: RicciFlowCfg = field(default_factory=RicciFlowCfg)
    cusum: CusumCfg = field(default_factory=CusumCfg)
    kendall_tau: KendallCfg = field(default_factory=KendallCfg)


@dataclass
class SubstrateCfg:
    name: str = "cws"
    n_agents: int = 66
    n_assets: int = 4
    horizon: int = 1200
    sweep_param: str = "kappa_ratio"
    sweep_values: list = field(default_factory=lambda: [0.6, 0.8, 1.2, 1.8, 2.4])
    n_seeds: int = 80
    theta_event: float = 0.5
    extra: dict = field(default_factory=dict)
    #: [rb2] which order parameter defines the event: "global" (default),
    #: "first_block" (a local herd) or "spread" (herding reached a second
    #: community). The local kinds need a block topology in `extra`.
    event_kind: str = "global"


@dataclass
class SeedPolicy:
    master_seed: int = 42
    numpy_thread_limit: int = 1
    cache_mode: str = "readwrite"
    cache_on_miss: str = "compute"


@dataclass
class StatsCfg:
    n_bootstrap: int = 10000
    paired_horizon: int = 50
    co_firing_only: bool = True
    alpha: float = 0.05
    permutation_statistic: str = "mean"


@dataclass
class ExperimentConfig:
    experiment_id: str = "E00"
    description: str = ""
    substrate: SubstrateCfg = field(default_factory=SubstrateCfg)
    alarm_rule: AlarmRule = field(default_factory=AlarmRule)
    baselines: dict = field(default_factory=lambda: {
        "csad_cck": True, "lsv": True, "sandhu": True, "srinivasan": True,
        "lap_csad": True, "jiang": True, "aa_mi": True, "scheffer": True,
        "orc_corr_mean": True, "samal_forman": True, "alg_connectivity": True})
    seed_policy: SeedPolicy = field(default_factory=SeedPolicy)
    statistics: StatsCfg = field(default_factory=StatsCfg)

    @property
    def enabled_baselines(self) -> list[str]:
        return [k for k, v in self.baselines.items() if v]

    def geometry_payload(self) -> dict:
        """Everything the cached geometry depends on -- and nothing else.

        Detector settings are deliberately excluded: re-running detectors over a
        fixed trace without recomputing geometry is the point of the cache.
        """
        s, a = self.substrate, self.alarm_rule
        return {
            "substrate": {"name": s.name, "n_agents": s.n_agents, "n_assets": s.n_assets,
                          "horizon": s.horizon, "sweep_param": s.sweep_param,
                          "theta_event": s.theta_event, "extra": s.extra,
                          # only when set, so every existing cache key is unchanged
                          **({"event_kind": s.event_kind} if s.event_kind != "global" else {})},
            "snap_every": a.snap_every,
            "agent_graph": asdict(a.agent_graph),
            "corr_graph": asdict(a.corr_graph),
            "curvature": asdict(a.curvature),
            "sign": asdict(a.sign_decomposition),
            "ricci_flow": asdict(a.ricci_flow),
            "baselines": sorted(self.enabled_baselines),
            "master_seed": self.seed_policy.master_seed,
            # [INVARIANT] The key must cover WHAT is written, not only HOW it is
            # computed. Without this, adding a signal leaves the hash unchanged,
            # every existing trace stays a cache hit, and the new signal never
            # appears -- silently. See geomherd/pipelines/schema.py.
            **schema_fingerprint(),
        }

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ExperimentConfig":
        d = dict(d or {})
        ar = dict(d.get("alarm_rule", {}) or {})
        alarm = AlarmRule(
            snap_every=int(ar.get("snap_every", 10)),
            agent_graph=AgentGraphCfg(**(ar.get("agent_graph", {}) or {})),
            corr_graph=CorrGraphCfg(**(ar.get("corr_graph", {}) or {})),
            curvature=CurvatureCfg(**(ar.get("curvature", {}) or {})),
            sign_decomposition=SignCfg(**(ar.get("sign_decomposition", {}) or {})),
            ricci_flow=RicciFlowCfg(**(ar.get("ricci_flow", {}) or {})),
            cusum=CusumCfg(**(ar.get("cusum", {}) or {})),
            kendall_tau=KendallCfg(**(ar.get("kendall_tau", {}) or {})),
        )
        return ExperimentConfig(
            experiment_id=str(d.get("experiment_id", "E00")),
            description=str(d.get("description", "")),
            substrate=SubstrateCfg(**(d.get("substrate", {}) or {})),
            alarm_rule=alarm,
            baselines=dict(d.get("baselines", {}) or {}),
            seed_policy=SeedPolicy(**(d.get("seed_policy", {}) or {})),
            statistics=StatsCfg(**(d.get("statistics", {}) or {})),
        )

    @staticmethod
    def load(path: str | Path) -> "ExperimentConfig":
        with open(path) as f:
            return ExperimentConfig.from_dict(yaml.safe_load(f))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    def validate(self) -> list[str]:
        errs = []
        s, a = self.substrate, self.alarm_rule
        if a.agent_graph.window >= s.horizon:
            errs.append("agent_graph.window must be shorter than the horizon")
        n_snaps = max(0, (s.horizon - a.agent_graph.window) // a.snap_every + 1)
        if n_snaps - a.cusum.baseline_window < 10:
            errs.append(
                f"only {n_snaps} snapshots but baseline_window={a.cusum.baseline_window}: "
                "no room left to detect. Lower snap_every or baseline_window.")
        if not self.substrate.sweep_values:
            errs.append("sweep_values is empty")
        if not 0 <= a.curvature.alpha < 1:
            errs.append("curvature.alpha must be in [0,1)")
        if self.substrate.event_kind not in ("global", "first_block", "spread"):
            errs.append("substrate.event_kind must be 'global', 'first_block' or 'spread'")
        if self.substrate.event_kind != "global" and \
                (self.substrate.extra or {}).get("topology", "meanfield") != "block":
            errs.append("a local event_kind needs substrate.extra.topology: block")
<<<<<<< HEAD
        if a.curvature.consistent_metric not in ("none", "hop", "inverse",
                                                 "one_minus_w", "neg_log_w"):
            errs.append("curvature.consistent_metric must be 'none', 'hop', 'inverse', "
                        "'one_minus_w' or 'neg_log_w'")
=======
        if a.curvature.consistent_metric not in ("none", "hop", "inverse"):
            errs.append("curvature.consistent_metric must be 'none', 'hop' or 'inverse'")
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
        if a.ricci_flow.curvature not in ("orc", "afr3"):
            errs.append("ricci_flow.curvature must be 'orc' or 'afr3'")
        if a.agent_graph.min_component < 2:
            errs.append("agent_graph.min_component must be at least 2")
        if not 0.0 < a.ricci_flow.heavy_quantile < 1.0:
            errs.append("ricci_flow.heavy_quantile must be in (0,1)")
        return errs

    def signal_schema_version(self) -> str:
        return SIGNAL_SCHEMA_VERSION



