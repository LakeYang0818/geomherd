"""End-to-end pipeline integration tests.

These tests exercise the full pipeline at a tiny scale: 2 seeds,
T=400, N=20. Total runtime ~30 seconds. Marked ``integration`` so
they can be excluded from fast unit runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geomherd.pipelines import (
    BaselineSlate,
    ExperimentConfig,
    SubstrateConfig,
    aggregate_lead_times,
    compute_lead_time_panel,
    run_one_trajectory,
)
from geomherd.pipelines.config import (
    AgentGraphRuleConfig,
    AlarmRuleConfig,
    CorrelationGraphRuleConfig,
    CurvatureRuleConfig,
    CusumRuleConfig,
    SeedPolicyConfig,
    SignDecompositionRuleConfig,
)


def _tiny_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="E_TEST",
        substrate=SubstrateConfig(
            name="cws", n_agents=20, n_assets=4,
            horizon=300, sweep_param="kappa_ratio",
            sweep_values=[0.5, 1.5], n_seeds=2,
        ),
        alarm_rule=AlarmRuleConfig(
            snap_every=20,
            agent_graph=AgentGraphRuleConfig(window=80, threshold=0.5),
            corr_graph=CorrelationGraphRuleConfig(window=80, threshold=0.3),
            curvature=CurvatureRuleConfig(method="lp"),
            sign_decomposition=SignDecompositionRuleConfig(),
            cusum=CusumRuleConfig(baseline_window=4, k_sigma=0.5, h_sigma=2.0),
        ),
        baselines=BaselineSlate(
            csad_cck=True, sandhu=True, srinivasan=False,
            lap_csad=False, jiang=False, aa_mi=False, lsv=False,
        ),
        seed_policy=SeedPolicyConfig(master_seed=7),
    )


@pytest.mark.integration
class TestRunOneTrajectory:
    def test_returns_expected_keys(self) -> None:
        cfg = _tiny_config()
        rec = run_one_trajectory(cfg, sweep_value=1.5, seed_index=0)
        for k in (
            "experiment_id", "sweep_value", "seed_index", "seed_used",
            "baseline_T", "horizon", "event_onset_t",
            "geomherd_alarm_t", "geomherd_alarm_kappa",
        ):
            assert k in rec
        assert rec["experiment_id"] == "E_TEST"
        assert rec["sweep_value"] == 1.5
        assert rec["seed_index"] == 0

    def test_baseline_alarms_emitted(self) -> None:
        cfg = _tiny_config()
        rec = run_one_trajectory(cfg, sweep_value=1.5, seed_index=0)
        assert "csad_cck_alarm_t" in rec
        assert "sandhu_alarm_t" in rec


@pytest.mark.integration
class TestPanelAggregation:
    def test_compute_panel_shape(self) -> None:
        records = []
        rng = np.random.default_rng(0)
        for sweep_value in (0.5, 1.5):
            for seed_index in range(4):
                event = rng.integers(100, 200) if sweep_value > 1 else -1
                gh_alarm = rng.integers(50, 150) if sweep_value > 1 else -1
                sand_alarm = rng.integers(50, 150) if sweep_value > 1 else -1
                records.append({
                    "sweep_value": sweep_value, "seed_index": seed_index,
                    "event_onset_t": int(event),
                    "geomherd_alarm_t": int(gh_alarm),
                    "sandhu_alarm_t": int(sand_alarm),
                })
        df = pd.DataFrame(records)
        panel = compute_lead_time_panel(df, geomherd_method="geomherd")
        assert "per_method_summary" in panel
        assert "paired_vs_geomherd" in panel
        assert "cluster_bootstrap_geomherd" in panel


@pytest.mark.integration
class TestRunExperiment:
    def test_run_experiment_smoke(self, tmp_path: Path) -> None:
        from geomherd.pipelines import run_experiment
        cfg = _tiny_config()
        config_path = tmp_path / "test_cfg.yaml"
        config_path.write_text(_dump_yaml(cfg))
        out_dir = tmp_path / "results"
        macros_dir = tmp_path / "macros"
        rc = run_experiment(
            config_path=str(config_path),
            output_dir=str(out_dir),
            smoke=True,
            n_workers=1,
            macros_dir=str(macros_dir),
        )
        assert rc == 0
        assert (out_dir / "per_trajectory.csv").exists()
        assert (out_dir / "lead_times_summary.json").exists()
        assert (out_dir / "paired_bootstrap.json").exists()


def _dump_yaml(cfg: ExperimentConfig) -> str:
    """Tiny YAML serializer for the test config to avoid needing yaml.safe_dump
    for the nested Pydantic structure (Pydantic-2 preserves OK on round-trip)."""
    import yaml
    return yaml.safe_dump(cfg.model_dump(), sort_keys=False)
