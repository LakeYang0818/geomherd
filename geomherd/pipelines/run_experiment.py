"""Top-level experiment runner used by experiments/E**/run.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from geomherd.macros import emit
from geomherd.pipelines.alarm_eval import compute_lead_time_panel
from geomherd.pipelines.config import ExperimentConfig, load_experiment_config
from geomherd.pipelines.seed_runner import run_seed_grid


def _emit_lead_time_macros(
    panel: dict[str, Any],
    cfg: ExperimentConfig,
    out_dir: Path,
    macros_path: Path,
) -> None:
    cluster = panel["cluster_bootstrap_geomherd"]
    if not np.isnan(cluster.get("median_lead", np.nan)):
        suffix = cfg.experiment_id.replace("_", "")
        emit(
            name=f"{suffix}MedianLead", value=cluster["median_lead"], fmt=".0f",
            out_file=macros_path,
            experiment_id=cfg.experiment_id,
            producer_input=str(out_dir / "lead_times_summary.json"),
            data_provenance="abm_simulation",
        )
        emit(
            name=f"{suffix}LeadCILo", value=cluster["ci_lower"], fmt=".0f",
            out_file=macros_path,
            experiment_id=cfg.experiment_id,
            producer_input=str(out_dir / "lead_times_summary.json"),
        )
        emit(
            name=f"{suffix}LeadCIHi", value=cluster["ci_upper"], fmt=".0f",
            out_file=macros_path,
            experiment_id=cfg.experiment_id,
            producer_input=str(out_dir / "lead_times_summary.json"),
        )

    paired = panel["paired_vs_geomherd"]
    for _, row in paired.iterrows():
        if np.isnan(row["median_diff"]):
            continue
        b = row["baseline"]
        suffix = cfg.experiment_id.replace("_", "")
        emit(
            name=f"{suffix}DiffVs{b.replace('_', '').title()}",
            value=row["median_diff"], fmt=".1f",
            out_file=macros_path,
            experiment_id=cfg.experiment_id,
            producer_input=str(out_dir / "paired_bootstrap.json"),
        )


def run_experiment(
    config_path: str | Path,
    output_dir: str | Path,
    smoke: bool = False,
    n_workers: int | None = None,
    macros_dir: str | Path = "paper/auto",
) -> int:
    cfg = load_experiment_config(str(config_path))
    if smoke:
        cfg = cfg.model_copy(
            update={
                "substrate": cfg.substrate.model_copy(update={
                    "n_seeds": min(cfg.substrate.n_seeds, 4),
                    "horizon": min(cfg.substrate.horizon, 200),
                }),
            },
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = run_seed_grid(cfg, n_workers=n_workers)
    df.to_csv(out_dir / "per_trajectory.csv", index=False)

    panel = compute_lead_time_panel(df, geomherd_method="geomherd")
    panel["per_method_summary"].to_csv(out_dir / "per_method_summary.csv", index=False)
    panel["paired_vs_geomherd"].to_csv(out_dir / "paired_bootstrap.csv", index=False)
    (out_dir / "lead_times_summary.json").write_text(
        json.dumps(panel["cluster_bootstrap_geomherd"], indent=2),
    )
    (out_dir / "paired_bootstrap.json").write_text(
        panel["paired_vs_geomherd"].to_json(orient="records", indent=2),
    )

    macros_path = Path(macros_dir) / f"{cfg.experiment_id.lower()}_macros.tex"
    macros_path.parent.mkdir(parents=True, exist_ok=True)
    _emit_lead_time_macros(panel, cfg, out_dir, macros_path)
    return 0
