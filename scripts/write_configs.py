#!/usr/bin/env python3
"""Write every experiments/E*/config.yaml from the designs in prereg/rb1.json.

    python scripts/write_configs.py            # refuses to overwrite
    python scripts/write_configs.py --force    # regenerate all

Each config is the code's ExperimentConfig defaults with the declared design
applied field by field, so a config can never drift from the pre-registration
without the dry-run noticing. Experiments outside rb1 get the primary design
(CWS) or an exploratory Vicsek design, and say so in their description.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geomherd.pipelines import ExperimentConfig  # noqa: E402

<<<<<<< HEAD
#: Only the non-rb1 experiments the paper still reads are kept in this release.
NON_RB1_CWS = ("E05_calibration_sweep",)
VICSEK = ("E13_vicsek_transfer",)
=======
NON_RB1_CWS = ("E04_n_scaling", "E05_calibration_sweep", "E08_augmented_cck_pooled",
               "E10_sign_threshold_sensitivity", "E11_aa_mi_sweep", "E18_compute_benchmark")
VICSEK = ("E13_vicsek_transfer", "E14_vicsek_lead_time")
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f

#: Exploratory only: not pre-registered, no claim rests on it.
VICSEK_DESIGN = {
    "substrate.name": "vicsek", "substrate.n_agents": 100, "substrate.horizon": 1000,
    "substrate.sweep_param": "eta_ratio",
    "substrate.sweep_values": [0.15, 0.30, 0.45, 0.60, 0.75], "substrate.n_seeds": 20,
    "alarm_rule.snap_every": 10, "alarm_rule.agent_graph.window": 50,
    "alarm_rule.cusum.baseline_window": 10,
}


def apply(cfg: ExperimentConfig, design: dict) -> ExperimentConfig:
    for key, val in design.items():
        if key.startswith("_"):
            continue
        obj, *path, leaf = [cfg] + key.split(".")
        for part in path:
            obj = getattr(obj, part)
        if not hasattr(obj, leaf):
            raise SystemExit(f"design key {key!r} does not exist in ExperimentConfig")
        setattr(obj, leaf, list(val) if isinstance(val, list)
                else dict(val) if isinstance(val, dict) else val)
    return cfg


def write(path: Path, exp_id: str, desc: str, design: dict, force: bool) -> None:
    if path.exists() and not force:
        print(f"  keep   {path.relative_to(ROOT)} (exists; --force to regenerate)")
        return
    cfg = apply(ExperimentConfig(experiment_id=exp_id, description=desc), design)
    errs = cfg.validate()
    if errs:
        raise SystemExit(f"{exp_id}: invalid config: {errs}")
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg.save(path)
    print(f"  wrote  {path.relative_to(ROOT)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", default="prereg/rb1.json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    pr = json.loads((ROOT / a.prereg).read_text())
    D = pr["designs"]
    for exp_id, dname in pr["experiments"].items():
        write(ROOT / "experiments" / exp_id / "config.yaml", exp_id,
              f"rb1 {dname} design (generated from {a.prereg}).", D[dname], a.force)
    if "before_after" in pr:
        ba = pr["before_after"]
        write(ROOT / ba["config"], ba["experiment"],
              "Submission design, for the rb1 before/after table only.",
              D[ba["design"]], a.force)
    if pr.get("id") != "rb1":
        return 0
    for exp_id in NON_RB1_CWS:
        write(ROOT / "experiments" / exp_id / "config.yaml", exp_id,
              "Not part of rb1: primary design, exploratory only.", D["primary"], a.force)
    for exp_id in VICSEK:
        write(ROOT / "experiments" / exp_id / "config.yaml", exp_id,
              "Not part of rb1: exploratory Vicsek design.", VICSEK_DESIGN, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
