
"""Experiment registry: experiment id -> the function that runs it.

One table instead of twenty near-identical launcher scripts. Each
`experiments/<id>/run.py` is now a stub that calls `runner.main()`, so
adding an experiment means adding a directory and one line here.
"""
from __future__ import annotations

#: experiment id -> (module under geomherd.experiments, function name)
REGISTRY: dict[str, tuple[str, str]] = {
    "E01_lead_time_cws": ("lead_time", "run_precision"),
    "E02_lead_time_cws_recall": ("lead_time", "run_recall"),
    "E04_n_scaling": ("suite", "n_scaling"),
    "E05_calibration_sweep": ("suite", "calibration_sweep"),
    "E06_ablations": ("suite", "ablations"),
    "E07_augmented_cck": ("suite", "augmented_cck"),
    "E08_augmented_cck_pooled": ("suite", "augmented_cck_pooled"),
    "E09_beta_minus_contagion": ("suite", "beta_minus_contagion"),
    "E10_sign_threshold_sensitivity": ("suite", "sign_threshold_sweep"),
    "E11_aa_mi_sweep": ("suite", "aa_mi_sweep"),
    "E12_agent_vs_price_lag": ("suite", "agent_vs_price"),
    "E13_vicsek_transfer": ("suite", "vicsek_transfer"),
    "E14_vicsek_lead_time": ("suite", "vicsek_lead"),
    "E15_forecasting": ("suite", "not_implemented_forecasting"),
    "E16_forecasting_paired": ("suite", "not_implemented_forecasting"),
    "E18_compute_benchmark": ("suite", "compute_benchmark"),
    "E19_stylized_facts": ("suite", "stylized_facts"),
    "E20_afr3_vs_orc": ("suite", "afr3_vs_orc"),
    "E21_negative_control": ("suite", "negative_control"),
    "E22_assets_scaling": ("suite", "assets_scaling"),
    "E23_contagion_spread": ("lead_time", "run_recall"),
}

#: Experiments with a bespoke runner that the registry does not dispatch.
CUSTOM = ("E17_realdata_retrospective",)


def resolve(exp_id: str):
    """Import lazily so a stub costs nothing until it is run."""
    import importlib
    if exp_id not in REGISTRY:
        raise KeyError(
            f"{exp_id} is not in the registry. Known: "
            f"{sorted(REGISTRY)}")
    mod_name, fn_name = REGISTRY[exp_id]
    mod = importlib.import_module(f"geomherd.experiments.{mod_name}")
    return getattr(mod, fn_name)


