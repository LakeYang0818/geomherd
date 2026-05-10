#!/usr/bin/env python3
"""generate_ablation_configs.py — stamp out 10 single-knob ablation YAMLs from the v34d binary headline config."""
from __future__ import annotations

import argparse
import copy
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict


def _to_plain(obj: Any) -> Any:
    """Recursively turn OrderedDict / ruamel maps into plain dict for PyYAML dump."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Mapping):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)) and not isinstance(obj, (str, bytes)):
        return [_to_plain(v) for v in obj]
    return obj


def _load_yaml(path: Path) -> Dict[str, Any]:
    import yaml
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return _to_plain(data)


def _dump_yaml(data: Dict[str, Any], path: Path, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import yaml
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump(
            _to_plain(data), f, sort_keys=False, default_flow_style=False,
        )


def _ab_cosine_edge(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["agent_graph_cfg"]["edge_weight"] = "cosine"
    cfg["diagnostics"]["geomherd_tau_sing"]["agent_graph_cfg"]["edge_weight"] = "cosine"


def _ab_window_50(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["agent_graph_cfg"]["window"] = 50
    cfg["diagnostics"]["geomherd_tau_sing"]["agent_graph_cfg"]["window"] = 50


def _ab_window_200(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["agent_graph_cfg"]["window"] = 200
    cfg["diagnostics"]["geomherd_tau_sing"]["agent_graph_cfg"]["window"] = 200


def _ab_sinkhorn(cfg: Dict) -> None:
    cfg.setdefault("geometry", {})
    cfg["geometry"]["curvature_method"] = "sinkhorn"
    cfg["geometry"]["sinkhorn_reg"] = 0.1


def _ab_no_sign_decomp(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["direction"] = "abs"


def _ab_zscore(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["detector_kind"] = "zscore"


def _ab_cusum(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["detector_kind"] = "cusum"


def _ab_ewma(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["detector_kind"] = "ewma"
    cfg["diagnostics"]["geomherd_kappa_bar"]["ewma_alpha"] = 0.1


def _ab_slope_only(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_kappa_bar"]["detector_kind"] = "kendall_tau"
    cfg["diagnostics"]["geomherd_kappa_bar"]["kendall_window"] = 50
    cfg["diagnostics"]["geomherd_kappa_bar"]["kendall_threshold"] = 0.5


def _ab_no_tau_sing(cfg: Dict) -> None:
    cfg["diagnostics"]["geomherd_tau_sing"]["enabled"] = False


ABLATIONS = [
    ("A01_cosine_edge",     "Geometry",   "$w_t$ cosine (vs binary)",                    _ab_cosine_edge,    "yaml-only"),
    ("A02_window_50",       "Geometry",   "$T_w$=50 (vs 100)",                           _ab_window_50,      "yaml-only"),
    ("A03_window_200",      "Geometry",   "$T_w$=200 (vs 100)",                          _ab_window_200,     "yaml-only"),
    ("A04_sinkhorn",        "Geometry",   "Sinkhorn $W_1$ (vs LP)",                      _ab_sinkhorn,       "yaml-only"),
    ("A05_no_sign_decomp",  "Geometry",   "no sign decomposition (abs upward+downward)", _ab_no_sign_decomp, "yaml-only"),
    ("A06_zscore",          "Detector",   "z-score (current production default)",        _ab_zscore,         "matches headline if no patch"),
    ("A07_cusum",           "Detector",   "CUSUM (Page 1954)",                           _ab_cusum,          "REQUIRES detector_kind patch"),
    ("A08_ewma",            "Detector",   "EWMA (exponentially weighted)",               _ab_ewma,           "REQUIRES detector_kind patch"),
    ("A09_slope_only",      "Detector",   "Kendall-$\\tau$ slope-only",                  _ab_slope_only,     "REQUIRES detector_kind patch"),
    ("A10_no_tau_sing",     "Triplet",    "remove $\\tau_{\\text{sing}}$ from triplet",  _ab_no_tau_sing,    "yaml-only; symbolic"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True,
                    help="Path to headline YAML (E1_headtohead_v34d_cws_binary.yaml)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-seeds", type=int, default=30,
                    help="n_seeds_per_value for ablations (default 30)")
    args = ap.parse_args()

    if not args.base.exists():
        print(f"ERROR: base config not found at {args.base}", file=sys.stderr)
        return 2

    base = _load_yaml(args.base)
    print(f"Loaded headline: experiment_id={base.get('experiment_id', '?')}")
    print(f"  base seeds_per_value={base.get('sweep', {}).get('n_seeds_per_value')}")
    print()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for ab_id, section, label, mutator, note in ABLATIONS:
        cfg = copy.deepcopy(base)
        cfg["sweep"]["n_seeds_per_value"] = args.n_seeds
        for d in ("lsv1992", "jiang2023", "tessera2026"):
            if d in cfg.get("diagnostics", {}):
                cfg["diagnostics"][d]["enabled"] = False
        mutator(cfg)
        cfg["experiment_id"] = f"E1_v34d_ablation_{ab_id}"
        cfg["output_dir"] = f"GeomHerd/results/ablations/{ab_id}"

        out_path = args.out_dir / f"{ab_id}.yaml"
        header = (
            f"# Ablation {ab_id} ({section}): {label}\n"
            f"# Note: {note}\n"
            f"# Generated by GeomHerd/experiments/ablations/generate_ablation_configs.py from\n"
            f"# {args.base.as_posix()}\n"
            f"# Single-knob diff vs headline. n_seeds reduced to {args.n_seeds} for budget.\n"
            f"# Do not edit by hand — re-run the generator if base changes.\n\n"
        )
        _dump_yaml(cfg, out_path, header)
        manifest.append({
            "id": ab_id, "section": section, "label": label,
            "note": note, "path": str(out_path),
        })
        print(f"  wrote {out_path}")

    import json
    manifest_path = args.out_dir / "_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  wrote {manifest_path} ({len(manifest)} ablations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
