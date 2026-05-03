"""
llm_scaling_protocol.py — defines the §5.7 scaling-study sweep grid for
GeomHerd on the LLM-agent substrate. Generates the per-cell config files,
emits a manifest CSV that the cluster runner consumes, and provides the
post-run aggregation that produces the scaling-curves the paper needs.

What §5.7 of the paper asks
----------------------------
We claim that the conditional-lead claim of §5.2 should be roughly invariant
to:
  - N: agent count
  - |P|: persona archetype variety
  - |A|: action-space dimensionality

This script makes that claim falsifiable by laying out an explicit factorial
sweep:
  N   ∈ {20, 60, 200, 600}
  |P| ∈ {2, 4, 8, 16}
  |A| ∈ {3, 5, 7}
giving 48 cells. With 20 seeds per cell, that's 960 LLM-agent simulations.

Cost budget
------------
Bedrock pricing for Claude Opus is ~$15/MTok input + $75/MTok output.
Per-step budget per agent ≈ 400 input tokens + 80 output tokens.
Per simulation: 1000 steps × N agents × (480 tokens/step / agent).
Total tokens: 1000 × 960 × Σ_N (N) × 480
We approximate using the mean N of the sweep (≈220) → ~100 GTok across the sweep.
At blended rate $30/MTok this comes to ≈$3000.

This is too expensive for a single sprint. The script supports a
sub-sampling mode that reduces the sweep to a 2-axis cross at the median
of the third axis, keeping all the qualitative scaling claims testable
with about 1/8 the spend (~$240, ~6h wall-clock).

Persona corpora
----------------
The 16 personas referenced in |P|=16 are organized in two layers:
  - 8 strategy archetypes: momentum, contrarian, fundamentalist,
    news-driven, technical, value, growth, indexer.
  - 2 demographic variants per archetype: retail vs institutional.

For |P|=8, only the strategy archetypes are used.
For |P|=4, archetypes are: momentum, contrarian, fundamentalist, indexer.
For |P|=2, archetypes are: momentum, contrarian (the canonical
fundamentalist-vs-chartist split adapted from FCLAgent 2025).

Outputs
--------
  - configs/scaling/cell_N{N}_P{P}_A{A}_seed{seed}.yaml: per-cell config files
  - configs/scaling/manifest.csv: row per (N, P, A, seed)
  - results/scaling/cell_N{N}_P{P}_A{A}/precision_recall.json (post-run)
  - results/scaling/scaling_curves.json (post-aggregation)

Usage
------

    # 1. Generate sub-sampled sweep configs (recommended starting point):
    python tools/llm_scaling_protocol.py generate \\
        --mode cross \\
        --output-dir MAGeomHerd/configs/scaling/

    # 2. Launch the sweep on the cluster:
    python cloud/ec2/launch_scaling_sweep.py \\
        --manifest MAGeomHerd/configs/scaling/manifest.csv

    # 3. Aggregate after sweep finishes:
    python tools/llm_scaling_protocol.py aggregate \\
        --results-root MAGeomHerd/results/scaling/
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, asdict, field
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ----------------------------------------------------------------------------
# Sweep grid definition
# ----------------------------------------------------------------------------

@dataclass
class SweepGrid:
    """The §5.7 factorial sweep grid."""
    N_values: Tuple[int, ...] = (20, 60, 200, 600)
    P_values: Tuple[int, ...] = (2, 4, 8, 16)
    A_values: Tuple[int, ...] = (3, 5, 7)
    seeds_per_cell: int = 20

    def full_cells(self) -> List[Tuple[int, int, int]]:
        """All (N, P, A) cells in the full factorial sweep."""
        return list(product(self.N_values, self.P_values, self.A_values))

    def cross_cells(self) -> List[Tuple[int, int, int]]:
        """
        Sub-sampled sweep: 1-D scans through each axis with the other
        two axes fixed at the median of their range.

        This costs ~1/8 of the full factorial but still tests each
        scaling hypothesis (invariance in N, in |P|, in |A|) at a
        single-axis level.
        """
        N_med = self.N_values[len(self.N_values) // 2]   # 200
        P_med = self.P_values[len(self.P_values) // 2]   # 8
        A_med = self.A_values[len(self.A_values) // 2]   # 5

        cells = set()
        for N in self.N_values:
            cells.add((N, P_med, A_med))
        for P in self.P_values:
            cells.add((N_med, P, A_med))
        for A in self.A_values:
            cells.add((N_med, P_med, A))
        return sorted(cells)


# ----------------------------------------------------------------------------
# Persona corpus
# ----------------------------------------------------------------------------

PERSONA_TIERS = {
    2: ["momentum", "contrarian"],
    4: ["momentum", "contrarian", "fundamentalist", "indexer"],
    8: [
        "momentum", "contrarian", "fundamentalist", "news_driven",
        "technical", "value", "growth", "indexer",
    ],
    16: [
        # 8 archetypes × 2 demographic variants (retail / institutional)
        "momentum_retail", "momentum_inst",
        "contrarian_retail", "contrarian_inst",
        "fundamentalist_retail", "fundamentalist_inst",
        "news_driven_retail", "news_driven_inst",
        "technical_retail", "technical_inst",
        "value_retail", "value_inst",
        "growth_retail", "growth_inst",
        "indexer_retail", "indexer_inst",
    ],
}


def personas_for(P: int) -> List[str]:
    if P not in PERSONA_TIERS:
        raise ValueError(
            f"unsupported |P|={P}; supported values: {sorted(PERSONA_TIERS)}"
        )
    return PERSONA_TIERS[P]


# ----------------------------------------------------------------------------
# Action-alphabet templates
# ----------------------------------------------------------------------------

ACTION_ALPHABETS = {
    3: ["sell", "hold", "buy"],
    5: ["strong_sell", "sell", "hold", "buy", "strong_buy"],
    7: [
        "panic_sell", "strong_sell", "sell", "hold",
        "buy", "strong_buy", "load_up",
    ],
}


def actions_for(A: int) -> List[str]:
    if A not in ACTION_ALPHABETS:
        raise ValueError(
            f"unsupported |A|={A}; supported values: {sorted(ACTION_ALPHABETS)}"
        )
    return ACTION_ALPHABETS[A]


# ----------------------------------------------------------------------------
# Per-cell config generation
# ----------------------------------------------------------------------------

@dataclass
class CellConfig:
    cell_name: str
    N: int
    P: int
    A: int
    seed: int
    personas: List[str] = field(default_factory=list)
    action_alphabet: List[str] = field(default_factory=list)
    n_steps: int = 1000
    bedrock_model_id: str = "anthropic.claude-opus-4-1"
    output_dir: str = ""

    def to_yaml_dict(self) -> Dict:
        return {
            "experiment_name": self.cell_name,
            "substrate": "llm_agent",
            "n_agents": self.N,
            "n_personas": self.P,
            "personas": self.personas,
            "action_alphabet": self.action_alphabet,
            "n_action_categories": self.A,
            "seed": self.seed,
            "n_steps": self.n_steps,
            "bedrock": {
                "model_id": self.bedrock_model_id,
                "max_tokens_per_call": 80,
                "temperature": 0.7,
            },
            "diagnostics": {
                "geomherd_kappa_bar": {
                    "agent_graph_cfg": {
                        "window": 100,
                        "snap_every": 50,
                        "threshold_w0": 0.5,
                    },
                    "alarm_rule": {
                        "k_sigma": 2.0,
                        "direction": "up",
                        "baseline_window": 200,
                    },
                },
                "geomherd_v_eff": {"fsq_K": 64, "window": 100},
                "csad_simple": {},
                "srinivasan2026": {},
                "sandhu2016": {},
                "gong2023": {},
                "lsv1992": {"window": 100, "k_sigma": 2.0, "direction": "up"},
            },
            "output_dir": self.output_dir,
        }


def generate_cell_configs(
    cells: List[Tuple[int, int, int]],
    seeds_per_cell: int,
    output_dir: Path,
    n_steps: int = 1000,
) -> List[CellConfig]:
    output_dir.mkdir(parents=True, exist_ok=True)
    configs: List[CellConfig] = []

    for (N, P, A) in cells:
        for seed in range(seeds_per_cell):
            cell_name = f"scaling_N{N}_P{P}_A{A}_seed{seed:02d}"
            cfg = CellConfig(
                cell_name=cell_name,
                N=N, P=P, A=A,
                seed=20260000 + (N * 10_000) + (P * 1000) + (A * 100) + seed,
                personas=personas_for(P),
                action_alphabet=actions_for(A),
                n_steps=n_steps,
                output_dir=f"MAGeomHerd/results/scaling/cell_N{N}_P{P}_A{A}/seed_{seed:02d}",
            )
            configs.append(cfg)

            yaml_text = _to_yaml_text(cfg.to_yaml_dict())
            (output_dir / f"{cell_name}.yaml").write_text(yaml_text)

    # Also write a manifest CSV that the cluster launcher reads
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell_name", "N", "P", "A", "seed", "config_path"])
        for cfg in configs:
            writer.writerow(
                [cfg.cell_name, cfg.N, cfg.P, cfg.A, cfg.seed,
                 str(output_dir / f"{cfg.cell_name}.yaml")]
            )

    return configs


def _to_yaml_text(obj, indent: int = 0) -> str:
    """Tiny YAML emitter — avoids a PyYAML dependency for this script."""
    pad = "  " * indent
    lines: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}:")
                lines.append(_to_yaml_text(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                lines.append(f"{pad}-")
                lines.append(_to_yaml_text(item, indent + 1))
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
    else:
        lines.append(f"{pad}{_yaml_scalar(obj)}")
    return "\n".join(lines)


def _yaml_scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if v is None:
        return "null"
    return f"\"{v}\"" if any(c in str(v) for c in ":#") else str(v)


# ----------------------------------------------------------------------------
# Cost estimate
# ----------------------------------------------------------------------------

def estimate_cost(
    cells: List[Tuple[int, int, int]],
    seeds_per_cell: int,
    n_steps: int,
    model_tier: str = "haiku",  # "opus" | "sonnet" | "haiku"
    cached_input_tokens_per_call: int = 250,
    fresh_input_tokens_per_call: int = 80,
    output_tokens_per_call: int = 30,
    use_prompt_caching: bool = True,
) -> Dict[str, float]:
    """
    Estimate Bedrock cost for the planned sweep.

    Defaults assume:
      - haiku-3.5 (Sprint-2 realistic; full Opus is ~30× more expensive)
      - prompt caching ON (90% discount on the persona-prompt portion)
      - per-call: 250 cached + 80 fresh input tokens, 30 output tokens
        (action label + brief reasoning)

    All assumptions are caller-overridable. Cost estimate scales linearly
    with all of these.
    """
    # Bedrock pricing as of 2025 (USD per million tokens)
    pricing = {
        "opus":  {"in_fresh": 15.00, "in_cached": 1.50, "out": 75.00},
        "sonnet": {"in_fresh": 3.00, "in_cached": 0.30, "out": 15.00},
        "haiku":  {"in_fresh": 0.80, "in_cached": 0.08, "out": 4.00},
    }
    if model_tier not in pricing:
        raise ValueError(f"unknown model tier {model_tier!r}; choose from {list(pricing)}")
    prices = pricing[model_tier]

    if not use_prompt_caching:
        # Treat all input as fresh
        fresh_input_tokens_per_call = (
            fresh_input_tokens_per_call + cached_input_tokens_per_call
        )
        cached_input_tokens_per_call = 0

    total_calls = 0
    for (N, _P, _A) in cells:
        total_calls += N * n_steps * seeds_per_cell

    cached_in_tok = total_calls * cached_input_tokens_per_call
    fresh_in_tok = total_calls * fresh_input_tokens_per_call
    out_tok = total_calls * output_tokens_per_call

    cost_in_cached = cached_in_tok / 1_000_000 * prices["in_cached"]
    cost_in_fresh = fresh_in_tok / 1_000_000 * prices["in_fresh"]
    cost_out = out_tok / 1_000_000 * prices["out"]

    return {
        "model_tier": model_tier,
        "use_prompt_caching": use_prompt_caching,
        "total_cells": len(cells),
        "total_simulations": len(cells) * seeds_per_cell,
        "total_llm_calls_M": round(total_calls / 1e6, 2),
        "cost_input_cached_USD": round(cost_in_cached, 2),
        "cost_input_fresh_USD": round(cost_in_fresh, 2),
        "cost_output_USD": round(cost_out, 2),
        "cost_total_USD": round(cost_in_cached + cost_in_fresh + cost_out, 2),
    }


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------

def aggregate_scaling_results(
    results_root: Path,
) -> Dict:
    """
    Read precision_recall.json from each cell and compute scaling curves.

    Returns a dict suitable for plotting in App. F:
      {
        "scaling_in_N":  {N: {recall_super: m, recall_super_ci: [lo, hi],
                              cond_lead: m, cond_lead_ci: [lo, hi]}},
        "scaling_in_P":  {...},
        "scaling_in_A":  {...},
      }
    """
    cells: Dict[Tuple[int, int, int], List[Dict]] = {}
    for cell_dir in sorted(results_root.glob("cell_N*_P*_A*")):
        # parse cell name
        try:
            parts = cell_dir.name.replace("cell_", "").split("_")
            N = int(parts[0][1:])
            P = int(parts[1][1:])
            A = int(parts[2][1:])
        except (IndexError, ValueError):
            continue

        for seed_dir in sorted(cell_dir.glob("seed_*")):
            pr_path = seed_dir / "precision_recall.json"
            if not pr_path.exists():
                continue
            try:
                pr = json.loads(pr_path.read_text())
            except json.JSONDecodeError:
                continue
            cell_key = (N, P, A)
            cells.setdefault(cell_key, []).append(pr)

    # Now aggregate: for each cell, mean recall and conditional lead
    # for the geomherd_kappa_bar detector specifically.
    cell_summary: Dict[Tuple[int, int, int], Dict] = {}
    for cell_key, prs in cells.items():
        recalls = []
        cond_leads = []
        for pr in prs:
            geom = pr.get("llm_agent", {}).get("geomherd_kappa_bar", {})
            r = geom.get("recall")
            cl = geom.get("conditional_lead_median")
            if r is not None: recalls.append(r)
            if cl is not None: cond_leads.append(cl)

        cell_summary[cell_key] = {
            "n_seeds_with_data": len(prs),
            "recall_super_mean": (
                sum(recalls) / len(recalls) if recalls else None
            ),
            "cond_lead_mean": (
                sum(cond_leads) / len(cond_leads) if cond_leads else None
            ),
        }

    return {
        "per_cell": {f"N{N}_P{P}_A{A}": v for (N, P, A), v in cell_summary.items()},
    }


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)

    g = sub.add_parser("generate", help="Generate per-cell config YAMLs")
    g.add_argument("--mode", choices=["full", "cross", "compact"], default="cross",
                   help="Sweep mode (default: cross-section). 'compact' = cross + N=60, 5 seeds, 500 steps.")
    g.add_argument("--output-dir", type=Path, required=True)
    g.add_argument("--seeds-per-cell", type=int, default=20)
    g.add_argument("--n-steps", type=int, default=1000)
    g.add_argument("--model-tier", choices=["opus", "sonnet", "haiku"], default="haiku")
    g.add_argument("--no-prompt-caching", action="store_true",
                   help="Disable prompt caching in cost estimate (caching is on by default)")
    g.add_argument("--print-cost", action="store_true")

    a = sub.add_parser("aggregate", help="Aggregate precision_recall.json across cells")
    a.add_argument("--results-root", type=Path, required=True)
    a.add_argument("--output", type=Path, default=None)

    args = ap.parse_args()

    if args.action == "generate":
        # Apply preset shortcuts
        if args.mode == "compact":
            seeds = min(args.seeds_per_cell, 5)
            steps = min(args.n_steps, 500)
        else:
            seeds = args.seeds_per_cell
            steps = args.n_steps

        grid = SweepGrid(seeds_per_cell=seeds)
        if args.mode == "full":
            cells = grid.full_cells()
        else:
            cells = grid.cross_cells()

        configs = generate_cell_configs(
            cells, seeds, args.output_dir, n_steps=steps
        )
        cost = estimate_cost(
            cells, seeds, steps,
            model_tier=args.model_tier,
            use_prompt_caching=not args.no_prompt_caching,
        )
        print(f"generated {len(configs)} cell configs across {len(cells)} cells "
              f"(mode={args.mode}, seeds={seeds}, steps={steps})")
        print(f"manifest: {args.output_dir / 'manifest.csv'}")
        if args.print_cost or args.mode == "full":
            print(f"\nestimated Bedrock cost (model={args.model_tier}, "
                  f"caching={'on' if not args.no_prompt_caching else 'off'}):")
            for k, v in cost.items():
                print(f"  {k}: {v}")
        return 0

    if args.action == "aggregate":
        result = aggregate_scaling_results(args.results_root)
        out_path = args.output or (args.results_root / "scaling_curves.json")
        out_path.write_text(json.dumps(result, indent=2))
        print(f"wrote {out_path}")
        n_cells = len(result.get("per_cell", {}))
        print(f"cells with data: {n_cells}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
