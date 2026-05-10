# E11 -- REBUTTAL: AA-MI tessera2026 detector sweep over (k_sigma, edge_weight).

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: AA-MI tessera2026 detector sweep over (k_sigma, edge_weight).

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E11_aa_mi_sweep/run.py             # full
python experiments/E11_aa_mi_sweep/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E11_aa_mi_sweep/per_trajectory.csv`
- `results/E11_aa_mi_sweep/lead_times_summary.json`
- `results/E11_aa_mi_sweep/paired_bootstrap.json`
- `paper/auto/e11_macros.tex`

## Wall clock
~2 hours via E01 cache.

## Paper claim served
REBUTTAL: addresses S2.1 (AA-MI 100% degenerate).
