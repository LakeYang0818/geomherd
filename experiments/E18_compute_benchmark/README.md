# E18 -- REBUTTAL: per-cell wall-clock for App C runtime table.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: per-cell wall-clock for App C runtime table.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E18_compute_benchmark/run.py             # full
python experiments/E18_compute_benchmark/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E18_compute_benchmark/per_trajectory.csv`
- `results/E18_compute_benchmark/lead_times_summary.json`
- `results/E18_compute_benchmark/paired_bootstrap.json`
- `paper/auto/e18_macros.tex`

## Wall clock
~2 hours.

## Paper claim served
REBUTTAL: addresses S3 (compute table missing). New App C.
