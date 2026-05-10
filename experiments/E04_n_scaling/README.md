# E04 -- N-scaling: N=66, 200, 500. Reads sub-configs from per-N YAML files.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
N-scaling: N=66, 200, 500. Reads sub-configs from per-N YAML files.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E04_n_scaling/run.py             # full
python experiments/E04_n_scaling/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E04_n_scaling/per_trajectory.csv`
- `results/E04_n_scaling/lead_times_summary.json`
- `results/E04_n_scaling/paired_bootstrap.json`
- `paper/auto/e04_macros.tex`

## Wall clock
N=66: 5min, N=200 LP: 15min, N=500 LP: 1.5-3hr.

## Paper claim served
n_scaling_macros.tex N=200 and N=500 currently n/a
