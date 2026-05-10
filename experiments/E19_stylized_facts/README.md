# E19 -- Stylized facts on CWS substrate: tail index, vol-ACF slope, kurtosis.


## Description
Stylized facts on CWS substrate: tail index, vol-ACF slope, kurtosis.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E19_stylized_facts/run.py             # full
python experiments/E19_stylized_facts/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E19_stylized_facts/per_trajectory.csv`
- `results/E19_stylized_facts/lead_times_summary.json`
- `results/E19_stylized_facts/paired_bootstrap.json`
- `paper/auto/e19_macros.tex`

## Wall clock
~10 min.

## Paper claim served
stylized_facts_macros.tex
