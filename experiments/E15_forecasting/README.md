# E15 -- Forecasting head: AdaLN-Zero curvature conditioning.


## Description
Forecasting head: AdaLN-Zero curvature conditioning.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E15_forecasting/run.py             # full
python experiments/E15_forecasting/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E15_forecasting/per_trajectory.csv`
- `results/E15_forecasting/lead_times_summary.json`
- `results/E15_forecasting/paired_bootstrap.json`
- `paper/auto/e15_macros.tex`

## Wall clock
~4 hours training.

## Paper claim served
Result 3 (Fig 5).
