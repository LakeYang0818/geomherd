# E16 -- REBUTTAL: paired-bootstrap MAE differences from E15.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: paired-bootstrap MAE differences from E15.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E16_forecasting_paired/run.py             # full
python experiments/E16_forecasting_paired/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E16_forecasting_paired/per_trajectory.csv`
- `results/E16_forecasting_paired/lead_times_summary.json`
- `results/E16_forecasting_paired/paired_bootstrap.json`
- `paper/auto/e16_macros.tex`

## Wall clock
~10 min reading E15 outputs.

## Paper claim served
REBUTTAL: addresses S2.3 (no paired test on forecasting MAE).
