# E13 -- Vicsek transfer test: AUROC at polarization event.


## Description
Vicsek transfer test: AUROC at polarization event.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E13_vicsek_transfer/run.py             # full
python experiments/E13_vicsek_transfer/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E13_vicsek_transfer/per_trajectory.csv`
- `results/E13_vicsek_transfer/lead_times_summary.json`
- `results/E13_vicsek_transfer/paired_bootstrap.json`
- `paper/auto/e13_macros.tex`

## Wall clock
~30 min.

## Paper claim served
Result 3, abstract Vicsek AUROC 0.99.
