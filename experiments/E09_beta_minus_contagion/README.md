# E09 -- Beta-minus contagion-bridge detector: CUSUM(up) + Kendall-tau slope.


## Description
Beta-minus contagion-bridge detector: CUSUM(up) + Kendall-tau slope.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E09_beta_minus_contagion/run.py             # full
python experiments/E09_beta_minus_contagion/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E09_beta_minus_contagion/per_trajectory.csv`
- `results/E09_beta_minus_contagion/lead_times_summary.json`
- `results/E09_beta_minus_contagion/paired_bootstrap.json`
- `paper/auto/e09_macros.tex`

## Wall clock
~10 min via E01 cache.

## Paper claim served
Table 2 last block; abstract beta_minus claim.
