# E06 -- Ablations: cosine edges, window 50/200, Sinkhorn, no-sign-decomp, alt detectors.


## Description
Ablations: cosine edges, window 50/200, Sinkhorn, no-sign-decomp, alt detectors.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E06_ablations/run.py             # full
python experiments/E06_ablations/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E06_ablations/per_trajectory.csv`
- `results/E06_ablations/lead_times_summary.json`
- `results/E06_ablations/paired_bootstrap.json`
- `paper/auto/e06_macros.tex`

## Wall clock
~3 hours on 32 cores.

## Paper claim served
Table 4 (decomposed ablation)
