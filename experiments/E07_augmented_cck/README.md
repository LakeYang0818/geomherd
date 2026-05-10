# E07 -- Augmented CCK regression per seed with Newey-West HAC SE.


## Description
Augmented CCK regression per seed with Newey-West HAC SE.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E07_augmented_cck/run.py             # full
python experiments/E07_augmented_cck/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E07_augmented_cck/per_trajectory.csv`
- `results/E07_augmented_cck/lead_times_summary.json`
- `results/E07_augmented_cck/paired_bootstrap.json`
- `paper/auto/e07_macros.tex`

## Wall clock
~5 min.

## Paper claim served
Result 2 (gammaThreeMedian, gammaThreeFracSig) — read from trace cache
