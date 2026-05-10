# E08 -- REBUTTAL: pooled augmented CCK with seed-clustered Liang-Zeger SE.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: pooled augmented CCK with seed-clustered Liang-Zeger SE.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E08_augmented_cck_pooled/run.py             # full
python experiments/E08_augmented_cck_pooled/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E08_augmented_cck_pooled/per_trajectory.csv`
- `results/E08_augmented_cck_pooled/lead_times_summary.json`
- `results/E08_augmented_cck_pooled/paired_bootstrap.json`
- `paper/auto/e08_macros.tex`

## Wall clock
~5 min.

## Paper claim served
REBUTTAL: addresses S1.2 (0/240 seeds significant). New row in App F.
