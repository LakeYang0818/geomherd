# E20 -- REBUTTAL: Augmented Forman-Ricci 3 (AFR-3) head-to-head vs ORC.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: Augmented Forman-Ricci 3 (AFR-3) head-to-head vs ORC.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E20_afr3_vs_orc/run.py             # full
python experiments/E20_afr3_vs_orc/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E20_afr3_vs_orc/per_trajectory.csv`
- `results/E20_afr3_vs_orc/lead_times_summary.json`
- `results/E20_afr3_vs_orc/paired_bootstrap.json`
- `paper/auto/e20_macros.tex`

## Wall clock
~30 min via E01 cache.

## Paper claim served
REBUTTAL: addresses 'Why ORC and not Forman?' question.
