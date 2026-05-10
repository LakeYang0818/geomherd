# E17 -- Real-data 13F retrospective on 3 stress episodes.


## Description
Real-data 13F retrospective on 3 stress episodes.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E17_realdata_retrospective/run.py             # full
python experiments/E17_realdata_retrospective/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E17_realdata_retrospective/per_trajectory.csv`
- `results/E17_realdata_retrospective/lead_times_summary.json`
- `results/E17_realdata_retrospective/paired_bootstrap.json`
- `paper/auto/e17_macros.tex`

## Wall clock
~30 min.

## Paper claim served
App I qualitative panel.
