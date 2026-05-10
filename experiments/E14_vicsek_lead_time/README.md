# E14 -- REBUTTAL: Vicsek lead-time with Vicsek-specific CUSUM calibration.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: Vicsek lead-time with Vicsek-specific CUSUM calibration.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E14_vicsek_lead_time/run.py             # full
python experiments/E14_vicsek_lead_time/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E14_vicsek_lead_time/per_trajectory.csv`
- `results/E14_vicsek_lead_time/lead_times_summary.json`
- `results/E14_vicsek_lead_time/paired_bootstrap.json`
- `paper/auto/e14_macros.tex`

## Wall clock
~30 min.

## Paper claim served
REBUTTAL: addresses S2.2 (CWS lead vs Vicsek AUROC apples/oranges).
