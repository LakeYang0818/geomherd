# E05 -- Calibration sweep over (k_sigma, h_sigma) on CWS replay.


## Description
Calibration sweep over (k_sigma, h_sigma) on CWS replay.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E05_calibration_sweep/run.py             # full
python experiments/E05_calibration_sweep/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E05_calibration_sweep/per_trajectory.csv`
- `results/E05_calibration_sweep/lead_times_summary.json`
- `results/E05_calibration_sweep/paired_bootstrap.json`
- `paper/auto/e05_macros.tex`

## Wall clock
30 min via E01 trace cache.

## Paper claim served
Appendix D Table 8 calibration sweep
