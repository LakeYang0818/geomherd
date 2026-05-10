# E10 -- REBUTTAL: sweep kappa_plus and kappa_minus thresholds for sign decomposition.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: sweep kappa_plus and kappa_minus thresholds for sign decomposition.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E10_sign_threshold_sensitivity/run.py             # full
python experiments/E10_sign_threshold_sensitivity/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E10_sign_threshold_sensitivity/per_trajectory.csv`
- `results/E10_sign_threshold_sensitivity/lead_times_summary.json`
- `results/E10_sign_threshold_sensitivity/paired_bootstrap.json`
- `paper/auto/e10_macros.tex`

## Wall clock
~1 hour via E01 cache.

## Paper claim served
REBUTTAL: addresses S2.4 (magic numbers). New App entry.
