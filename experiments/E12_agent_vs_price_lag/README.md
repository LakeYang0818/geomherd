# E12 -- REBUTTAL: replaces unsourced agentLeadPriceSteps=40 placeholder.

**REBUTTAL EXPERIMENT** — see CHANGELOG.md.


## Description
REBUTTAL: replaces unsourced agentLeadPriceSteps=40 placeholder.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E12_agent_vs_price_lag/run.py             # full
python experiments/E12_agent_vs_price_lag/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E12_agent_vs_price_lag/per_trajectory.csv`
- `results/E12_agent_vs_price_lag/lead_times_summary.json`
- `results/E12_agent_vs_price_lag/paired_bootstrap.json`
- `paper/auto/e12_macros.tex`

## Wall clock
~10 min via E01 cache.

## Paper claim served
REBUTTAL: produces agentLeadPriceSteps macro from real co-firing pairs.
