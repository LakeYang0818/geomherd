# E03 -- Lead time on LLM-agent substrate. Cache-replay only.


## Description
Lead time on LLM-agent substrate. Cache-replay only.

## Method
See `config.yaml` for the full alarm rule. The pipeline is the standard
GeomHerd workflow: substrate -> agent_graph_trajectory -> sign decomposition
-> CUSUM detector -> baselines -> paired-bootstrap.

## Run
```bash
python experiments/E03_lead_time_llm/run.py             # full
python experiments/E03_lead_time_llm/run.py --smoke    # quick (4 seeds, T=200)
```

## Outputs
- `results/E03_lead_time_llm/per_trajectory.csv`
- `results/E03_lead_time_llm/lead_times_summary.json`
- `results/E03_lead_time_llm/paired_bootstrap.json`
- `paper/auto/e03_macros.tex`

## Wall clock
30 min cache-replay; up to 24h cache-warm.

## Paper claim served
tab_lead_time LLM row (currently N/A in submitted paper)
