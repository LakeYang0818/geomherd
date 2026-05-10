# E01 — Lead time on CWS, precision-oriented

## Question
Does the GeomHerd kappa-pos-mean alarm at the FAR-controlled operating
point yield a longer lead time than price-correlation-graph baselines on
the CWS replay set, conditional on co-firing?

## Inputs
Cividino-Sornette ABM at N=66, 5 sweep values of kappa/kappa_c, 80 seeds
per value (400 trajectories total).

## Method
- Agent graph: action_corr / binary, window=100, threshold=0.5
- Curvature: Ollivier-Ricci, exact LP-W1
- Signal: kappa_pos_mean(t) over edges with kappa > 0.1
- Detector: one-sided CUSUM(direction=up, k_sigma=2.0, h_sigma=4.0)
- Baselines: CSAD-CCK, Sandhu, Srinivasan, Lap-CSAD
- Paired-bootstrap median lead vs each baseline on co-firing trajectories.

## Run

```bash
python experiments/E01_lead_time_cws/run.py             # full
python experiments/E01_lead_time_cws/run.py --smoke    # quick
```

## Outputs
- `results/E01_lead_time_cws/per_trajectory.csv`
- `results/E01_lead_time_cws/lead_times_summary.json`
- `results/E01_lead_time_cws/paired_bootstrap.json`
- `results/E01_lead_time_cws/paired_bootstrap.csv`
- `results/E01_lead_time_cws/per_method_summary.csv`
- `paper/auto/e01_macros.tex` (with `.provenance.json` sidecar)

## Wall clock
Approximately 25 minutes on a c7i.16xlarge (full re-run); under a minute
when reading the migrated v34d trace cache.

## Paper claim served
Table 2 (precision-oriented row); Table 1 v34d paired-bootstrap rows;
abstract's "median 178 steps" if precision-oriented operating point.

## Replaces (legacy)
`results/E1_v34d_cws_binary/`
