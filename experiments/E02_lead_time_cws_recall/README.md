# E02 — Lead time on CWS, recall-oriented (NEW REBUTTAL)

## Question
At the recall-oriented operating point used for the abstract's 272-step
claim, what is the paired-bootstrap lead difference vs each
price-graph baseline, with n_paired >= 30?

## Why new
The submitted Table 2 row at the precision-oriented operating point has
paired-bootstrap n=6-9, which Reviewer S1.1 flagged as too small. By
loosening CUSUM to `(k_sigma=0.5, h_sigma=2.0)`, recall jumps to ~0.5
and the number of co-firing trajectories per baseline grows to 30-80.

## Method
Same as E01 in every respect except the CUSUM thresholds. Importantly,
the substrate seeds and trajectories are identical to E01; the alarm
rule is the only delta. This makes the recall-vs-precision row a
fair comparison.

## Outputs
- `results/E02_lead_time_cws_recall/per_trajectory.csv`
- `results/E02_lead_time_cws_recall/lead_times_summary.json`
- `results/E02_lead_time_cws_recall/paired_bootstrap.json`
- `paper/auto/e02_macros.tex`

## Wall clock
~25 minutes full re-run; under a minute via E01 trace cache.

## Paper claim served
REBUTTAL: directly addresses Reviewer S1.1 ("n=6-9 too small") by
providing parallel paired-bootstrap rows with n>=30. New row in Table 2
under the heading "Recall-oriented (rebuttal)".

## Preconditions
None — independent ABM run. Optionally reads E01 trace cache.
