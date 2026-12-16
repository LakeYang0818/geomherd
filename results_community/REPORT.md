# Does curvature beat density once agents form communities?

Follow-up study to the AAAI-27 paper *Curvature Precedes Price* (submission 3231). It
changes nothing in the camera-ready. Code: `scripts/community_study.py`. Every number
below is in `TABLES.md`, which `summarise` writes from the CSV and JSON files in this folder,
or in the file named beside it.

## Answer

**No, not on this design.** The planned test asked whether, in the most modular arm,
adding κ̄_OR to graph density raises the held-out pre-event AUROC, with a 95% CI above 0.
It does not:

* Increment: **−0.014 [−0.187, 0.050]** (`density_increment.csv`, high, kappa_bar).
* Moderate arm: 0.007 [−0.060, 0.057].
* Hop-metric variant and κ̄⁺: every interval includes zero in every arm.
* Difference from mean field: high −0.050 [−0.229, 0.065]; moderate −0.029 [−0.121, 0.073].

Communities make κ̄ follow density more closely, not less:

* Correlation of κ̄ with density across runs: 0.71 (mean field), 0.83 (moderate), 0.88 (high).
* Residual AUROC of κ̄ after density is regressed out: 0.613 [0.537, 0.685], 0.546 [0.413, 0.673], 0.474 [0.390, 0.567].

## Design

The model is CWS, run exactly as in the paper's headline design (`experiments/E23_community_structure/config.yaml`, a copy
of `E02 config_submission.yaml`). The only change is the coupling network: under mean field
each agent hears the whole population, while a block arm gives it 4 planted communities. Each
arm sweeps κ/κ_c ∈ {0.6, 0.8, 1.2, 1.8, 2.4} with 40 new seeds per level (80–119), so 200
runs per arm and 600 in all. Every signal is scored up to the global herding event, or up to
a time-matched pseudo-cut on runs without one, using the paper's own evaluation functions.

| arm | p_in / p_out | imitation | Newman Q of the coupling graph | neighbours within / across | events (of 200) | below-threshold runs that tip |
|---|---|---|---|---|---|---|
| mean field | – | 0 | 0 | – | 103 | 0 of 80 |
| moderate | 0.5 / 0.01 | 0.02 | 0.687 (sd 0.014) | 7.8 / 0.51 | 170 | 55 of 80 |
| high | 1.0 / 0.01 | 0.01 | 0.717 (sd 0.007) | 15.5 / 0.51 | 109 | 18 of 80 |

The names "moderate" and "high" come from the pilot's rule, which ranks settings by
the planted contrast (p_in − p_out)/(p_in + p_out): 0.96 for moderate, 0.98 for high. By Newman
modularity the two arms are close (0.69 vs 0.72). What actually separates them is how densely
each community is wired (7.8 vs 15.5 neighbours inside it) and the imitation rate. So the two
arms are two community settings, not a dose–response in modularity.

## Results

**1. Every agent-side detector scores lower with communities** (Figure 1; `community_metrics.csv`).
Pre-event AUROC in mean field / moderate / high:

| signal | mean field | moderate | high |
|---|---|---|---|
| κ̄ | 0.791 [0.723, 0.853] | 0.685 [0.568, 0.796] | 0.570 [0.485, 0.655] |
| graph density | 0.798 [0.731, 0.860] | 0.678 [0.547, 0.788] | 0.600 [0.519, 0.683] |
| order-parameter oracle | 0.775 | 0.681 | 0.663 |

The same holds for the hop variant, κ̄⁺, action collision and β₋. In the moderate arm the
intervals are wide and overlap the mean-field ones.

Part of the mean-field AUROC comes from the coupling level itself: no run below threshold
reaches the event there. Within one coupling level (exploratory; `within_level_auroc.csv`):

* κ̄ never clearly beats density.
* Mean field, κ/κ_c = 1.2: κ̄ 0.864, density 0.908.
* High arm: density is above κ̄ at every level.
* Moderate arm, levels 0.6 and 0.8: κ̄ edges density, 0.746 vs 0.728 and 0.745 vs 0.740.

**2. The price side stays near chance in every arm.** The price-graph detectors (Sandhu ORC,
Srinivasan Ricci flow, the Laplacian-energy measure of Huang et al.), CSAD, LSV, Scheffer and
AA-MI score between 0.40 and 0.60. The exceptions:

* Jiang (co-exceedance ORC): 0.601 [0.519, 0.687] in the high arm, but 0.397 [0.290, 0.504] in the moderate arm.
* AA-MI in the high arm: 0.355 [0.282, 0.434], which points the wrong way.

**3. Curvature adds nothing beyond density** (Figure 2): see the Answer section.

**4. κ̄ still fires before the price side on the same event** (`paired_lead.csv`). This uses
supercritical runs with an event where both alarms fire before it, the paper's filters. The
κ̄ alarm precedes the earliest price-side alarm in every arm:

* Median lead: 10 steps [0, 20] in each arm.
* Paired events: 60 / 61 / 72.
* Sign-flip permutation p on the mean lag: 0.024 / 0.020 / 0.012.

Density's lead has the same median, but its p rises from 0.001 (mean field) to 0.25 and
0.59 in the community arms. This was not a planned comparison, and the medians are
identical. Treat it as something to test, not a finding.

**5. Detection at fixed false-alarm budgets is hard to read in the community arms.**
Thresholds come from even-seed negatives, meaning below-threshold runs that never tip.

* Calibration / evaluation negatives: mean field 40 / 40, high 34 / 28, moderate 12 / 13.
* The moderate arm cannot hold a 10% budget: realised FAR is 0.273 for κ̄ and density.
* At the 10% budget in mean field: κ̄ recall 0.32 [0.21, 0.46] at FAR 0.028, mean lead 51 steps; density recall 0.38 at FAR 0.056, mean lead 65 steps.
* High arm: κ̄ recall 0.24 at FAR 0.20; density recall 0.19 at FAR 0.04.

At the recall-oriented point (k, h) = (0.5, 2.0), κ̄ recall is 0.89 / 0.69 / 0.90. Its
false-alarm rate before the pseudo-cut is 0.68 / 0.72 / 0.85. That rate counts only alarms
before the pseudo-cut, so it is lower than the paper's whole-run FAR and not comparable with it.

**6. Edges across communities stay less curved, and both kinds rise into the event**
(Figure 3, exploratory; 74 moderate and 63 high runs observed over the full last 300 steps).

* Within-community edges: about 0.29 to 0.34. Cross-community edges: 0.21 to 0.28.
* The gap is at least 0.06 at every 10-step bin (smallest: 0.060 high, 0.067 moderate).
* Scored as detectors, the within and between means add nothing to density either: high-arm increments 0.012 [−0.160, 0.073] and −0.018 [−0.189, 0.086].

**Mean field on new seeds compared with the paper.** The ranking reproduces: κ̄ 0.79 vs
density 0.80 here, against 0.72 vs 0.78 in the paper's frozen panel on seeds 0–79
(`results_camera_ready/discrimination.csv`, `density_control.json`).

* Held-out increment: still not above zero, 0.036 [−0.053, 0.099] (paper: −0.004).
* Residual AUROC: 0.613 [0.537, 0.685] here, against 0.51 in the paper.

So on these 168 runs κ̄ keeps some ranking information after density is regressed out, but
that information does not survive held-out prediction. This changes nothing in the paper's
claims.

## What this means for a follow-up paper

On the paper's agreement graph, community structure does not open a gap between curvature
and density. The most likely reason is that the graph barely sees the communities: in the
pilot, same-community pairs were told apart from cross-community pairs at an AUROC of only
0.70 to 0.72, and the curvature summaries average over all edges. Three changes would give
geometry a fairer test. Each one exists in the code but has not been run here:

1. **Build the graph from who copies whom, not from agreement.** The imitation kernel
   (`_agreement_imitation`, locked by `tests/unit/test_cws_modular.py`) detects a one-step
   copy that the binary agreement window misses.
2. **Score local events.** The simulator already emits `first_block` and `spread` event
   kinds. A herd that starts inside one community is where structure should matter, and this
   study scored only global alignment.
3. **Use the per-snapshot sufficiency test of the rb1 gate** instead of one score per run. It
   has more power at the same number of runs.

## Limits

* 40 seeds per level. The increment intervals are 0.08 to 0.28 AUROC wide, so an effect of a
  few AUROC points would not be visible.
* Only 25 negatives in the moderate arm, so its matched-budget numbers do not hold their budget.
* Only global events were scored, which was the plan.
* The community arms need an imitation channel (0.01–0.02) for the communities to show in
  behaviour at all, and that channel also changes the dynamics: below-threshold runs tip.
* The mean-field seeds 80–119 overlap the range used by `scripts/replicate_new_seeds.py`
  (80–159). The two analyses should not be pooled as independent evidence.

## Record

* **Plan** (`PLAN.json`): written before the first scored run. It holds the arms, seeds,
  metrics, primary test and the commitment to report the outcome either way.
* **Amendment 1**, made before any score was computed: false-alarm negatives are
  below-threshold runs that never reach the event. In mean field this is identical to the
  paper's definition, since no such run tipped.
* **Pilot** (scored no detector):
  * The approved grid (p_in 0.25; p_out 0.01/0.02/0.05; imitation 0/0.05/0.10) had no
    passing setting (`pilot_approved_grid.csv`). Without imitation, communities stayed
    invisible (visibility AUROC 0.52 to 0.58). Visibility reached 0.70 only at imitation 0.10
    with p_out 0.01, and there only 8% of supercritical runs reached the event late enough.
  * At your request the grid was widened (p_in 0.25/0.5/1.0, p_out 0.01/0.02, imitation
    0/0.01/0.02) under the same rule (`pilot.csv`).
  * One exploratory pass of the wider grid had been run before that choice
    (`pilot_exploratory.csv`). The official pilot reproduced it exactly.
* **Changes after the first scoring pass**, none of which moved a number:
  * The recall-point FAR column was renamed to "pre-cut" when I noticed the series end at
    the cut.
  * Sample-size columns and the within-level table were added.
  * Figure 3 was restricted to runs observed over the full window, after the unbalanced
    version showed a sawtooth caused by runs entering at different times.
  * `density_increment.csv` came out byte-identical on the re-run.
* **Checks:**
  * The runner reproduces the paper's pre-event scores on 5 frozen runs for all 15 signals
    (`check.csv`).
  * Three runs recomputed from scratch (one per arm) match the saved files exactly.
  * Unit tests for the arm rule, the negatives, the density test and the coupling statistics
    (`tests/unit/test_community_study.py`, 6 tests). The repo's full suite passes: 112 passed,
    1 skipped.
  * The released camera-ready code, with this study unpacked on top, re-scores the saved runs
    to the same tables. The largest difference in any CSV value is 2e-16, from a different
    numpy/scikit-learn build.
  * Each figure was checked by eye and for text size and overlap at one-column width.

## Files

| file | contents |
|---|---|
| `TABLES.md` | every table of the study |
| `community_metrics.csv` | per arm and detector: pre-event AUROC, recall/FAR/lead at budgets 0.05/0.10/0.20, the recall-oriented point |
| `density_increment.csv` | residual AUROC and held-out increment per arm, and the between-arm differences |
| `paired_lead.csv`, `within_level_auroc.csv`, `within_between.csv` | same-event lead, within-level AUROC, edge curvature within and across communities |
| `per_trajectory.csv`, `runs/<arm>/*.npz` | per-run scores and series; `make community-summary` rebuilds everything from these |
| `figures/fig_community_slate.pdf` | Figure 1: pre-event AUROC of every detector by arm |
| `figures/fig_community_increment.pdf` | Figure 2: gain over density, held out |
| `figures/fig_community_within_between.pdf` | Figure 3: edge statistic within and across communities before the event |
| `PLAN.json`, `arms.json`, `pilot*.csv`, `cuts_*.json`, `check.csv` | plan, arm choice, pilot history, cuts, self-check |

### Figure captions

**Figure 1.** Pre-event AUROC (95% bootstrap CI) of agent-side signals (above the line) and
price- and return-side detectors (below) under mean-field coupling and two four-community
coupling networks (Newman Q 0.69 and 0.72). 200 runs per arm: 5 coupling levels × 40 seeds.
Label: the run reaches the global herding event. Scores stop at the event, or at a
time-matched pseudo-cut on runs without one.

**Figure 2.** Held-out gain in pre-event AUROC from adding a curvature summary to graph
density. Logistic fit on even seeds, scored on odd seeds. 95% CIs from 2000 bootstrap refits.
Runs: those that reach the event, plus below-threshold runs that never do (168, 150 and 159 per arm).

**Figure 3.** Mean edge statistic on agreement-graph edges inside one planted community (solid)
and across two (dashed), over the last 300 steps before the event. Only runs observed at every
10-step bin are included (74 moderate, 63 high). Bands are ±1.96 standard errors across runs.
