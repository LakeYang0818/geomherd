# GeomHerd: Current State, Results and Direction

**Replaces the whole of `CURRENT_CODEBASE/`** (`README.md`, `MODEL_GOALS.md`, `GOLDEN_GUIDE.md`, `PACKAGE_README.md`, `PATCH_README.md`, `wo7_gate_edits.md`, `directory.txt`). Those six documents were written at six different points in the audit and they disagree with each other: the README advertises numbers that the model-goals document withdrew, and the golden guide supersedes the model-goals document in turn. This file is the single reconciled state.

Companion document: `GEOMHERD_PROPOSAL_ROADMAP.md` carries the programme, the module stack and the use cases. This file carries what has been built, what it measured, and where that leads.

**Evidence base.** Cache tranche `ea157f31545d3223`: 800 trajectories, 33 signals, schema `wo4.1`, 419 with a realised event. Snapshot stride 20, baseline window 8 snapshots at a 150-step baseline and 18 at 350. The headline experiments in the manuscript run on a separate 400-trajectory replay set (240 supercritical, 160 subcritical, 214 events).

**Provenance tags**, used throughout because three kinds of number appear here and they are not interchangeable:

| tag | meaning |
|---|---|
| `[cache]` | measured on the 800-trajectory cache by a gate in this repository |
| `[exp]` | measured by a numbered experiment on the 400-trajectory replay set |
| `[sim]` | measured by re-simulating the substrate directly, no cache involved |
| `[synth]` | measured on synthetic data with a known ground truth, to validate a statistic |
| `[inferred]` | follows from the above by argument, not measured directly |

---

## 0. Executive read

The instrument is built, it works, and it has been audited harder than most published detectors. Nine audit gates have been run against it, six of them against its own headline result, and the result that survives is smaller and more interesting than the one the manuscript defends.

Five sentences:

1. The agent-action graph is a real early-warning substrate: it dominates every price-correlation-graph comparator at every matched false-alarm budget, and it does so by firing on trajectories the price detectors miss entirely `[cache]`.
2. It does not beat the free statistics of its own graph, at any budget, at either of two independent runway designs, under a pre-registration written before the runs `[cache]`.
3. The reason is a property of the substrate rather than of the detector: the population is exchangeable and the target is a global scalar, so edge count is a near-sufficient statistic for the label and curvature is a lossier readout of the same quantity `[sim, inferred]`.
4. Conditioning on the free family collapses every channel from roughly 0.95 to 0.50 to 0.58 discrimination, and what remains, after a calibrated null, a flexible control basis, an index-controlled design and a time-matched sample, is five curvature channels adding 0.001 to 0.009 out-of-fold at snapshot level: real, small, and both halves belong in the same sentence `[cache]`.
5. Two thirds to three quarters of the original apparent increment was a collider in the sampling window, caught late and by the project itself.

**The one claim that is defensible today, in full:**

> The agent-interaction graph is an early-warning substrate that price-correlation graphs are not: every agent-graph statistic dominates every price-graph comparator at every matched false-alarm budget, as a coverage win rather than a lead. Among agent-graph statistics, Ollivier-Ricci curvature adds a small out-of-fold increment over the free structural family at snapshot level, surviving a calibrated null, a flexible control basis and two independent repairs of a sampling collider. The negative-curvature channel moves opposite to the contagion intuition: on this substrate coordination dissolves bridge structure rather than thickening it, established label-free on pre-baseline data.

Everything below is the support for that paragraph and the record of what had to be given up to reach it.

---

## 1. What is built

### 1.1 Pipeline

```
substrate -> action stream -> agent graph -> curvature -> CACHE -> detectors -> tables
                                                            ^
                                              the only expensive step
```

Geometry is computed once per (sweep value, seed) and cached. Every experiment, operating point and table is a cheap functional of that cache. The cache key hashes the substrate, the graph kernel, the curvature settings and, since the fourth work order, the signal schema, but deliberately not the detector settings, so a detector sweep costs seconds rather than hours.

### 1.2 Repository map

| path | contents |
|---|---|
| `geomherd/geometry/` | transport, Ollivier-Ricci, agent graph, correlation graph, sign decomposition, Ricci flow, components, CSAD bridge |
| `geomherd/substrates/` | continuous-spin market, flocking model, real-data adapter |
| `geomherd/detectors/` | CUSUM, Kendall-tau, z-score, EWMA, Scheffer critical-slowing-down, composite |
| `geomherd/baselines/` | comparators behind a declarative registry |
| `geomherd/statistics/` | bootstrap, exact permutation, Holm, AUROC, HAC and cluster-robust standard errors |
| `geomherd/evaluation/` | lead, recall, false-alarm rate, run length, score AUROC, paired tests, orientation table |
| `geomherd/cache/`, `geomherd/pipelines/` | content-hashed trace cache, config, schema, seed runner, trajectory |
| `geomherd/gate/`, `geomherd/macros/` | claim ledger, provenance-tagged macro emission |
| `geomherd_ext/` | the audit layer: adapter, detect, frontier, mechanism, orient, select, rebuild, runway, ladder, exchangeability, flow audit, and gates `wo3` through `wo8d` |
| `experiments/E01` to `E21` | one directory per experiment: config, runner |
| `scripts/`, `tools/`, `tests/` | cache build, figure generation, gate runner, self-test, substrate probe, provenance screen, data fetchers, unit and integration tests |

Roughly 140 Python files. The audit layer is comparable in size to the core library, which is a fair reflection of where the work went.

### 1.3 Substrate configuration

Continuous-spin multi-asset market. Noise traders hold unit opinion vectors and update by Metropolis moves; fundamentalists apply a value tilt plus band rebalancing, which is the channel that turns one asset's bubble into pressure on the others. Actions are position decisions, meaning which asset the agent is dominantly long or short, rather than trade directions: a trade-derived encoding goes silent exactly when the population orders, because an aligned agent has nothing left to trade, so the herding signal would vanish at the moment of interest.

| parameter | value |
|---|---|
| noise traders / fundamentalists / assets | 66 / 6 / 4 |
| horizon | 1200 steps |
| sweep | $\kappa/\kappa_c \in \{0.5, 0.8, 1.2, 1.8, 2.5\}$, 80 seeds per level |
| critical point | $\kappa_c = n_{\text{assets}}$ at $\beta=1$ under the $\kappa/N$ normalisation |
| graph window / stride | 100 steps / 20 in the audit tranche, 10 in the shipped default |
| edge kernel | binary windowed action agreement, null action excluded |
| sparsification threshold | 0.25 in every config |
| laziness / sign thresholds | 0.5 / $\kappa_\pm = \pm 0.1$ |
| event threshold | $\theta = 0.50$ on $\|\bar\sigma(t)\|$ |
| flow | 30 iterations, step 0.1, neck threshold 0.05, cheap combinatorial backend by default |

A coupling-topology option was added during the audit (mean field, stochastic block, ring, Watts-Strogatz). The mean-field default is bit-identical to the original at the level of the random stream, asserted by a dedicated test across twelve seed and coupling combinations, so no existing tranche is invalidated.

### 1.4 Signals and comparators

**Curvature channels.** $\bar\kappa$, $\bar\kappa^+$ mean and mass, positive fraction, $\bar\kappa^-$ mean and mass, bridge fraction $\beta_-$, singularity time, neck margin, plus guarded variants that mask components below a minimum size.

**Free structural family.** Density, component count, largest-component fraction, dyad node share, dyad edge share. These are the null hypothesis, not a courtesy baseline.

**Comparators.** Trade-flow imbalance, the classical dispersion regression, three price-correlation geometric methods, a point-process geometric detector, an action-agreement mutual-information probe, and a critical-slowing-down statistic as a sanity check. Each is scored in the direction it was designed for, via a shared orientation table.

### 1.5 Experiment inventory

| id | subject | status |
|---|---|---|
| E01 | lead time, precision operating point | run |
| E02 | lead time, recall operating point | run, supplies the manuscript headline |
| E03 | LLM-agent substrate | **abandoned**: 1050 rows with no alarm and no event |
| E04 | population-size scaling | **dead artifacts**: 20 seeds per arm, single-arm, degenerate discrimination, no summary |
| E05 | detector calibration sweep, 5×5 operating-point grid plus a 15-cell threshold and direction sub-sweep | run |
| E06 | ablation grid, ten variants | run |
| E07 | augmented dispersion regression | run |
| E08 | pooled version of E07 | config only |
| E09 | bridge-channel contagion detector | run |
| E10 | sign-threshold sensitivity | config only |
| E11 | mutual-information baseline sweep | config only |
| E12 | agent alarm against price alarm, paired | run |
| E13 | flocking transfer | run, under-powered |
| E14 | flocking lead time | config only |
| E15 / E16 | curvature-conditioned forecasting | **not run**, claim rescoped |
| E17 | real-data retrospective | gated, hazardous, see §7 |
| E18 | compute benchmark | config only |
| E19 | stylised facts | config only |
| E20 | cheap combinatorial curvature against Ollivier | run |
| E21 | negative control, identity shuffling | run |

### 1.6 Audit gates

| gate | scope | outcome |
|---|---|---|
| WO-0 to WO-2 | preflight, metric audit, label repair | delivered |
| WO-3 | everything the pre-rebuild cache supported | delivered, 17 of 17 |
| WO-4 | the one rebuild: 800 trajectories, 33 signals, cache re-key, dyad guard, flow, kernel fix | delivered in 6.4 minutes |
| WO-5 | cadence-invariant baseline window, mechanism orientation, flow-backend audit | delivered |
| WO-6 | nested selection, three control families, co-fire diagnostics | delivered, 47 of 47 |
| WO-7 | the runway question | specified; the design it pre-registered is still owed |
| WO-8 | exchangeability, conditioning on density | delivered |
| WO-8b | full control family, extended ladder, trajectory bootstrap | delivered |
| WO-8c | calibrated null, flexible control basis | delivered |
| WO-8d | collider audit and two repairs | delivered |
| WO-8e | trajectory bootstrap with family-wise correction | **outstanding, and it is the last one** |

---

## 2. Measured results

### 2.1 Detection on the replay set `[exp]`

Recall-oriented operating point, 400 trajectories, 214 events. Lead is conditional median lead in simulator steps; discrimination is scored on the continuous statistic, never on a binarised alarm.

| signal | lead | recall | false-alarm rate | run length | AUROC |
|---|---|---|---|---|---|
| $\bar\kappa$ | 213 [179, 247] | 0.869 | 0.913 | 61 | **0.921** [0.894, 0.946] |
| cheap combinatorial curvature | 184 | 0.822 | 0.838 | 67 | **0.921** |
| $\bar\kappa^+$ mass | 185 | 0.804 | 0.888 | 63 | 0.898 |
| $\bar\kappa^+$ mean | 190 | 0.640 | 0.875 | 64 | 0.724 |
| $\beta_-$ | 481 | 0.084 | 0.625 | 90 | 0.102 (0.898 flipped) |
| **density** (control) | **229** | **0.902** | 0.913 | 61 | **0.975** |
| mutual-information probe | 252 | 0.505 | 0.831 | 67 | 0.415 |
| price-graph geometric (two methods) | 172 | 0.220 | 0.488 | 115 | 0.791 / 0.792 |
| dispersion-network baseline | none | 0.000 | 0.000 | infinite | 0.510 |

Two rows carry most of the information in this table. Density leads the detector it is a control for, on every column. And the cheap combinatorial curvature matches the Ollivier construction to three decimal places on discrimination while costing a small fraction as much; a paired test over 173 trajectories returns a median difference of exactly zero with a small positive mean difference.

At the precision-oriented point the picture is the same with lower recall: $\bar\kappa$ at 154 steps, recall 0.53, false-alarm rate 0.54, discrimination 0.894; density at 167 steps, recall 0.68, discrimination 0.974.

The calibration sweep behaves as a detector should: lead and recall trade monotonically against false-alarm rate across the grid, from 236 steps at recall 0.907 and rate 0.981 down to the low 150s at rate 0.61.

### 2.2 The paired comparison `[exp]`

The manuscript's cleanest-sounding claim is that on events where both an agent-graph and a price-graph alarm fire, the agent-graph alarm arrives first. As currently measured on the recall operating point:

| signal | paired $n$ | median lag | fraction first | $p$ |
|---|---|---|---|---|
| $\bar\kappa$ | 108 | +30 [20, 40] | 0.602 | 1.7e-4 |
| **density** | **110** | **+40 [20, 60]** | **0.691** | 1.0e-5 |
| $\bar\kappa^+$ mean | 83 | +20 [-40, 40] | 0.518 | 0.669 |

The audit trail on that first row: 400 trajectories, 240 supercritical, 213 eligible, 209 co-fires, 101 dropped as post-event, 108 paired. At the precision point the paired set collapses to 15 and the interval spans zero.

The claim survives in weakened form (the agent graph does precede the price graph) and the differentiator does not: density does it better on every column. The manuscript's figures of 361 paired trajectories and 80 steps do not reproduce; a correction to the paired-set construction took 361 down to 86.

### 2.3 Matched false-alarm frontier `[cache]`

Censored detection delay at four budgets, on the 800-trajectory cache with the mechanism orientation applied.

| budget | ours | best price comparator | best free structural statistic |
|---|---|---|---|
| 0.05 | 5.2 | 3.0 | **19.2** (dyad node share) |
| 0.10 | 9.5 | 4.6 | **23.8** (largest component) |
| 0.20 | 21.1 | 13.6 | **23.8** (largest component) |
| 0.25 | 25.8 | 20.3 | **26.4** (density) |

Four of four against the price family; zero of four against statistics computed on the same graph that require no transport at all. The same zero-of-four result holds at a second, independent runway design, so it is not an artifact of the detection window.

The frontier win is a **coverage** win. Recall 0.179 against 0.021 to 0.110 at the long baseline; 0.289 against 0.024 to 0.134 at the short one. The censored frontier credits the trajectories only the agent-graph detector fires on; the paired test discards them and asks who was first given that both fired. A detector with higher recall wins the first and can lose the second, and that is exactly what happens: on co-firing sets the point estimate is negative against 12 of 14 comparators at the long baseline and 10 of 14 at the short one, with a median of -120 steps over 230 pairs. Against density, 62 co-fires and an advantage of exactly zero.

One further narrowing that belongs in the abstract if the coverage claim is made: **density recall 0.346 beats ours 0.289.** The coverage claim is true against price graphs and has to say so.

### 2.4 The runway problem `[cache]`

The measurement that invalidates every lead number in the study.

| quantity | measured |
|---|---|
| event time, median | 21 snapshots |
| event time, minimum | 2 snapshots |
| baseline window | 18 snapshots |
| events at or before the baseline | **179 of 419** |
| recall ceiling | **0.573** |
| **median detection window** | **3 snapshots = 60 steps** |
| best achieved recall | 0.179, or 31% of attainable |

Dead time before an alarm is possible at all is the graph window plus the baseline, 450 steps, against a median event at roughly 520. A median trajectory offers about 70 steps of runway. A claimed median lead of 213 steps is not merely unsupported, it is arithmetically unavailable, and any conditional lead above 60 steps is measured on trajectories with above-median runway, which is length bias rather than lead.

This makes the anticipation question **unanswerable** in this configuration rather than answered negatively, which is why it is not graded as a failure. A negative result requires an experiment capable of producing a positive one.

Shortening the baseline from 350 to 150 steps on the same tranche fixes it for free: the detection window goes from 3 to 13 snapshots, the recall ceiling from 0.573 to 0.947, and stranded events from 179 to 22. Both gates that read a verdict now refuse to print one over rungs that fail the runway condition, and refuse when fewer than two distinct runways are present.

### 2.5 Mechanism orientation `[cache]`

Six channels were being scored in the wrong direction, discovered by fitting each signal against density on pre-baseline snapshots only. The fit is causal, label-free, and bit-identical under label permutation, which is what makes it a legitimate correction rather than a tuning step.

At an 18-snapshot baseline window:

| channel | slope vs density | $R^2$ | within-trajectory sign consistency | declared | mechanism says |
|---|---|---|---|---|---|
| $\beta_-$ | −0.782 | 0.662 | 0.978 | higher = alarm | **lower = alarm** |
| $\bar\kappa^-$ mass | +0.306 | 0.636 | 1.000 | lower = alarm | **higher = alarm** |
| $\bar\kappa^-$ mean | +0.469 | 0.165 | 0.933 | lower = alarm | **higher = alarm** |

At a 35-snapshot window the signs are identical and the magnitudes differ (bridge fraction −0.538 at $R^2$ 0.748 with sign consistency 0.999; negative-curvature mass +0.193 at 0.688 with consistency 1.000), so the re-declaration does not depend on the window choice.

**What this means physically, and it is the strongest mechanism result in the project.** The bridge fraction is a **sparsity** statistic: as the graph densifies, a smaller share of its edges are bridges. On this substrate coordination **destroys** bridge structure rather than thickening it, which contradicts the contagion-bridge intuition imported from correlation-graph work. Applying the correction takes the negative-curvature mean from 0.250 to 0.921 [0.903, 0.939], which reproduces the manuscript's 0.898 for the contagion channel. The number was right and the code was scoring it backwards.

A scalar density cannot make this statement: density can only go up, and it cannot say that clusters tighten while bridges dissolve. This is the one place the sign decomposition currently earns its keep.

### 2.6 The classical anchors `[exp]`

**Dispersion regression.** Across 400 supercritical seeds with HAC standard errors, the curvature coefficient has a cross-seed median of −0.00026 and is negative in 67% of seeds, in the direction the mean-field bridge predicts. Reported as sign-consistency across seeds rather than as a per-seed test. The proposition behind it is a scaling identity whose remainder bound is not established, and it says so in the text.

**Trade-flow imbalance.** Its alarm rate on non-coordinating trajectories is no lower than on coordinating ones and its continuous discrimination sits below chance, so on this substrate it is not a regime classifier. On co-firing trajectories the curvature signal precedes it.

### 2.7 Controls and transfer `[exp]`

**Negative control.** Under identity shuffling, $\bar\kappa$ falls from 0.921 to 0.377 and density from 0.975 to 0.466. Both pass.

**Ablations.** The load-bearing design choices and the invariances, on the ablation tranche where the headline reads 0.916:

| variant | $\bar\kappa$ | density |
|---|---|---|
| headline | 0.916 | 0.973 |
| window 50 / 200 | 0.938 / 0.882 | 0.971 / 0.943 |
| threshold 0.15 / 0.35 | 0.948 / 0.895 | 0.963 / 0.956 |
| **threshold 0.50** | **0.447** | 0.944 |
| **cosine edges** | **0.580** | **0.681** |
| **k-nearest-neighbour sparsification** | **0.596** | 0.952 |
| entropic transport | 0.903 | 0.973 |
| laziness 0 | 0.915 | 0.973 |
| co-active kernel | 0.916 (identical) | 0.973 |

The three bolded rows destroy the herding signal, which is what makes them design decisions rather than free parameters. The manuscript's argument from this table is that density is essentially unmoved on two of the three, responding only to the variant that changes how co-activity itself is measured, and that a statistic surviving the destruction of the signal it is supposedly competing with is measuring something else. That argument is fair and it is also, on its own, not enough: the conditional tests of §3 are what actually adjudicate the question.

**Flocking transfer.** Every channel returns discrimination between 0.29 and 0.58 with intervals spanning chance, recall zero throughout, and design-versus-realised label agreement of 0.4. The defensible content of this experiment is the **capability** claim, that price-correlation comparators cannot be constructed on this substrate at all, and not the discrimination numbers. It is currently reported as a qualitative sign-consistent transfer, which is the honest framing, and it is under-powered enough that promoting it to a second headline means re-running it rather than re-describing it.

### 2.8 Flow and cost `[cache]`

| quantity | measured |
|---|---|
| backend agreement, Ollivier-driven against combinatorial-driven flow (Spearman) | −0.056 |
| exact snapshot-ranking agreement | 0.000 |
| relative cost of the Ollivier-driven flow | 374× |
| singularity-time discrimination | 0.493 (0.558 censored) |
| neck-margin discrimination | 0.337 |
| neck margin, incremental over the family | negative |

The flow descriptor is retired from the contributions list on this evidence. Keep the flow as a described property of the instrument; remove the claim.

---

## 3. The audit arc

This is the part of the project with the most transferable content. Each gate is stated with what it returned and what it changed.

### 3.1 WO-8: conditioning on density

**Result.** Conditioning on density collapses every channel from roughly 0.95 to between 0.50 and 0.58. Unconditional nested discrimination is 0.953 and density alone is 0.9725. Essentially all of the label information in the agent graph is in the edge count, measured rather than inferred.

**But not quite all of it.** At 128 bins the separations are 0.077 for positive-curvature mass, 0.076 for positive-curvature mean, 0.069 for $\bar\kappa$, 0.053 and 0.052 for the two negative-curvature channels, 0.043 for positive fraction, 0.007 for the bridge fraction (the only channel with $p > 0.05$), and 0.003 to 0.007 for the component statistics.

**The sign reverses between the marginal and the conditional relation, and that is the interesting part.** Marginally, negative-curvature mass rises with density. Conditionally, at matched edge density, the graphs that go on to tip have **less** negative-curvature mass. Negative curvature marks bridges, so at the same number of edges a pre-event graph has already moved its edges out of bridges and into cohesion. That is a statement about *where the edges are* at fixed *how many*, and a scalar cannot make it.

**Two defects the gate exposed in its own machinery.** The four component statistics are rank-identical to each other at correlation 1.000 on all six pairs while sitting at 0.38 to 0.51 against density, so the family is *density plus one component statistic*. The scalar effective rank returned 1.542 against a 1.5 cutoff and printed a reassuring verdict; the matrix was unambiguous and the scalar rounded it away. Consequently "loses to zero of five free statistics" is **zero of two**, and the two it loses to are exactly the two blocks. Separately, and more seriously: conditioning on density is not conditioning on the family. On synthetic data built so that a channel is nothing more than the component statistic, the density-only test returns a confident spurious result while the correct full-family test returns approximately zero `[synth]`.

### 3.2 WO-8b: the full family, out of fold

Collinear blocks confirm two degrees of freedom. Family discrimination sits at 0.810 at snapshot level, which is a much harder task than the trajectory-level 0.9725 and is nowhere near ceiling, so "the increment is small because the controls are saturated" is not available as an explanation. The increments are small because the effects are small.

| channel | Δ discrimination | fold $t$ | sign consistency |
|---|---|---|---|
| positive-curvature mass | +0.0072 | 11.16 | 1.0 |
| $\bar\kappa$ | +0.0060 | 10.39 | 1.0 |
| positive-curvature mean | +0.0068 | 6.40 | 1.0 |
| negative-curvature mean | +0.0041 | 6.80 | 1.0 |
| negative-curvature mass | +0.0030 | 5.43 | 1.0 |
| positive fraction | +0.0031 | 4.85 | 0.9 |
| neck margin | +0.0011 | 1.91 | 0.7 |
| singularity time | +0.00004 | 0.19 | 0.5 |
| **bridge fraction** | **−0.00013** | **−3.65** | 0.2 |

Note what changed: conditioning on density alone put the negative-curvature channels first; conditioning on the whole family puts positive-curvature mass and $\bar\kappa$ first. And the bridge fraction is now significantly **negative**, meaning it makes the family model worse. Its mechanism story is real marginally and empty conditionally, so it must be stated as descriptive and never as detection.

Two threats the gate identified in its own output. The refinement ladder falls from 4 to 64 bins and then rises again to 512, which is a U rather than a convergence, and the rise starts exactly where strata begin to be dropped (coverage 100% through 64 bins, 98% at 128, 75% at 256, 49% at 512). And the control model was linear in logit, which cannot represent a smooth monotone function of a control it already has, so a channel could raise held-out discrimination purely by supplying a nonlinear basis.

### 3.3 WO-8c: both threats cleared

**The ladder tail is real.** Against a calibrated null, values reshuffled within their own control stratum so that the marginal, the control relationship and the stratum-thinning all survive while conditional information does not, the fine-bin separations sit far outside the band: at 512 bins the null 95th percentile is 0.009 to 0.013 while the channels read 0.015 to 0.088. Eight of eight rungs above null for every channel except the bridge fraction, which is zero of eight. Read that as detectability rather than magnitude: with 24,753 points a separation of 0.015 is measurably non-zero, and the singularity time sits above the null while adding nothing to any model.

**The increment is not the control model's inflexibility.** Under an eight-knot spline basis the increments grew slightly, and the family model got no better from bending, 0.8104 linear against 0.8085 spline out of fold. That second number is the informative one: the label's dependence on the controls is already close to linear in logit, so there was no missing nonlinearity for curvature to proxy. The confound was real, testable, and absent here. It is not absent in general: on synthetic data at a non-saturating family discrimination, a channel that is a pure deterministic function of the controls reads +0.0096 under a linear basis and −0.0008 under a spline `[synth]`, and +0.0096 is the same order as every increment in the table above.

### 3.4 WO-8d: the collider, and what survived it

**The threat neither earlier gate touched.** The pre-event mask keeps snapshots between the baseline and the event. A trajectory with an event contributes a short early window; one without contributes the whole run. Measured on the real cache:

| sample | points | share from no-event runs | mean index, event / no-event | gap |
|---|---|---|---|---|
| pre-event mask | 24,753 | 73.9% | 19.8 / 31.5 | **+11.7** |
| time-matched mask | 12,526 | 48.2% | 19.7 / 19.9 | +0.1 |

The mask is defined by the outcome, so being in the sample already encodes the label, and any channel with a time trend separates the classes through selection alone while knowing nothing about the label. This is a collider rather than a covariate, and every conditional and incremental number in the three preceding gates was computed on it. The tell is decisive: adding the snapshot index to the control model raises its discrimination from 0.8085 to **0.9074**, and the index knows nothing about the graph, so that entire +0.099 came through the mask.

**Two independent repairs**, each required to hold on its own, because a result that needs both is weaker than one that survives either. Control for the snapshot index. Or give every trajectory a window from the same distribution, resampling a pseudo-event time for the runs that never tipped.

**Five channels clear both.**

| channel | Δ original | Δ index-controlled | Δ time-matched | Δ both |
|---|---|---|---|---|
| positive-curvature mass | 0.0076 | **0.0028** | 0.0089 | 0.0070 |
| positive-curvature mean | 0.0073 | **0.0027** | 0.0083 | 0.0065 |
| $\bar\kappa$ | 0.0063 | **0.0023** | 0.0077 | 0.0059 |
| negative-curvature mean | 0.0044 | **0.0015** | 0.0052 | 0.0034 |
| negative-curvature mass | 0.0039 | **0.0011** | 0.0042 | 0.0025 |
| positive fraction | 0.0035 | 0.0011 | 0.0048 | 0.0030 | *(fails)* |
| neck margin | 0.0017 | 0.0003 | 0.0023 | 0.0009 | *(fails)* |
| singularity time | ~0 | ~0 | ~0 | ~0 | *(fails)* |
| bridge fraction | −0.0002 | −0.0001 | −0.0002 | −0.0002 | *(fails, in every design)* |

**Roughly two thirds to three quarters of the original increment was the collider.** Controlling for the index shrinks every delta by about 2.7-fold. That is the most informative number in the table and it belongs in the paper.

The two repairs disagree about the size of what remains by up to eightfold: index-controlling shrinks the deltas, time-matching slightly grows them, plausibly because restricting the negatives to the same early index range makes the task harder and raises curvature's marginal value. Both clear the threshold so the verdict stands, but the point estimate is design-dependent. Quote the smallest defensible one, the index-controlled column, and show the range.

**The honest size of it.** The surviving increments are 0.001 to 0.009 on a base of 0.81 to 0.91. That is a real effect and a very small one, and both halves belong in the same sentence. What makes it worth reporting is not the magnitude but the structure: the singularity time and the bridge fraction are dead in every design, positive- and negative-curvature channels both survive, and the survivors are exactly the ones the sign decomposition was built to separate.

**Standing constraint.** This is a **snapshot-level** decomposition result. It is not a lead, a recall or a matched-false-alarm result; those are trajectory-level and the frontier already decided them. Any restatement of a +0.007 snapshot-level increment as a detection claim is a different claim that the evidence contradicts.

### 3.5 Statistics tried and discarded

Four, all discarded after failing against ground truth rather than after looking unhelpful. Recorded so they are not reinvented, and worth a section in the paper.

| statistic | why it failed |
|---|---|
| linear residual, scored | returns near-perfect discrimination under exact conditional independence: nonlinear extrapolation plus the peak-of-residual variance trap. A test fails on purpose if anyone reintroduces it |
| product-grid stratification on several controls | correlated controls leave the grid empty; it called an explained channel real information and a real one explained, both backwards |
| permuting the channel across trajectories | each row keeps its own pre-event mask while the values come from another run, so the channel's time trend becomes label-correlated and the null outscores the truth, including for pure noise |
| the outcome-defined sample itself | §3.4 |

A fifth correction belongs here too, and it is a correction to the audit's own reasoning rather than to a statistic: the fold-level $t$ was predicted to be anti-conservative relative to a bootstrap, and measured, the bootstrap standard deviation came out about 20% **narrower**. The two estimators measure different things and neither dominates, so the case for the bootstrap is that it prices a well-defined quantity, not that the fold statistic is wrong in a known direction.

---

## 4. Manuscript against evidence

Every headline number currently in circulation, with its status. This table is the one to work from when the manuscript is revised.

| claim as written | status | what it must become |
|---|---|---|
| discrimination 0.921 [0.894, 0.946] | **holds** as an agent-graph result | keep, and report density 0.975 in the same table rather than in a control paragraph |
| median lead 213 steps [179, 247] | **withdrawn** | the median detection window is 3 snapshots; report lead only at a design that clears the runway condition, and report it against the ceiling |
| median lead 80 steps, first on 68% of 361 paired trajectories | **withdrawn** | the paired-set correction took 361 to 86; current measurement gives +30 steps on 108 pairs, and density gives +40 on 110 |
| "fires **before** price-based detectors" | **withdrawn** | the frontier win is **coverage at matched false-alarm rate against the price family**; the word "before" comes out |
| +140 steps matched-false-alarm lead against the two closest geometric baselines | **restate** | report censored delay and recall together, never the censored delay alone |
| bridge channel, median 453 steps early, sign-corrected 0.898 | **holds as description, not as detection** | recall is 0.089 against a 0.3 target; conditionally the channel is significantly negative. Report as the mechanism result, with the sign reversal as the finding |
| Ricci-flow singularity time as a contribution | **retired** | backend agreement −0.056, cost 374×, discrimination at chance |
| out-of-domain transfer | **narrow** | the capability claim holds; the discrimination numbers are under-powered and their intervals span chance |
| dispersion-regression sign consistency | **holds, small** | keep as sign-consistency across seeds, with the remainder-bound caveat |
| curvature magnitudes throughout | **upper bounds** | the direct edge is the shortest path 73.8% of the time overall and 70.9% in the regime where the signal is claimed; restate under a metric-consistent convention or rename the quantity |
| repository README results table and headline figure | **not safe to ship** | regenerate from the ledger before any public release |

---

## 5. Why the negatives happen

The diagnosis is a single fact about the substrate, and it explains seven separate disappointments at once.

**The population is exchangeable.** The field an agent sees is the population mean plus its own noise. There is no adjacency matrix anywhere in the substrate, so conditional on the common field path, agents' action processes are independent and identically distributed across agents.

**The target is a scalar.** The event is the first crossing of a single global number, and everything downstream (event time, label, recall, lead) is defined against it.

**Therefore density is near-sufficient.** For unit opinion vectors, expected pairwise agreement is a monotone function of the order parameter up to finite-population noise. Measured within trajectory over 32 runs `[sim]`:

| coupling ratio | median Spearman(density, order parameter) |
|---|---|
| 0.6 | 0.697 |
| 1.2 | 0.884 |
| 1.8 | **0.922** |
| 2.4 | 0.888 |

**Therefore curvature cannot systematically win** on this target `[inferred]`. It is a lossier readout of the same latent quantity. The zero-of-four result is the expected outcome, not a tuning failure.

Seven findings collapse into that one measurement:

| finding | explained by |
|---|---|
| incremental discrimination +0.013 at one baseline, −0.019 at another | an effect of approximately zero, moving with estimator noise |
| zero of four against free statistics, at two independent runways | density is nearer the label than curvature is |
| the dyad guard is a no-op, largest component 0.997 | one giant component is what a global scalar produces |
| the bridge fraction is a sparsity statistic at $R^2$ 0.75 against density | it is density, relabelled |
| paired advantage negative against 10 to 12 of 14 comparators | a noisier transform fires later |
| cheap combinatorial curvature ties Ollivier to three decimals | both are reading the same scalar |
| conditioning on density collapses everything to 0.50 to 0.58 | the direct measurement of all of the above |

### Two hypotheses tested and discarded

**"The graph is conditionally Erdős-Rényi."** False. The agreement graph has transitivity 0.67 to 0.73 against density 0.22 to 0.36, an excess of +0.25 to +0.45 `[sim]`. It is a threshold graph on a latent similarity, so it is always clustered. That is the generic signature of a geometric random graph rather than evidence of mesoscale structure, and it must not be reported as such.

**"Adding a coupling network fixes it."** Not on its own. Block, ring and small-world couplings were implemented and measured, and produce the same transitivity excess `[sim]`. The action alphabet dominates the graph's structure and the discretisation is applied before the graph is built. Topology is a lever for a structural target, not a repair for a scalar one. Structure is also bought with eligible trajectories: a block-coupled population at low inter-block probability needs a coupling ratio around 3.0 for a full event rate, against 1.8 in mean field `[sim]`.

---

## 6. Where this path leads

### 6.1 The reframed claim ladder

**C1, the substrate pivot: holds.** Agent-action graphs are an early-warning substrate that price-correlation graphs are not. Report as coverage at matched false-alarm rate against the price family, never as lead, never as dominance over the structural family. Killed if it drops below three of four budgets on any adequate design.

**C2, the sign reversal: holds, and it is the strongest mechanism result available.** Coordination dissolves bridge structure rather than thickening it, established label-free on pre-baseline data with within-trajectory sign consistency of 0.978 to 1.000. A scalar cannot make this claim. Killed if sign consistency drops below 0.90 or the relationship reverses on a second substrate.

**C3, near-sufficiency: the spine, and measured.** On a global-scalar target with an exchangeable population, the free statistics of the agent graph are near-sufficient for the label.

**C3b, curvature carries what the counts do not: provisionally established.** Five channels, snapshot-level, 0.001 to 0.009, surviving six independent attacks. Killed if the outstanding bootstrap's lower bound crosses zero or the family-wise correction rejects fewer than three channels.

**C4, where geometry pays: the upgrade path, unproven.** On a structural target a global scalar cannot compete by construction. If curvature also fails against community detection and largest-component baselines there, the honest paper is C1 plus C2 plus C3 and the geometry is an instrument rather than a contribution.

### 6.2 The pitch this evidence supports

The old pitch was that curvature precedes price. Six audits killed it. What replaced it is stronger, because it is a claim nobody else in this literature is positioned to make.

Every paper putting Ricci curvature on financial networks reports that curvature moves at crises. None of them controls for graph density. This project is the only one with the apparatus to check, and it has run that apparatus six times against its own result. The paper is an audit of a field rather than a horse race within it: the negative result is the contribution and the small positive residue is what makes the negative credible rather than a failure to build a good detector.

### 6.3 The work that would strengthen it, in order of information per minute

**WO-8e, the last statistical guard.** Trajectory bootstrap and family-wise correction on the surviving channels. Free, and after it, stop testing and write.

**WO-10, the pre-registered runway design.** Closing a pre-registration one has opened is not optional. The named design is the only point on the grid where the baseline gets **better** while the runway gets longer, 30 baseline snapshots against the original 18 even though it is fewer simulator steps, with 66 snapshots of runway against 3. That separates "more runway" from "noisier baseline", which the free short-baseline point cannot. Budget roughly four times the 6.4-minute rebuild, because snapshots per trajectory go from 56 to 236. An optional second rung with the same runway in steps but far fewer snapshots separates runway from alarm resolution. Whatever is built must be reported; building four designs and reporting the best is the one thing the pre-registration forbids.

**WO-11, the structural target.** Three tasks with simulator ground truth that a scalar cannot answer: which asset the herd forms on, which agents are in it, which asset moves second. Needs per-action-class statistics persisted per snapshot, which is a schema bump and therefore one rebuild, to be bundled with WO-10 rather than paid for twice. Baselines must be honest structural ones.

**WO-12, the second substrate.** The spatially local model is non-exchangeable by construction and the price comparators cannot be built there at all. If curvature returns a conditional verdict there and a reparametrisation verdict here, that contrast is the paper.

**WO-13a, the historical replication audit.** Low risk, high impact. Public index data, rolling correlation graphs built the way the literature builds them, the conditional protocol applied. Label windows by **onset** rather than by the crisis interval, or the analysis is detecting the aftermath, which is the same mistake the pre-event mask made. Cluster the bootstrap by episode and report window-level and episode-level results side by side.

**WO-13b, the on-chain audit.** Higher ceiling, higher risk, gated on §7.

**WO-9, the weight-matched null.** Deprioritised. The current Erdős-Rényi curvature null is built on binary-weight graphs because the cache does not persist the edge-weight distribution, so a near-zero excess is strong evidence for near-sufficiency while a non-zero excess is **not** evidence of structure, since weight heterogeneity alone produces it. Closing it needs two new cached signals plus transitivity.

---

## 7. Open defects and hazards

| # | item | action |
|---|---|---|
| D1 | metric consistency 0.738 overall, 0.709 in the supercritical pool against 0.782 subcritical; every curvature magnitude is an upper bound | free to compute, the required matrix is already built; restate or rename |
| D2 | manuscript states a sparsification threshold of 0.5; every config and the integration test use 0.25 | patch shipped for the code path; three places in the manuscript are still wrong |
| D3 | one frontier cell is exactly 40.0 while every other cell is fractional | confirm it is where censoring lands and not a cap reported as a measurement |
| D4 | a results directory named for one runway design contains the results of another | rename; the data is good and the name is false |
| D5 | repository README and headline figure encode withdrawn numbers | regenerate from the ledger before any release; neither is safe to ship |
| D6 | selection stability 0.60 at the short baseline; the winning channel is not reproducible across folds | report the winning **family**, the negative-curvature channels, not the individual channel |
| D7 | one dispersion-network comparator is degenerate: zero co-fires, calm slope at machine epsilon | a broken comparator reported as a weak one; fix it or drop it by name |
| D8 | snapshot stride is 20 in the audit tranche and 10 in the shipped config and the manuscript | any comparison between manuscript numbers and audit numbers has to state which cadence it is on; verify before the camera-ready |

**Hazards that are worse than defects.** A synthetic episode generator writes files in exactly the schema a real data pull must produce, with a known 360-minute action-to-price lead baked in. Run the retrospective experiment on it and the pipeline recovers that lead, the plot looks like a textbook early warning, and nothing on screen says the episode was generated. Compounding it, that experiment silently falls back to a proxy that is not curvature when the geometry import fails, and records the fact only in a summary field. Run the provenance screen before anything that will be called a historical result, every time.

**Cache hygiene.** Fourteen tranches exist. Two are load-bearing: the current evidence base and the documented pre-rebuild comparison, both at 800 traces. The remainder, roughly 1,224 traces at the old sixteen-signal schema, are read by nothing and created a tie-break hazard: a gate that picks the largest tranche and breaks ties in sort order silently read the pre-rebuild tranche instead of the evidence base. Fixed by selecting on schema richness first, and pinned explicitly for anything that goes in the paper. Pin the hash anyway.

**Also to be deleted or moved:** the abandoned LLM experiment and its results, the dead population-scaling results (keep the experiment, it is legitimate and unrun), the applied one-off migration scripts, and stale bytecode. The smoke suites carry load-bearing assertions that live nowhere else, including the bit-identity of the mechanism fit under label permutation and the kernel equivalence on this substrate, so they are to be consolidated under the test tree rather than deleted.

---

## 8. Reproduction

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[figures]"
python scripts/selftest.py                              # ~40s
python experiments/E01_lead_time_cws/run.py --smoke      # ~3 min, wiring check
python scripts/build_cache.py --workers 8                # the expensive step, resumable
python experiments/E01_lead_time_cws/run.py --workers 8  # seconds, off the cache
python scripts/run_gate.py                               # claim ledger, non-zero exit on failure
```

The audit layer runs read-only off the existing cache and simulates nothing:

```bash
python -m geomherd_ext.wo8_gate  --cache cache/traces --hash ea157f31545d3223 --baseline-steps 150 --n-perm 200 --out results/wo8
python -m geomherd_ext.wo8b_gate --cache cache/traces --hash ea157f31545d3223 --baseline-steps 150 --bootstrap 300 --out results/wo8b
python -m geomherd_ext.wo8d_gate --cache cache/traces --hash ea157f31545d3223 --baseline-steps 150 --out results/wo8d
python scripts/substrate_probe.py --sweep-topology        # screens a config before any transport is spent
python scripts/realdata_provenance.py --actions ... --prices ...   # go / no-go on any real-data claim
```

### Invariants that must not be relitigated

1. One geometry pass, many detectors.
2. Similarity **is** distance in the curvature denominator. Reversing it inverts the signal. This is also defect D1.
3. Discrimination is scored on a continuous statistic, never on a binarised alarm.
4. Exact sign-flip permutation tests, corrected across the comparator family.
5. Every emitted number carries a provenance sidecar. Nothing is hand-typed into the manuscript.
6. Deterministic replay from a master seed, one numerical thread per trajectory.
7. The mechanism orientation is a disclosed change justified by the calm-pool coefficient, never by discrimination, and every gate in a comparison must be run with the same setting.
8. A threshold sweep is a sensitivity curve to publish, never a point to choose. Raising the event threshold buys runway by changing what the event **is**: later, easier to see coming, and fewer trajectories eligible.

---

## 9. Next actions

| # | action | cost | decision rule |
|---|---|---|---|
| 1 | Run the outstanding statistical guard: trajectory bootstrap plus family-wise correction | free, minutes | If the lower bound holds and three or more channels survive correction, **stop testing and write** |
| 2 | Run the provenance screen on the on-chain files | one minute | Decides whether the historical leg exists at all |
| 3 | Regenerate the README table and the headline figure from the ledger | short | Blocking for any public release |
| 4 | Restate the curvature magnitudes under a metric-consistent convention, or rename the quantity | one pass | D1; it is free and a reviewer will find it |
| 5 | Clean the cache and rename the misnamed results directory | short | D4, plus the tie-break hazard |
| 6 | Close the runway pre-registration by building the named design | 25 to 30 minutes | Report it whatever it says |
| 7 | Screen the topology exchange rate, then scope the structural target | short screen, then a rebuild | Decides whether C4 is reachable |
| 8 | Start the historical replication audit | days | Every outcome is publishable; it is the leg the pitch is missing |

**Pre-register the reading before running any of 6, 7 or 8.** If the paired advantage stays negative once the runway is adequate, the lead claim is genuinely dead and comes out permanently. If it turns positive, the current negative was a design artifact and must be reported as one, including the fact that it was found this way.

---

## 10. What to write if nothing else moves

An honest paper exists at today's evidence, and it is not a small one. It requires no additional trajectories, no new substrate and no further audit beyond the one outstanding guard. It is a different title and a different abstract from the one currently being defended, and it is stronger, because every negative becomes evidence for the thesis instead of a hole in it, and because the pre-registration discipline is unusual enough in this literature to be a selling point rather than an admission.
