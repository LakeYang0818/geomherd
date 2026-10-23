# GeomHerd: Proposal, Roadmap and Use Cases

**Replaces the whole of `INITIAL_PROPOSAL/`** (`GeomHerd.md`, `Methodology.md`, `Research_Plan.md`, `Research_Framework.docx`). Those four documents are a literature compendium, a module-by-module method spec, a NeurIPS-shaped plan and a framework deck; they overlap heavily, they were written before any measurement existed, and three of the five headline claims in them have since been tested and moved. This file keeps everything in them that is still a research asset, states what the measurement has already settled, and sequences the rest.

**How to read the status tags.** Every module and every claim below carries one:

| tag | meaning |
|---|---|
| `BUILT` | implemented, run, and audited on the 800-trajectory cache |
| `BUILT / CONTESTED` | implemented and run, and the audit moved or narrowed the claim |
| `RETIRED` | implemented, measured, and removed from the contributions list on evidence |
| `SPEC` | fully specified in the original proposal, not implemented |
| `SPEC / RESEQUENCED` | specified, not implemented, and the measurement says it must wait for a precondition |
| `OPEN` | neither specified nor measured; a genuine gap in the programme |

Companion document: `GEOMHERD_CURRENT_STATE.md` carries every measured number, the audit trail and the reproduction path. This file is deliberately forward-looking; where it cites a number it cites it once and points there.

---

## 1. The thesis

Herding, contagion, flash crashes and bubbles are all instances of one thing: a population of interacting agents losing behavioural diversity and collapsing onto a shared action. Every classical instrument for measuring that collapse reads it off the **output** of the herd. CSSD and the CCK CSAD regression read return dispersion; the LSV imbalance statistic reads disclosed positions; the discrete-curvature literature that grew out of Sandhu, Georgiou and Tannenbaum (2016) reads a price-correlation graph. All three inherit the same bottleneck: by the time the cross-section has compressed, the crowding that compressed it is already on the books.

The original proposal moves the measurement one layer upstream, to the object that generates the returns rather than the returns themselves: the **agent-interaction graph**, whose nodes are individual agents and whose edges encode recent behavioural agreement. On that graph it applies discrete geometry, specifically Ollivier-Ricci curvature and the discrete Ricci flow, on the reasoning that a herd is a geometric event. Neighbourhoods merge, transport between them becomes cheap, positive curvature rises; the sparse set of edges that still link distinct communities becomes the channel along which a shock crosses, and those edges are the negatively curved ones. Under Ricci flow, a graph in that condition develops a neck: a thin cylindrical link between two thickening regions, which pinches. The proposal's central bet is that **the change in that structure is measurable, and measurable earlier than any statistic computed downstream of it.**

Two things make this a research programme rather than a single measurement. First, the agent action stream is the one input the classical statistics never see, and it is exactly what a multi-agent LLM simulator exposes by construction: one persona-conditioned model call is one agent, and its action at every step is logged. That makes the upstream layer testable for the first time on a system whose agents reason rather than follow a fixed rule. Second, the same construction is substrate-agnostic. It reads discrete actions and nothing else, so it is defined on a flocking model, an opinion-dynamics model, an on-chain liquidity pool and a market simulator alike, and the price-correlation baselines are simply undefined on three of those four.

**What the measurement has since established, and what it costs the thesis.** The instrument works and the substrate pivot holds, but on a target that is a global scalar with an exchangeable population, the free statistics of the same graph, edge count above all, carry nearly all the label information; curvature is a lossier readout of the same quantity and pays optimal transport for the privilege. That is not a tuning failure, it is the predicted outcome of the substrate as built, and it converts the thesis into something sharper than the original pitch. The field-level question, which nobody in the geometric early-warning literature has answered and which the apparatus in this repository is now uniquely able to answer, is:

> **How much of geometric early warning is geometry, and how much is edge count wearing a Riemannian hat?**

Section 8 works through what that changes downstream. The short version: the geometry claim survives, but it lives in the sign decomposition and in structural targets, not in scalar detection, and every future claim in this programme has to clear a density control before it is written down.

---

## 2. The formal core

These are the objects the whole programme is built on. Everything in Section 4 is a transformation of, or a consumer of, one of them.

**Agent-interaction graph.** For a population of $N$ agents emitting discrete actions $a_i(t) \in \mathcal{A}$, define a weighted graph $G_t = (V, E_t, w_t)$ with $|V| = N$ and

$$w_t(i,j) = \frac{1}{T_w}\sum_{s=t-T_w+1}^{t} \mathbf{1}\!\left[a_i(s) = a_j(s) \neq \varnothing\right] \in [0,1],$$

sparsified by retaining edges above a threshold $w_0$ chosen well above the chance agreement rate of the observed action marginal. Nodes are individual agents, not persona super-nodes (which average away the heterogeneity that creates the structure) and not assets (which rebuilds the price-correlation graph the method exists to get upstream of). The null action is excluded from agreement: two agents that both abstained have agreed on nothing.

**Ollivier-Ricci curvature.** With the lazy random-walk kernel $\mu_i^t(j) = \alpha \delta_{ij} + (1-\alpha) w_t(i,j) / \sum_k w_t(i,k)$ at laziness $\alpha$,

$$\kappa_{\mathrm{OR}}(i,j;t) = 1 - \frac{W_1(\mu_i^t, \mu_j^t)}{d_t(i,j)},$$

with $W_1$ the exact 1-Wasserstein distance solved by linear programming. Positive curvature marks intra-community edges; negative curvature marks bridges between communities.

**Sign decomposition.** The single curvature index splits into three quantities that are not interchangeable and must not be allowed to share a symbol: the cohesion channel $\bar\kappa^+_{\mathrm{OR}}$, the mean over edges above $\kappa_+$; the bridge depth $\bar\kappa^-_{\mathrm{OR}}$, the mean over edges below $\kappa_-$, which measures how negative the bridges are; and the bridge fraction $\beta_- = |E^-_t|/|E_t|$, which counts how many there are. Depth and fraction move differently and are confounded differently, and the assignment of which is used where is fixed before any label is inspected.

**Discrete Ricci flow and the neck.** Evolving edge weights by $w^{(s+1)}(i,j) = w^{(s)}(i,j)\,(1 - \varepsilon\,\kappa^{(s)}(i,j))$ contracts positively curved edges and stretches negatively curved ones. The first-hitting time of a neckpinch, $\tau_{\mathrm{sing}}(t) = \inf\{s>0: \exists e,\ \kappa^{(s)}(e) \to -\infty\}$, is a forward-looking proximity-to-collapse descriptor computed from the current snapshot. Cutting at low-curvature, high-weight edges performs surgery and decomposes the graph into its communities.

**Substrate and event.** The headline substrate is the Cividino-Westphal-Sornette continuous-spin multi-asset market: noise traders hold opinion vectors on $S^{n-1}$ and update by Metropolis moves under $H = -(\kappa/N)\sum_{i<j}\sigma_i\cdot\sigma_j - \sum_i h_i\cdot\sigma_i$, with fundamentalists whose band rebalancing is the contagion channel that turns one asset's bubble into pressure on the others. At $\beta=1$ and this normalisation the mean-field transition sits at $\kappa_c = n_{\text{assets}}$, so the sweep parameter is literally $\kappa/\kappa_c$. The event is the first crossing of the order parameter $\|\bar\sigma(t)\|$ above $\theta$.

**The free-statistic family.** Density, component count, largest-component fraction and dyad shares are functionals of the same graph that cost no transport at all. Whatever the geometry claims, it claims it net of these. This family is not a baseline in the courtesy sense; it is the null hypothesis.

---

## 3. The five questions

The original proposal listed five contributions. Restated as questions, ordered so that a negative answer to one changes the next:

**Q1. Substrate.** Does an agent-action graph carry early-warning signal that a price-correlation graph does not? *Answered, affirmatively, as a coverage claim against the price family.*

**Q2. Sufficiency.** Does curvature carry information that the free statistics of its own graph do not? *Answered on the current substrate: at trajectory level, no; at snapshot level, a small residue survives six independent attacks. This is the load-bearing question of the whole programme.*

**Q3. Mechanism.** Does the sign decomposition separate two physically distinct processes, cohesion and bridging, rather than reporting one process twice? *Partially answered, and the answer inverted the expected sign: on this substrate coordination dissolves bridge structure rather than thickening it.*

**Q4. Structure.** On a target that a scalar cannot answer by construction, which asset the herd forms on, which agents are in it, which asset moves second, does geometry beat honest structural baselines? *Unanswered. This is where the geometry claim has its best remaining chance, and the ground truth already sits in the simulator.*

**Q5. Reality.** Does any of this survive contact with data the researcher did not generate? *Unanswered, and it is the objection a reviewer raises on page one.*

---

## 4. The module stack

The original `Methodology.md` specified eight modules. Here they are with what has happened to each, plus one that was missing.

### M1. Multi-agent substrate `BUILT` (rule-based) / `SPEC` (LLM)

The rule-based engine exists: continuous-spin noise traders, fundamentalists with band rebalancing, market clearing by linear impact, position-mode action encoding, deterministic replay from a master seed. A coupling-topology lever was added afterwards (mean field, stochastic block, ring, Watts-Strogatz), drawn from its own generator so the mean-field default stays bit-identical and no cache key moves.

The LLM-agent substrate, which is the setting the whole thesis targets, was attempted and abandoned. It produced trajectories in which no alarm and no event ever fired. Reinstating it is a real project, not a configuration change, and it needs to be scoped as one. Two design requirements are now known in advance: the population has to be non-exchangeable (personas that read a shared feed and nothing else reproduce the mean-field failure with a much larger inference bill), and the event label has to be something other than global mean alignment.

The Chen asymmetric-trading and multi-level herding mechanisms from the original spec, asymmetric buy/sell probability in bull and bear, and stock/sector/market opinion levels, are `SPEC`. They are worth having because they are the cheapest available route to a non-exchangeable population with a sector structure, which is exactly the precondition Q4 needs.

### M2. Geometric measurement pipeline `BUILT / CONTESTED`

Curvature, sign decomposition, Ricci flow, neck detection and the aggregate scalars are implemented, vectorised and cached. One geometry pass per (sweep value, seed); every experiment, operating point and table is a cheap functional of that cache. The design invariant that the whole instrument rests on, that similarity is distance, is a deliberate departure from the metric setting and it has a measured cost: on the current cache the direct edge is the shortest path only about three quarters of the time, and the defect is worse in the regime where the signal is claimed. Until that is restated under a metric-consistent convention, every reported curvature magnitude is an upper bound and has to be labelled one.

The flow descriptor is the part of this module that did not survive. Driving the flow with Ollivier curvature rather than the cheap combinatorial alternative costs several hundred times more and produces a snapshot ranking that agrees with the cheap backend at essentially zero. The descriptor itself scores at chance. Section 8 says what to do with it.

### M3. CSAD bridge `BUILT / CONTESTED`

The augmented regression $\mathrm{CSAD}_t = \alpha + \gamma_1|R_{m,t}| + \gamma_2 R^2_{m,t} + \gamma_3\bar\kappa_{\mathrm{OR}}(t) + \varepsilon_t$ is the clean, literature-anchored version of the original idea, and it is implemented with HAC standard errors across seeds. It replaces the Laplacian-energy-like term of the closest prior work with a curvature term, which is the specific novelty the compendium identified. The measured coefficient is sign-consistent and very small, and it is reported as a sign-consistency result across seeds rather than as a per-seed test. The accompanying mean-field proposition is a scaling identity whose remainder bound is not established, and it says so.

The honest complication, which the sufficiency result creates and which the original spec could not have anticipated: if curvature and dispersion are both readouts of the same scalar on this substrate, then a bridge between them is a relation between two views of one quantity, not a discovery. The bridge becomes load-bearing exactly on a substrate where they are not.

### M4. Detection and evaluation apparatus `BUILT`

Not in the original module list, and in practice the largest single body of work in the repository: sequential detectors (CUSUM, Kendall-tau slope, z-score, EWMA, Scheffer critical-slowing-down), a declarative baseline registry covering the classical and geometric comparators, an orientation table so every comparator is scored in the direction it was designed for, matched false-alarm-rate frontiers, censored detection delay, exact sign-flip permutation tests with Holm correction, bootstrap and cluster-robust intervals, and a claim ledger that grades each claim against a pre-registered target and exits non-zero when a necessary one regresses.

This module is worth naming as a contribution in its own right, because it is what turned a set of encouraging numbers into a set of tested ones.

### M5. Conditional-inference protocol `BUILT`

Also not in the original list, and the single most transferable thing the project has produced. It answers "does this signal survive its own controls" and it is validated against synthetic worlds with known answers rather than against intuition. Section 6 states it in full because every future claim in this programme has to pass it.

### M6. Joint tokenisation and the vocabulary-collapse conjecture `SPEC / RESEQUENCED`

The proposal specifies a hierarchical VQ tokeniser over price K-lines and agent-action summaries with a shared latent space, and conjectures that the effective vocabulary $V_{\mathrm{eff}}(\kappa) = \exp(H(p))$ decreases monotonically near $\kappa_c$, with a diverging derivative and a critical exponent above it. A fixed non-learned finite-scalar-quantisation codebook version of $V_{\mathrm{eff}}$ is implemented and used as a behavioural control, and it moves ahead of the geometric signal in cross-correlation, which is consistent with herding being partly a behavioural-homogenisation process. The learned tokeniser, the joint price-plus-action sequence and the critical-exponent claim are not built.

Resequencing note: $V_{\mathrm{eff}}$ is a functional of the action marginal. On an exchangeable population that marginal is the same scalar that density tracks, so the collapse conjecture is at risk of being another reparametrisation. Test it on a non-exchangeable substrate or the result will be uninterpretable.

### M7. Curvature-conditioned forecasting head `SPEC / RESEQUENCED`

An earlier version of the manuscript reported that a discrete forecasting head conditioned on the geometric triplet reduced cascade-window log-return error against detector-conditioned and price-only baselines. That result is not in the current manuscript, has no surviving summary in the results tree, and its claim is marked rescoped in the ledger. Treat it as unbuilt.

The resequencing argument is the same one as M6 and it is stronger here. A forecasting gain from conditioning on curvature, on a substrate where curvature is a noisy transform of density, is a gain from conditioning on density. The experiment is worth running the moment there is a substrate where that objection does not apply, and it is worth not running before then.

### M8. Curvature-aware graph neural network `SPEC`

Graph Neural Ricci Flow, or the adaptive Riemannian variant, on the dynamic agent graph, with node features carrying opinion, wealth, local curvature and degree, predicting next action at node level and regime at graph level. Nothing implemented. The literature review that identified it remains accurate and the physics-informed rewiring variant is the only one of the three with public code.

This module has a specific and underrated use in this programme that has nothing to do with prediction accuracy: it is the natural home for the structural targets of Q4, because node-level and edge-level outputs are what a scalar cannot produce.

### M9. Mean-field PINN and curvature-aware MARL `SPEC`

The Fokker-Planck solver for the mean-field limit, in forward mode for the price-and-magnetisation density and inverse mode to infer the coupling from observed data, and the multi-agent reinforcement learner that receives local curvature as an observation and is rewarded for exiting a tightening cluster. Both fully specified, neither implemented.

The inverse PINN is the more valuable of the two and the more defensible, because it produces an estimate of a latent structural parameter rather than a trading rule, and because "recover $\kappa$ from observed prices" is a well-posed question with simulator ground truth. The MARL module is the furthest from evidence in the entire stack; it should be the last thing built, and it should be built only after Q4 has an answer, because an agent conditioned on a signal that is a transform of edge count has learned to count edges.

---

## 5. The paper ladder

The original plan proposed one paper containing six contributions. The measurement says that was the wrong shape: a paper whose core claim is contested does not get stronger by adding five unvalidated modules to it. What follows is the same programme decomposed into publications that can fail independently.

### P1. The audit

**Claim.** Every paper putting Ricci curvature on a financial network reports that curvature moves at crises. None of them controls for the edge count of the same graph. We build the audit that has not been run, and on an agent-action substrate almost all of the signal is edge count, while a small and robust residue is not.

**Why this is the strongest paper currently available.** The negative result is the contribution, the positive residue is what makes the negative credible rather than a failure to build a good detector, the protocol is reusable and nobody has one, and it is pre-registered repeatedly and in public. It requires no new trajectories.

**Contents.** The substrate pivot as a coverage claim against the price family. The near-sufficiency result with its mechanism. The conditional-inference protocol as the method contribution, including the four statistics discarded for failing against ground truth. The surviving snapshot-level increment, stated with its size and its limits in the same sentence.

**Blocking work.** The final statistical guard (trajectory bootstrap with family-wise correction), the metric-consistency restatement, and regeneration of every withdrawn number in the repository.

### P2. The historical replication audit

**Claim.** Run the same protocol on the data the literature actually uses. Build rolling correlation graphs on decades of index constituent returns, label windows by crisis **onset** rather than by the crisis interval, and ask whether curvature separates onset windows from calm windows at matched density.

**Why it is the right first historical experiment.** The data is public and small, the sample is window-level and large rather than a case study, it tests the foundational claim of the field rather than a variant of one's own, and every outcome is publishable. If curvature adds nothing over density on an index correlation graph, that is a substantive finding about a widely cited result. If it adds something, the literature is validated and quantified for the first time.

**Design constraints that decide whether it holds up.** Cluster the bootstrap by episode, because windows inside one crisis are not independent; with a handful of episodes the episode-level $n$ is a handful however many windows there are, and the paper has to say so. Report window-level and episode-level results side by side.

### P3. The structural target

**Claim.** On a target that a global scalar cannot answer by construction, geometry earns its transport. Three tasks with simulator ground truth: which asset the herd forms on, which agents are in it, which asset moves second. The third is the fundamentalist-rebalancing contagion story that motivated the substrate in the first place.

**Preconditions.** A non-exchangeable population, which the block-coupling lever supplies. Per-action-class statistics persisted per snapshot, which is a signal schema bump and therefore one cache rebuild, to be bundled with the runway rebuild rather than paid for twice. Honest structural baselines, meaning community detection on the same graph, largest-component membership and per-class subgraph counts, not just density. A geometry claim that only beats a scalar on a structural task has beaten a straw man.

**Known cost.** Structure is bought with eligible trajectories. A block-coupled population needs substantially stronger coupling to reach global order at all, so the exchange rate between modularity and event rate has to be screened before geometry is spent.

### P4. The second substrate

**Claim.** A spatially local system is non-exchangeable by construction, and the price-correlation comparators cannot be built on it at all. If curvature returns a conditional verdict there and a reparametrisation verdict on the mean-field market, that single contrast is the paper: it shows precisely when geometry pays and when counting suffices, which is a more useful result than either half alone.

**Status.** The flocking substrate and two transfer experiments are implemented. The current transfer numbers are weak and under-powered, and the defensible part of the existing result is the capability claim rather than the discrimination number. Promoting this from an out-of-domain footnote to a second headline means running the full audit protocol on it, not re-running the transfer experiment.

### P5. The real agent-action study

**Claim.** The upstream claim tested on actions a researcher did not generate. A public blockchain is the one setting where individual agent actions are observable at scale, and on a single liquidity pool the price-correlation graph cannot be built at all, so the substrate pivot stops being an empirical contest and becomes definitional.

**Gates, all of which have to pass before a number is quoted.** Provenance: a synthetic episode generator exists in the repository that writes files in exactly the schema a real pull must produce, with a known action-to-price lead baked in, and the retrospective experiment silently falls back to a proxy that is not curvature when the geometry import fails. Run the provenance screen first, every time. Sparsity: an action stream from a pool is far sparser than a simulator's, which is the condition under which the naive agreement kernel builds a complete graph carrying no information. Episode count: a single depeg is an illustration, discrimination is undefined over one event, and a lead measured on one episode has no sampling distribution however tight the block bootstrap looks. Several pools and several episodes, with episode-clustered resampling, or no statistical claim.

### P6. The learned layer

Tokenisation, the forecasting head, the curvature-aware network, the inverse PINN, the reinforcement learner. Each is a paper. None should be attempted before P3 has an answer, because each one conditions on a signal whose informational content is exactly what P3 decides.

---

## 6. The evaluation protocol

This is the part of the programme that generalises beyond it. Any claim of the form "signal $X$ carries early warning" has to clear all of it.

**Step 1. Name the free family and read its degrees of freedom off the matrix.** Compute the pairwise rank correlations among the control statistics and cluster them into collinear blocks, rather than reporting a scalar effective rank against a cutoff. A family of five statistics that splits into two blocks means "loses to zero of five" has to be restated as "loses to zero of two", in the abstract as well as in the table.

**Step 2. Condition, and refine.** Stratify all pre-event snapshots into bins of the control, compute discrimination within each bin, pool by stratum weight, and repeat over a ladder of bin counts. The **direction** of the refinement curve is the verdict, which is what makes the test robust to the bin-width choice that usually sinks stratified comparisons: a reparametrisation decays toward chance as bins refine, genuine conditional information rises and stabilises. Watch stratum coverage; when strata start being dropped the ladder has run out and the last fully covered rung is the answer.

**Step 3. Calibrate the null.** Reshuffle each value within its own control stratum, so the marginal, the control relationship and the stratum-thinning all survive while the conditional information does not. Its true conditional discrimination is chance at every rung, and it thins strata in exactly the same places. Any rung where the real separation sits inside the null band measured nothing at that resolution.

**Step 4. Test the increment against the whole family, out of fold, folds blocked by trajectory.** Conditioning on one control is not conditioning on the family: a channel can separate the label at matched density and still be nothing more than the component statistic. On synthetic data built exactly that way, the density-only test returns a confident and entirely spurious result while the correct full-family test returns approximately zero.

**Step 5. Give the control model a flexible basis.** A linear-in-logit control cannot represent a smooth monotone function of a control it already has, so a channel that is a pure deterministic function of the controls can raise held-out discrimination by handing the model a nonlinear basis. Measured on synthetic data, that confound is the same order of magnitude as a real increment in this domain. Run both bases side by side; an increment that survives an expanded basis is information, one that does not was the control model's inflexibility reported as a discovery.

**Step 6. Audit the sample for colliders.** If the analysis window is defined by the outcome, being in the sample already encodes the label, and any channel with a time trend separates the classes through selection alone while knowing nothing about the label. Report the class shares and the mean index gap between classes. Repair it two independent ways, by controlling for the time index and by resampling a time-matched window for the negatives, and require survival of each separately. A result that needs both is weaker than one that survives either.

**Step 7. Interval, then correction.** Bootstrap over trajectories, never over snapshots, because snapshots inside a run are dependent and a snapshot bootstrap reports an interval several times too tight. Apply a family-wise correction across the channels tested.

**Step 8. Pre-register the reading before the run.** Write down what each outcome will mean, then run. This is unusual enough in this literature to be a selling point rather than an overhead.

### The four traps, recorded so they are not reinvented

| trap | what it does |
|---|---|
| **Scoring a residual** | Residualise the channel on the control and score the residual. On synthetic data built so the correct answer is "no conditional information", it returns near-perfect discrimination. Two independent mechanisms cause it: the control relationship is nonlinear so a baseline-window fit extrapolates into a range it never saw and the error is itself monotone in the control; and any peak statistic converts a variance difference into a discrimination difference. Keep the residual for its $R^2$, never score it. |
| **Product-grid stratification on several correlated controls** | The grid empties out. It called an explained channel real information and a real channel explained, both backwards. |
| **Permuting the channel across trajectories** | Each row keeps its own pre-event mask while the values come from another run, so the channel's time trend becomes label-correlated and the null outscores the truth, including for pure noise. |
| **The outcome-defined sample** | See Step 6. This one is the most dangerous because it is invisible: nothing in the output looks wrong, and roughly two thirds to three quarters of the apparent effect was it. |

### Two reading rules

Discrimination of the negated score is one minus discrimination of the score, exactly, so never take a maximum over the two directions and report the winner: that invents a selection that would have to be priced. Work on the separation from chance and read the direction off the sign.

Recall is read against the attainable ceiling, never against one. A design fix that raises the ceiling and the recall together has not made the detector more efficient, and saying so is the difference between a result and a presentation.

---

## 7. Use cases

Organised by distance from current evidence rather than by attractiveness. Each entry states what would have to be measured, what the ground truth is, and the honest blocker. Nothing here is a recommendation to trade, and the financial entries in Tier B in particular describe research designs rather than strategies; anything downstream of them would need out-of-sample validation, transaction-cost modelling and a risk framework that this programme does not provide.

### Tier A: supported by the instrument as it exists

**A1. Crowding and coordination monitoring inside a simulator.** The direct use. Any multi-agent simulation that logs discrete per-agent actions can be instrumented, and the output is a timestamped alarm plus a decomposition into cohesion and bridging. Ground truth is the simulator's own order parameter. This is the setting in which every number in `GEOMHERD_CURRENT_STATE.md` was measured.

**A2. Multi-agent LLM system monitoring.** A population of model-driven agents that starts acting as one is a failure mode in its own right, independent of finance: convergent recommendation, collusive pricing, degenerate consensus in a deliberation system, a swarm of tool-using agents that all pick the same action. The construction needs only the action stream, which such a system emits by definition, and it needs no access to the agents' reasoning, which makes it usable as an external monitor. This is the most immediately deployable non-financial use and it is under-developed in the current programme.

**A3. Algorithmic monoculture and model-herding diagnostics.** As allocation and decision-making concentrate on a small number of models, correlated behaviour becomes a structural risk rather than a behavioural one. The agent graph is the natural object here because the agents are identifiable and their actions are observable to whoever operates the platform.

**A4. Instrument and benchmark.** The evaluation protocol of Section 6, and the substrate probe that screens a configuration for whether geometry can pay before any transport is spent, are usable by other groups on other systems. The probe answers "is this population exchangeable, and is the target a scalar" in seconds, which is the question that decides whether the rest of the pipeline can return anything.

### Tier B: plausible, with a defined bridge and a named blocker

**B1. Systemic-risk early warning.** The original motivating use. The bridge is: agent-action graph, curvature and its decomposition, alarm, compared against price-graph and flow-based detectors at a matched false-alarm budget. Current status: the substrate pivot holds as a **coverage** claim against price-graph detectors, meaning the agent-graph detector fires on trajectories the price detectors miss entirely; it does not hold as a lead claim, and it does not hold against the free statistics of the same graph. Blocker: a real setting in which per-agent actions are observable at supervisory scale. A regulator or an exchange sees order flow with participant identifiers, which is precisely the input; an outside researcher does not.

**B2. Contagion routing rather than contagion level.** The more distinctive version of B1, and the one a scalar cannot do. The question is not "how fragile is the system" but "along which edges will the shock travel, and which node moves second". The negative-curvature set is the object that answers it. This is task T3 of P3, it has simulator ground truth, and it is the clearest place where geometry is not competing with counting.

**B3. Crowded-trade and capacity analysis.** Where positions are disclosed periodically, a fund-overlap graph is an agent graph with a coarse clock. Curvature on it measures how tightly a set of managers has converged on the same book, which is the standard crowding question asked with a different instrument. The blocker is the clock: quarterly disclosure is far too coarse for an alarm, so the honest use is descriptive and cross-sectional rather than sequential.

**B4. Correlation and dispersion.** Herding is a correlation event before it is a volatility event, and the instrument measures the thing that produces correlation rather than correlation itself. The research design is: does the geometric state variable predict realised dispersion, or the spread between index-implied and constituent-implied correlation, better than the state variables currently used? The existing bridge to the classical dispersion regression is the first step of exactly that argument, and its measured coefficient is sign-consistent and small. Blocker: the same observability problem as B1, plus the requirement that the prediction be out of sample and net of the free statistics.

**B5. Option pricing and option risk.** The proposal names this and it deserves a precise statement rather than an aspiration. A geometric coordination index is a candidate **state variable**, not a pricing model. Four concrete routes, in increasing order of difficulty:

  1. *Regime conditioning.* Use the coordination state to condition an existing model's parameters: correlation regime for a basket or index, jump intensity for a crash-sensitive book, mean-reversion speed of variance. This is a filtering problem with an observable proxy, and it is the least demanding of the four.
  2. *Stochastic correlation.* Herding is the mechanism that makes cross-asset correlation stochastic and asymmetric. A model in which the correlation factor is driven by an observable coordination process is a cleaner story than a latent factor fitted to prices, and its natural test is dispersion pricing: index volatility against the constituent basket.
  3. *Skew and tail premia.* If bridging structure predicts which shocks propagate, it predicts the conditional probability of the joint moves that skew and tail premia are compensation for. The test is whether the state variable improves conditional tail forecasts, not whether it improves fit.
  4. *Hedging and margin.* Correlated-flow regimes are when hedges fail and margin models breach. A state variable that flags them early is useful to a risk function even when it is useless to a pricing desk.

  The honest blocker is unchanged and it is not small: none of this is supported by anything measured so far, all four routes require an observable action stream that public equity markets do not provide, and each has to be shown to add value net of the free statistics before it is worth a line in a paper. The right first step is B4, not any of these.

**B6. Decentralised finance and on-chain markets.** The one financial setting where the input actually exists: every action is public and attributable to an address. This is P5. Both the opportunity and the failure modes are documented there.

### Tier C: legitimate research directions, currently unsupported

**C1. Bubble timing.** Coupling the geometric state to a log-periodic power-law singularity fit, on the argument that both are measuring approach to a critical point from different sides. Attractive and entirely untested here.

**C2. Collective motion and robotics.** Flocking, swarm coordination, autonomous fleet behaviour. The construction is defined and the substrate is implemented; what is missing is a use case with a decision attached rather than a transfer demonstration.

**C3. Opinion dynamics, misinformation cascades and platform integrity.** Same instrument, actions replaced by posts, shares or votes. The coordination-versus-organic-consensus distinction is the same distinction as herding-versus-fundamentals, and the bridging channel maps onto cross-community spread. Nothing built.

**C4. Estimating latent coupling from observed prices.** The inverse mean-field problem of M9. This is the most academically interesting Tier C item because it inverts the whole programme: instead of detecting a regime, estimate the structural parameter that produces it.

**C5. Curvature-aware agents.** Agents that observe their own local geometry and act on it. Furthest from evidence, and it needs Q4 answered first for the reasons in M9.

---

## 8. What the measurement has already changed

Six things the original proposal did not and could not know. Each one is a constraint on everything above.

**The substrate has to be non-exchangeable.** Coupling every agent to the population mean makes the agents exchangeable conditional on the common field path. The agreement graph is then a threshold graph on a single latent scalar, every functional of it is a transform of that scalar, and no amount of optimal transport recovers information the graph does not contain. This is not a defect in the geometry; it is a property of the generator. Any substrate in this programme from here on has to have an interaction structure that is not "everyone sees the average".

A correction to a tempting shortcut: adding a coupling network is necessary and not sufficient. Measured directly, block, ring and small-world couplings produce the same clustering excess as mean field, because the action alphabet is discretised before the graph is built and that discretisation dominates the graph's structure. Topology is a lever for a structural target, not a repair for a scalar one.

**The target must not be a global scalar.** If the label is "did the population align", it is answered by counting, and it is answered slightly better by counting than by geometry. Questions of the form which, whose and in what order cannot be answered by a scalar at all, and they have ground truth already sitting in the simulator. Changing the target is the highest-value single move available to this programme.

**The density control is mandatory, everywhere, for everyone.** This is the field-level observation that becomes P1. It also applies inward: every future claim in this programme, including the tokenisation, forecasting and network modules, has to be stated net of the free family or it will be dismantled by the first reviewer who thinks to check.

**The flow descriptor is retired from the contributions list.** Two backends for the same flow rank snapshots at essentially zero agreement, the expensive one costs several hundred times more, and the descriptor scores at chance. Keep the flow as a described property of the instrument and as a visualisation; remove it from the claims. Note carefully what this does **not** say: it does not say neckpinch structure is uninformative in general, it says the singularity **time** as currently computed on this substrate is not a usable signal. If the neck is the object of interest, the honest next test is the neck's **location** on a substrate with real community structure, which is a structural target and belongs to P3.

**Exact optimal transport is not obviously buying anything.** A cheap combinatorial curvature matches the Ollivier construction on regime discrimination to three decimal places while costing a fraction as much, and an entropic approximation matches the exact solver to within a small margin. Any future claim that the exact transport is necessary has to be a measured claim, not an assumption inherited from the method's provenance.

**The learned layer moves behind the measurement, not in front of it.** The original plan put tokenisation, the Transformer, the graph network, the PINN and the reinforcement learner in the same paper as the measurement. Each of them conditions on the geometric signal, so each of them inherits whatever the sufficiency question decides. Building them first means five unvalidated modules attached to a contested core; building them after means each one starts from a signal whose informational content is known.

---

## 9. Risk register

| risk | severity | mitigation |
|---|---|---|
| The residue does not survive the last statistical guard | high | P1 still stands as a pure audit: a well-executed negative with a validated protocol is publishable, and the discarded-statistics section is a contribution on its own |
| Structural targets also fail against honest structural baselines | high | Then the geometry is an instrument rather than a contribution, and the programme's output is P1 plus P2, which is a real body of work; say so rather than continuing to search |
| The historical audit finds curvature adds nothing over density on index correlation graphs | low as a risk, high as a result | This is the outcome that makes P2 most worth publishing |
| No real agent-action data with enough independent episodes | medium | Widen across pools and episodes; if the episode count stays small, report it as an illustration and keep the statistical claim on simulation |
| The LLM substrate is expensive and returns degenerate trajectories again | medium | Scope it as its own project with the two design requirements from M1 fixed in advance; do not treat it as a config change |
| The metric-consistency defect is raised by a reviewer before it is restated | medium | It is free to compute, the required matrix is already built, and restating it costs one pass |
| Withdrawn numbers ship in a public release | high | They currently sit in the repository README and the headline figure; regenerate from the ledger before anything is released |
| Reviewers read the negative result as a failed paper | medium | Frame from the first sentence as an audit of a field rather than a horse race within it; the positive residue is what makes the negative credible |

---

## 10. Success and kill criteria

Stated so that each phase can fail cleanly.

**P1 succeeds** if the surviving increment holds under a trajectory bootstrap with family-wise correction, the protocol is validated against synthetic worlds with known answers, and every withdrawn number is regenerated. **P1 is killed** if the bootstrap lower bound crosses zero and the correction rejects fewer than a small handful of channels, in which case the paper becomes a pure negative with the protocol as its only positive contribution, which is still a paper.

**P2 succeeds** on any outcome, provided the episode-level and window-level results are reported side by side and the onset labelling is used. **P2 is killed** only by a data problem: too few independent episodes to support even an episode-clustered interval.

**P3 succeeds** if curvature beats community detection, largest-component membership and per-class subgraph counts on at least one of the three structural tasks, out of fold, under the Section 6 protocol. **P3 is killed** if it does not, and the consequence is explicit: detection is demoted to a sanity check and the programme's geometry claim reduces to the mechanism result.

**P4 succeeds** if the audit protocol returns a conditional verdict on the spatially local substrate while returning a reparametrisation verdict on the mean-field market. That contrast is the paper; either half alone is not.

**P5 succeeds** if the provenance screen passes on genuinely observed data, several independent episodes are available, and the sparsity gate is cleared with an appropriate agreement kernel. **P5 is killed** at any of those three gates, and being killed at a gate is the correct outcome rather than a setback.

**P6 is not scheduled** until P3 returns.
