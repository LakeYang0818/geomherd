# GEOMHERD — GOLDEN SOURCE

**Status:** v1.0 · single source of truth · supersedes and replaces *everything* previously
generated for this project.

**What this file replaces.** `ORACLE.md`, `ORACLE-2.md`, `HANDOFF.md`,
`STAGE1_DELIVERABLE_{A,B,C,D}_REPORT.md`, `STAGE1_DELIVERABLE_C_BENCHMARK_MEMO.md`,
`STAGE1_WORKSTREAM_P_REPORT.md`, `STAGE2_DELIVERABLE_2A_AUDIT.md`, and every prior chat
summary. Those documents were written at different times against different snapshots of the
code and contradict each other in places. Their surviving content has been reconciled,
corrected, and merged here. **Delete them.** If a future agent is handed one of them, it is
stale by definition.

**Who this is for.** Any agent or human picking up GeomHerd at any stage. Read Part 0, then
the part matching your job. Everything needed to act is in this file; the only external
inputs are the code repository, the manuscript sources, and the owner's decisions logged in
§6.9.

**How to treat it.** Sections marked **[INVARIANT]** are non-negotiable. Sections marked
**[OWNER DECISION]** must never be guessed — escalate. Numbers marked ⚠️ are the current
manuscript's values that have *not yet been regenerated* and must not be quoted as results.

---

## TABLE OF CONTENTS

- **PART 0 — ORIENTATION** — what this is, where we are, what is and isn't true
- **PART I — THE STORYLINE** — the paper explained from zero background
- **PART II — THE PERK** — why this work stands out, and the defence of it
- **PART III — PERFORMANCE** — benchmarks, measurement dimensions, claims, SOTA targets
- **PART IV — FULL PICTURE & SCOPE LINE** — the whole programme, and what Paper 1 covers
- **PART V — EXECUTION PLAN (Stages 2–6)** — what each remaining stage must deliver
- **PART VI — REFERENCE** — invariants, risks, experiments, macros, assets, glossary, deadlines,
  open decisions
- **APPENDIX** — how the contradictions between the superseded documents were resolved
- **CLOSING NOTE** — the two facts that matter most

---

# PART 0 — ORIENTATION

## 0.1 The project in one paragraph

GeomHerd is a measurement instrument for multi-agent simulations. It takes the *action
stream* of a multi-agent system (who bought, who sold, who held, at every step), builds a
time-varying graph in which two agents are linked when they have been acting alike, and
measures the **Ollivier–Ricci curvature** of that graph. Positive curvature marks tightly
overlapping neighbourhoods — a herd forming. Strongly negative curvature marks the bridge
edges along which one cluster's behaviour spreads to another — a contagion route. Both are
fed to sequential change-point detectors, so the output is not a description but an **alarm
with a timestamp**. The central empirical claim is that this alarm fires *before* any
price-based herding detector, because the agent graph is causally upstream of prices. The
paper (*"GeomHerd: A Forward-looking Herding Quantification via Ricci Flow Geometry on Agent
Interactive Simulations"*, arXiv:2605.11645) demonstrates this on a physics-grounded
financial agent-based model, transfers it out-of-domain to Vicsek flocking, anchors it to the
25-year-old CSAD herding statistic through a mean-field scaling identity, and sketches a
real-data (13F fund-overlap) template.

## 0.2 The six-stage masterplan and where we are

| Stage | Objective | State |
|---|---|---|
| **1. Understand the model** | Produce this golden-source document | ✅ **This file** |
| **2. Codebase ready + experiments run** | Every claim computable from one shared cache and graded ≥ MILD WIN | 🔄 **NEXT** — code ~80% repaired, **zero headline numbers regenerated** |
| **3. arXiv manuscript — golden source** | Propagate real numbers, rescope overclaims, rigor + readability pass, production-ready arXiv LaTeX | ⛔ Blocked on Stage 2 **and** on the manuscript source (not supplied — see §6.5) |
| **4. AAAI-2027 submission-ready** | Reshape into AAAI two-column, double-blind, desk-reject-proof | ⛔ Blocked on Stage 3; hard external deadlines in §6.8 |
| **5. Extension for AAAI preference** | More financial use cases; the real-data forward-looking evidence reviewers asked for | Not started |
| **6. Code repo as a library** | Generalise the reproduction-only repo into an installable, documented tool with worked examples | Partially started (registry, DI seams, release scripts) |

Stages are strictly ordered: each must be *fully* accomplished before the next begins. The
one permitted overlap is Stage 6 groundwork, which is parallel and never on the critical path.

## 0.3 State of truth — the five things that are true, and the five that are not

**True (verified in the provided material):**

1. The scientific design is coherent and the pipeline is implemented end-to-end: substrate →
   agent graph → Ollivier–Ricci curvature → sign-decomposed scalars → CUSUM/Kendall detection
   → lead-time panel → LaTeX macros.
2. Curvature is computed **exactly** (1-Wasserstein by linear programming), with a validated
   entropic fallback. Correctness was checked against closed-form transport costs and textbook
   curvature signs (cycle κ̄=0, complete graph K₅ κ̄=+0.625, barbell bridge uniquely most
   negative).
3. The honesty machinery exists and works: exact sign-flip permutation p-values (exhaustive
   enumeration for n ≤ 20), Holm family-wise correction, cluster/paired bootstrap CIs,
   rank-based AUROC with bootstrap CI, provenance JSON beside every emitted macro.
4. Eight comparators are implemented behind a registry, spanning every relevant family:
   return-dispersion, trading-flow, geometric price-graph (×3), point-process geometric,
   same-substrate information-theoretic, and a traditional critical-slowing-down control.
5. A gate/adjudication harness exists that grades the twelve claims and refuses to pass unless
   every one of them is at least a mild win or is explicitly rescoped.

**Not true (do not assume otherwise):**

1. **No headline number in the manuscript has been regenerated by the current code.** Every
   value in the abstract and tables is either a legacy result from a superseded pipeline or a
   hard-coded fallback. Treat all of them as ⚠️ until the cache runs.
2. **The manuscript's own tables contradict its abstract** (see F1/F2, §6.2). One reviewer has
   already said, in writing, that as reported they cannot tell whether the method works.
3. **The paired comparison against the two geometric baselines is not statistically
   significant**, and the manuscript currently claims significance for a row that loses it
   under the multiple-comparison correction the paper says it applies.
4. **The forecasting head does not exist in code.** The figure it backs is unbacked.
5. **The manuscript source was not supplied** to this session (a CV was uploaded in its place),
   and the code dump is partial (~55 files of a much larger tree). See §6.5.

## 0.4 Reading guide by role

| If you are… | Read |
|---|---|
| Writing or reviewing the paper's prose | Part I, Part II, §3.4, §6.2 |
| Running experiments / fixing code | §0.3, Part III, §5.1, §6.1, §6.3 |
| Doing the LaTeX / venue reshaping | §5.2, §5.3, §6.4, §6.8 |
| Planning what comes after the paper | Part IV, §5.4, §5.5 |
| Deciding something | §6.9 (open owner decisions) — do not guess |

---

# PART I — THE STORYLINE

> The purpose of this part is that a reader with **no background in either Ricci geometry or
> multi-agent simulation** can, after ten minutes, explain what we measure, on what, and why it
> is meaningful. Every later document — abstract, introduction, talk, README — should be a
> compression of this part, not a re-derivation of it.

## 1.1 The phenomenon: herding is a phase transition

Markets crash not because someone plans a crash but because independent decisions stop being
independent. Traders watch each other. When the tendency to imitate crosses a threshold, the
system changes character: below it, individual quirks cancel out and the market absorbs
shocks; above it, one agent's move recruits its neighbours, whose moves recruit theirs, and a
local nudge becomes a market-wide cascade.

Physics has a precise name for this — a **phase transition** — and a well-studied model class
for it. In the Cividino–Westphal–Sornette (CWS) model, each noise trader holds an opinion
vector on the unit sphere (its allocation across assets) and updates it under a Hamiltonian
whose coupling constant κ is exactly "how much I weigh what my neighbours think". Sweep κ and
three regimes appear: **subcritical** (idiosyncratic, no bubbles), **near-critical**
(asynchronous local bubbles), **supercritical** (synchronised, cascading). The transition sits
at a critical value κ_c.

The counter-intuitive part, and the reason this model was chosen: the contagion is transmitted
by the *cautious* agents. When noise traders herd into asset A, its price rises; the
risk-averse fundamentalists rebalance by selling A and buying B, C, D; that buying pressure
lifts B, C, D, which attracts noise traders there. Prudence is the transmission channel.

**Why this matters for the paper:** it gives us a testbed with a *ground-truth event*. We know
which trajectories are heading for a cascade and we can define, unambiguously, the moment the
cascade begins (an order parameter crossing a threshold). Without a ground-truth event you
cannot measure "how early" anything is — which is precisely why the existing literature reports
coincidence rather than anticipation.

## 1.2 The measurement problem: everybody measures downstream

The standard herding toolkit measures **prices**:

- **CSSD / CSAD** (Christie–Huang 1995; Chang–Cheng–Khorana 2000): when everyone herds,
  individual returns cluster around the market return, so cross-sectional dispersion falls
  faster than linearly in market moves. Twenty-five years of empirical herding research runs
  on this regression.
- **Correlation-graph methods**: build a graph over *assets* with correlation-derived edges and
  compute a network statistic on it — Laplacian energy (Lap-CSAD), or, closer to us,
  **Ollivier–Ricci curvature** (Sandhu et al. 2016; Srinivasan 2026; and the extensions of
  Samal, Wang, Akgüller, Sánchez García).

Both families share one structural weakness. **Prices are the output of the coordination
process, not the process.** Correlation among returns is what herding *leaves behind*. By the
time it is measurable, the coordination has already happened. Sánchez García & Gherghe (2024)
looked at exactly the Sandhu curvature indicator and concluded it is **ex-post, not
predictive** — a diagnosis, not a warning.

The image to keep: you can diagnose a traffic jam from the pattern of brake lights, but the
jam was decided a mile back, when drivers started matching each other's speed.

## 1.3 What multi-agent simulation changes: a new observable

Here is the hinge of the whole paper, and the part that must be explained carefully because it
is what connects a piece of pure geometry to a piece of applied agentic AI.

In a real market you cannot see who is copying whom. Order flow is anonymised, intent is
private, and the interaction graph is unobservable. So the literature had no choice: it
measured the shadow (prices), because the object (agent coordination) was invisible.

**In an agent-based or LLM-driven simulation, the object is not invisible — it is the primary
output.** A simulator that runs N persona-conditioned agents *emits, at every step, exactly who
did what*. The action stream is native. The interaction structure that real markets hide is,
in a simulated world model, sitting in memory and normally thrown away.

That reframes the contribution:

> A multi-agent simulator is a **world model whose internal coordination state we usually
> discard**. GeomHerd is the instrument that reads it.

And it reframes who should care. As LLM-agent simulations become a standard tool — for market
microstructure, policy sandboxes, social dynamics, AI-monoculture risk — those simulators need
**instruments**: well-defined, comparable, statistically-grounded measurements of emergent
coordination, plus a protocol for deciding whether one instrument is better than another.
GeomHerd contributes one instrument and one protocol. Finance is the testbed, not the thesis.

## 1.4 Why *geometry*, and what curvature sees that correlation cannot

The natural objection: if you have the action stream, why not just compute a correlation or an
entropy and be done?

Because coordination has **shape**, and scalars destroy it. Two systems can share the same
average pairwise agreement while being structurally different:

- one large, tightly interlocking clique — a single herd;
- two medium cliques joined by a handful of edges — two herds and a fuse between them.

The first is dangerous when it turns; the second is dangerous *now*, because a shock in one
cluster has a short, high-traffic path into the other. Mean correlation cannot tell them apart.
Edge-level curvature can.

**Ollivier–Ricci curvature, in one sentence with no manifolds:** put a lazy random walker on
each endpoint of an edge, look at the two probability clouds over their neighbourhoods, and ask
how expensive it is to transport one cloud onto the other relative to the length of the edge.

κ(i,j) = 1 − W₁(μ_i, μ_j) / d(i,j)

- **κ > 0 — cheap transport.** The neighbourhoods overlap; i and j's social worlds are the same
  world. This is *herding* in its structural form. (In smooth geometry this is a sphere:
  geodesics converge.)
- **κ < 0 — expensive transport.** The neighbourhoods are disjoint and the edge is the only way
  across; it is a **bridge** — a bottleneck carrying all the traffic between two communities.
  This is *contagion infrastructure*. (Smoothly: a saddle; geodesics diverge.)
- **κ ≈ 0 on a heavy edge — a neckpinch candidate.** Under Ricci flow this is where the
  geometry is about to tear.

So curvature is not a fancier correlation. It is a **signed, local, structural** quantity that
distinguishes *cohesion* from *conduction* on the same graph, at the same instant, on a
per-edge basis. That distinction is what the whole method is built on.

**The Ricci-flow half.** Ricci flow evolves the metric so that positively curved regions
contract and negatively curved regions stretch: `w ← w(1 − ε·κ)`. Run it forward from the graph
you have *right now* and cliques tighten while bridges thin until one pinches off — a
**neckpinch**. The number of iterations until the first pinch, **τ_sing**, is a *time-to-
collapse estimate produced by evolving the current geometry forward*. This is the sharpest
statement of the paper's forward-looking posture: prior financial work uses Ricci flow and
surgery to *segment* a historical graph into communities; we use it as a **forecast operator**.

**The picture to keep:** a crowd in a square. Correlation asks "are people moving the same
way?" Curvature asks "how tightly is the crowd packed, and where are the narrow corridors
between the packed parts?" Ricci flow asks "if the packing keeps going, how many more seconds
until a corridor closes?" You can see all three before anyone reaches the exit.

## 1.5 The four things we compute

Two are the primary signals; two are companions. All four come from the same single expensive
pass over the geometry.

| Signal | Plain language | Definition | Role |
|---|---|---|---|
| **κ̄⁺** (`kappa_pos_mean`) | how tight the herd is | mean κ over edges with κ > +0.1 | **primary herding detector** |
| **β⁻** (`beta_minus`) | how much contagion wiring exists | fraction of edges with strongly negative κ | **primary contagion detector** |
| **τ_sing** | how many flow steps until the geometry tears | first neckpinch iteration under forward Ricci flow | forward-looking descriptor |
| **V_eff** | how much behavioural variety is left | exp(H(p)) over a fixed, non-learned 3-D FSQ codebook, K = 4³ = 64 | information-theoretic companion; contracts during cascades |

**Why the sign decomposition matters and is itself a contribution.** Prior geometric work
reports one number: the global mean curvature. Averaging over signed edges cancels the two
phenomena against each other — a tightening herd (positive) and a thickening bridge structure
(negative) partially annihilate in the mean. Splitting the spectrum at ±0.1 gives **two
detectors with genuinely different behaviour**: κ̄⁺ is precise and κ⁻/β⁻ is early and
high-recall, so together they cover different corners of the precision/recall plane. No
single-scalar baseline can make a coverage argument.

## 1.6 From a signal to an alarm: the detection layer

A signal that "rises during the crisis" proves nothing. To claim anticipation you need a
detector, an event, and a false-alarm budget. GeomHerd uses standard, defensible machinery:

1. **Baseline.** Fit mean and σ of the signal over a pre-stress window.
2. **Detector.** One-sided **CUSUM** (Page 1954) with slack k·σ and threshold h·σ, firing at the
   first cumulative deviation that exceeds the threshold. For the contagion side, CUSUM is
   **OR-combined with a Kendall-τ slope test** so a slow monotone drift also fires.
3. **Event.** τ\* = first time the substrate's order parameter crosses θ_event = 0.5 — a
   property of the *simulator*, not of our signal.
4. **Lead.** Δ = τ\* − alarm_t, measured only on trajectories where the detector fired before
   the event.
5. **Cost.** False-alarm rate on subcritical trajectories, which have no event, disclosed
   alongside every recall number.
6. **Operating points are named, pre-registered, and printed on every table row.** The
   recall-oriented point (k_σ, h_σ) = (0.5, 4.0) and the precision-oriented point (2.0, 4.0) are
   different trade-offs on the same signal, not different results.

Item 6 exists because its absence is what produced the reviewer's central complaint (§3.7).

## 1.7 The theoretical anchor: the CSAD bridge

Why should anyone believe this geometric quantity has anything to do with herding as economists
have measured it for 25 years? Because under a mean-field approximation the two are the same
object seen from different sides:

**CSAD_t = σ_ξ √(2/π) · (1 − κ̄_OR(t))^{1/2} + O(N^{−1/2})**

Cross-sectional absolute deviation — the workhorse dispersion statistic — is *monotonically
decreasing* in mean curvature. As the geometry tightens, dispersion collapses. The classical
measure and the geometric measure are mirror images, but the geometric one is computed on the
upstream object and is therefore available earlier.

**[INVARIANT] Honesty about its status.** This is a **dominant-order scaling identity, not a
theorem.** The step that computes the closed-form W₁ between near-degenerate kernels lacks a
remainder bound. The manuscript says so, and no editing pass may quietly upgrade it to
"theorem" or "proof". Its job is to make the interpretation principled and to generate a
falsifiable prediction — which we then test:

> Augmented CCK regression: CSAD_t = α + γ₁|R_m,t| + γ₂R²_m,t + **γ₃·κ̄_t** + ε_t, prediction
> **γ₃ < 0**, with |γ₂| shrinking when curvature is included (curvature absorbs part of what
> the quadratic term was proxying).

This is deliberately framed as **sign-consistency across seeds**, not as a hypothesis test,
because individual seeds are not Newey–West-significant. Keep that framing.

## 1.8 The same story, told four ways

**To a geometer.** We take a discrete Ollivier–Ricci curvature on a time-varying weighted graph
whose edges are behavioural agreement, decompose the curvature spectrum by sign into a
cohesion functional and a bridge-density functional, and use the forward discrete Ricci flow's
first neckpinch time as a stopping-time estimate. The distance convention is
`d(i,j) = w(i,j)` — similarity as distance — which is the choice that makes curvature read
agreement-density and preserves the sign of the herding signal.

**To an agents/LLM researcher.** Multi-agent simulators produce an action stream we normally
discard. We turn it into a dynamic interaction graph and measure the geometry of emergent
coordination, giving a quantitative, comparable early-warning signal for when a population of
agents is about to synchronise — with a benchmark protocol for judging such signals against
each other. It runs on any substrate that emits discrete actions: hand-coded ABM, LLM personas,
or flocking particles.

**To a quant.** It is a herding indicator computed on order intent rather than on realised
returns, evaluated like a change-point detector — lead time under false-alarm control — against
CSAD, LSV, and the curvature-on-correlation-graph literature, with paired bootstrap CIs and
multiple-comparison correction.

**To a sceptical reviewer.** The claim is not "curvature is high during crashes". The claim is
"an alarm defined only on data up to time t fires a measurable number of steps before an
independently-defined event, more often and earlier than the same alarm rule applied to
price-derived signals, and this survives multiple-comparison correction or is honestly reported
as not surviving it."

## 1.9 The pipeline, end to end

```
   ┌──────────────────────────────────────────────────────────────────────┐
   │  SUBSTRATE  — any system emitting a discrete action per agent per step│
   │  CWS agent-based market (headline) · Vicsek flocking (out-of-domain)  │
   │  LLM persona simulator · 13F fund holdings (real disclosure data)     │
   └───────────────┬──────────────────────────────────────────────────────┘
                   │  actions A[t, i]         (prices are used only by the baselines)
                   ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │  AGENT GRAPH   G_t over N agents, every Δt = 10 steps                 │
   │  edge weight = action agreement over a window T_w = 100               │
   │  sparsify at w₀ = 0.5   ·   distance d(i,j) = w(i,j)   [INVARIANT]    │
   └───────────────┬──────────────────────────────────────────────────────┘
                   ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │  GEOMETRY   κ(i,j) = 1 − W₁(μ_i, μ_j)/d(i,j),  laziness α = 0.5       │
   │  W₁ exact by LP (entropic fallback for large graphs)                  │
   │  ONE pass per (sweep, seed) → cached  [INVARIANT: never recompute]    │
   └───────────────┬──────────────────────────────────────────────────────┘
                   ▼
   ┌───────────────┴───────────────┬────────────────┬─────────────────────┐
   │  κ̄⁺ herding      β⁻ contagion │  τ_sing flow   │  V_eff vocabulary   │
   └───────┬───────────────┬───────┴────────────────┴─────────────────────┘
           ▼               ▼
   ┌──────────────┐  ┌───────────────────────┐
   │ CUSUM(k,h)   │  │ CUSUM OR Kendall-τ    │
   └──────┬───────┘  └───────────┬───────────┘
          └───────────┬──────────┘
                      ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │  EVALUATION  lead Δ = τ* − alarm_t · recall · FAR · score-AUROC       │
   │  paired vs 8 comparators · bootstrap CI · exact permutation p · Holm  │
   └───────────────┬──────────────────────────────────────────────────────┘
                   ▼
        tables + LaTeX macros + provenance JSON  →  manuscript
```

---

# PART II — THE PERK: WHY THIS WORK STANDS OUT

> Use this part whenever you have to answer "what is new?" or "better than prior work *at
> what*?" Every sentence here must be traceable to a claim in Part III or to a capability that
> is demonstrably present. Nothing in this part may be stated more strongly than §3.4 supports.

## 2.1 Three layers of differentiation

Prior work can be beaten on three independent layers. Most papers offer one; GeomHerd's case
rests on holding all three at once.

| Layer | Prior art | GeomHerd | Why it is not incremental |
|---|---|---|---|
| **Substrate** — *what you measure on* | asset correlation graph, built from returns | **agent interaction graph**, built from actions | The correlation graph is an emergent shadow of the agent graph. Moving upstream is a change of causal position, not a change of estimator. |
| **Evaluation** — *what you claim* | "curvature moves during crises" (coincidence) | "an alarm fires N steps before an independently-defined event, at a disclosed false-alarm rate" (anticipation) | A detection-theoretic claim is falsifiable in a way a coincidence claim is not. It also makes head-to-head comparison possible at all. |
| **Method** — *what the instrument is* | one global mean curvature | **sign-decomposed dual detectors + forward-flow time-to-collapse + vocabulary contraction**, under a similarity-as-distance convention | Six concrete methodological changes (§2.3), each defensible on its own. |

## 2.2 Perk A — forward-looking, not backward-looking

This is the owner's headline emphasis, and it is also the most attackable claim, so it must be
stated with surgical precision.

**What "forward-looking" means here, operationally:**

1. **Causal information set.** The alarm at time t is a function of the signal on [0, t] only.
   CUSUM is a sequential detector; nothing after t enters the decision. No look-ahead, no
   whole-trajectory normalisation.
2. **Externally defined event.** τ\* is fixed by the substrate's own order parameter crossing a
   threshold — a quantity we do not build, tune, or touch. We are not scoring our signal against
   itself.
3. **Positive lead is the measured quantity.** Δ = τ\* − alarm_t. The metric *is* earliness. A
   method that only recognises the event as it happens scores zero by construction.
4. **The flow is used as a forecast operator.** τ_sing evolves the *current* geometry forward
   and reports the number of iterations until the first neckpinch. Prior financial Ricci-flow
   work (Ni 2019; Srinivasan 2026) runs flow-and-surgery to *decompose a historical graph*. We
   run it to estimate a time-to-collapse. Same mathematics, opposite temporal direction.
5. **Same-event, apples-to-apples comparison.** On trajectories where *both* the agent-graph
   alarm and a price-graph alarm fire before the event, we measure the gap between them
   directly. This is the cleanest possible instantiation of "upstream leads downstream": one
   trajectory, one event, two detectors, one number.

**What "forward-looking" does *not* yet mean, and must not be implied:**

- It is **not** an out-of-sample forecast on real market data. The 13F material is a
  qualitative template, explicitly framed as such.
- It is **not** a trained predictive model. The forecasting head (C11) is currently unbacked by
  code; if it does not ship, every sentence implying learned prediction must be rescoped.
- Real-data, forward-looking evidence — the reviewers' explicit ask, a time-series figure
  aligning the price K-line with Ricci-flow stationary/neckpinch points and alarm times — is
  **Stage 5 work**, not a present claim. See §5.4.

**[INVARIANT]** Never let "forward-looking" drift from "the detector is causal and its lead is
measured" to "we predict real crashes". The first is demonstrated; the second is the roadmap.

## 2.3 Perk B — the geometric measurement innovation

The reviewer question this must survive is *"isn't this just Ollivier–Ricci curvature applied
to a different graph?"* The answer is six specific changes to the instrument itself:

1. **New substrate with a defended construction.** Nodes are *individual agents* — not persona
   super-nodes (which would average away the very heterogeneity that produces structure) and not
   assets (which would rebuild the price-correlation graph we are trying to get upstream of).
   Edges are *windowed action agreement*. Five construction axes (node identity, edge semantics,
   edge weighting, sparsification, snapshot cadence/window) are each ablated rather than
   asserted.
2. **Similarity-as-distance.** `d(i,j) = w(i,j)`, deliberately **not** `1 − w` and **not**
   `−log w`. Under this convention the curvature reads agreement-density directly and the
   herding signal keeps its sign; reversing it inverts the result. This is a real modelling
   decision with a consequence, not a convenience. **[INVARIANT]**
3. **Sign decomposition into two operational scalars.** κ̄⁺ (cohesion) and β⁻ (bridge density)
   instead of one global mean. This converts a descriptive index into two complementary
   detectors that provably occupy different precision/recall corners.
4. **Ricci flow as forecast, not as segmentation.** τ_sing = first neckpinch iteration from the
   current graph, a time-to-collapse in flow units (see §2.2 item 4).
5. **A detector-theoretic wrapper.** CUSUM with a pre-stress baseline, OR-combined with a
   Kendall-τ slope test, named operating points, false-alarm control, lead-time as the primary
   statistic. The geometry literature reports levels; we report *alarms*.
6. **An information-theoretic companion that needs no graph.** V_eff from a *fixed, non-learned*
   FSQ codebook (K = 4³ = 64) contracts as behaviour homogenises. Because the codebook is not
   trained, there is no fitting step and no leakage — it is a measurement, not a model.

**Plus the bridge (§1.7):** the first formal link between graph curvature and CSAD, the
canonical statistical herding measure. Prior work (Lap-CSAD/Huang 2023) augmented CSAD with
Laplacian energy; we replace that with curvature and derive the scaling relation rather than
adding a regressor by analogy.

## 2.4 Perk C — a capability the baselines structurally cannot have

Every price-graph baseline requires prices. GeomHerd requires only *actions*. Three
consequences:

- **Out-of-domain transfer.** The identical pipeline runs on Vicsek self-propelled particles,
  where "price" is meaningless, and separates ordered from disordered regimes. No price-graph
  method can even be attempted on this substrate. This is a *capability* claim, and it is worth
  stating as such rather than as a marginal accuracy win.
- **Same-substrate fairness.** Because the AA-MI (action-agreement mutual information)
  comparator also runs on the action stream, we can show the win is not merely "actions beat
  prices" — it is that *geometry* beats a same-substrate information-theoretic summary.
- **Deployability wherever intent is observable.** LLM agent swarms, algorithmic trading
  fleets, copy-trading platforms, disclosed fund holdings (13F), on-chain co-trading. Each is a
  place where the interaction graph is visible and the standard toolkit is not applicable.

## 2.5 Positioning against the closest work

| Work | What it does | What it lacks that we have |
|---|---|---|
| **Sandhu et al. 2016** (Sci. Adv.) — foundation | Ollivier–Ricci curvature on stock correlation networks spikes in crises; attributes it to "the well-known herding effect" | The attribution is never formalised or measured; price substrate; no detector, no lead time |
| **Srinivasan 2026** | Ricci flow + neckpinch surgery on the NASDAQ-100 correlation graph; hierarchy discovery | Surgery used retrospectively for segmentation; no anticipation metric; price substrate |
| **Sánchez García & Gherghe 2024** | Extends the Sandhu indicator, and concludes it is **ex-post, not predictive** | This is the critique GeomHerd exists to answer — cite it as motivation, not as a competitor |
| **Samal et al. 2021** | Compares four curvature notions on 32 years of index data | A curvature-*notion* study; belongs in our ablation axis (ORC vs Forman/AFR-3), not our baseline slate |
| **Lap-CSAD (Huang 2023)** | Augments CSAD with a Laplacian-energy network term | A scalar spectral summary of a price network; we supply a signed, local, edge-level object and a derived scaling law |
| **Jiang 2023** | Ricci curvature on multivariate reactive point processes for contagion | Closest in spirit on the "events not prices" axis; still an observation-layer construction, no agent identity |
| **Neuro Ricci Flow (IEEE 2026)** | Neural-ODE-learned Ricci flow on a returns+ESG manifold; crash precursors | The most advanced competing *geometric* method — but it reads the price/return layer, so it inherits exactly the observation-layer lag we critique. No public code. **Cite and position; do not attempt to re-implement.** |
| **TDA / persistent-homology bubble EWS; LPPLS** | A different early-warning family, price-only, bubble-specific | Different family and different substrate; cite as related EWS lineage, do not run head-to-head as if comparable |
| **LLM market simulators** (TwinMarket, FCLAgent, MASS, FinCon) | Build the agentic worlds | They *produce* the substrate; none *measure* its coordination geometry. We are the instrument layer above them. |

**The one-sentence position:** *prior geometric finance measures the shadow after the fact; we
measure the object before the fact, with a detector and an error budget.*

## 2.6 The attacks that will come, and the answers

| Attack | Answer |
|---|---|
| "You only work in a simulator where you happen to observe everything." | Correct, and stated. The contribution is an instrument for simulated/observable-intent systems, plus a real-data template where intent *is* disclosed (13F). Real-market forward evaluation is roadmap (§5.4), not claim. |
| "Table 6 says AUROC ≈ 0.48; your method is random." | The binarised-alarm AUROC at a deliberately sparse precision operating point is near-chance *by construction*. Discrimination must be measured on the continuous score. Every row now names its operating point. **This is only an answer once the score-AUROC number exists** — see §3.7. |
| "Your advantage over the geometric baselines is not significant." | True, and it must be said in the abstract. n_paired ∈ {6,8,9} cannot resolve it. The fix is power (recall-oriented operating point, more seeds), not rhetoric. |
| "Why Ollivier and not Forman, which is cheaper?" | Answered by the ORC-vs-AFR-3 head-to-head (E20). Forman is faster but sign-decomposes differently; report both. |
| "Isn't the agent graph just a proxy for the correlation graph?" | The same-event lead (C4) is the direct measurement of the gap between them; the AA-MI comparator controls for "actions vs prices" separately from "geometry vs summary statistic". |
| "Your event definition is arbitrary." | θ_event = 0.5 on the substrate's own order parameter, fixed before any detector runs, reported with sensitivity. |
| "The theory is hand-waved." | It is explicitly labelled a dominant-order scaling identity with a missing remainder bound, and it is used to generate a falsifiable prediction (γ₃ < 0) that we then test. |

---

# PART III — PERFORMANCE: BENCHMARKS, DIMENSIONS, AND SOTA TARGETS

> This part defines *what we measure*, *against whom*, *what counts as winning*, and *what is
> currently broken*. It is the contract the Stage-2 gate is judged against.

## 3.1 The evaluation protocol

**Headline experimental setup (CWS substrate).**

| Parameter | Value |
|---|---|
| Agents | N = 66 noise traders (+ N/10 fundamentalists) |
| Assets | n_a = 4 |
| Horizon | T = 1200 steps |
| Sweep | κ ∈ {0.5, 0.8, 1.2, 1.8, 2.5} (multiples of critical; ≥ 1.2 ⇒ supercritical) |
| Seeds | 80 per level → **400 trajectories = 240 supercritical / 160 subcritical** |
| Graph | window T_w = 100, snapshot cadence Δt = 10, threshold sparsification w₀ = 0.5 |
| Curvature | laziness α = 0.5 (matches Sandhu 2016 for comparability), exact LP W₁ |
| Sign split | κ₊ = +0.1, κ₋ = −0.1 ⚠️ (E09 config quotes τ_neg = −0.4 — **pin this before the run**, §6.9) |
| Event | τ\* = min{t : order parameter > θ_event = 0.5} |
| Operating points | OP_RECALL = (k_σ, h_σ) = (0.5, 4.0) · OP_PRECISION = (2.0, 4.0) · OP_BETA = (0.5, 4.0) + Kendall-τ |

**Out-of-domain setup (Vicsek).** N = 600 particles, 5 noise levels η × 20 seeds = 100
trajectories; k-NN agent graph built from heading sequences; label `supercritical = η < 1.6`
(low noise ⇒ ordered) — **direction must be re-verified**, see R2.

**[INVARIANT] Every reported row carries its operating point, its n, and its seed count.** The
absence of exactly this is what generated the reviewer's central objection.

## 3.2 The nine measurement dimensions

Performance is not one number. These are the axes on which the method is evaluated, in priority
order. A future agent asked "how good is GeomHerd?" must answer along these axes, not with a
single figure.

| # | Dimension | Statistic | Why it matters | Served by |
|---|---|---|---|---|
| **D1** | **Lead time** (primary) | Δ = τ\* − alarm_t, conditional on firing before the event; cluster-bootstrap median + CI | The entire forward-looking thesis | E01, E02 |
| **D2** | **Same-event lead vs price** | median(alarm_price − alarm_agent) on co-firing trajectories + bootstrap CI | The cleanest apples-to-apples statement of "upstream leads downstream"; immune to cross-method calibration differences | E12 |
| **D3** | **Discrimination** | **score**-AUROC on the continuous max post-baseline CUSUM excursion / σ vs the sup/sub label, + bootstrap CI; AUPRC for the imbalanced regime | Threshold-free evidence that the signal magnitude separates regimes | E01, E05 |
| **D4** | **Detection profile** | precision / recall / FAR at each *named* operating point | Honest cost of the lead; the trade-off surface | E01, E02, E05 |
| **D5** | **Head-to-head advantage** | paired-bootstrap median lead difference vs each comparator on co-firing trajectories + **exact sign-flip permutation p** + Holm | Whether the lead is *better than the alternatives*, not merely positive | E01, E02 |
| **D6** | **Classical anchoring** | augmented-CCK γ̂₃ sign consistency across seeds; |β₂| shrinkage; LSV directional agreement | "Not a black box" — connects to 25 years of herding econometrics | E07, E08 |
| **D7** | **Generality / OOD** | Vicsek score-AUROC + per-η monotonicity; ideally Vicsek lead time on the same metric as CWS | A capability axis no price-graph method can contest | E13, E14 |
| **D8** | **Robustness** | 10 design ablations; 5×5 (k_σ,h_σ) calibration sweep; T_w / w₀ / α / Δt sensitivity; N-scaling 66→200→500; ORC vs AFR-3 | Whether conclusions survive the construction choices | E04, E05, E06, E10, E11, E20 |
| **D9** | **Cost** | wall-clock and memory per trajectory across (substrate, N, transport method) | Reviewers ask; also decides deployability | E18 |
| **D10** | *(conditional)* **Forecasting content** | cascade-window IQM log-return MAE vs price-only and detector-conditioned baselines + bootstrap CI | Would upgrade "detection" to "prediction" — **ship or rescope** | E15, E16 |

## 3.3 The comparator slate

Eight comparators are implemented and **run** (not merely cited), spanning every family that is
runnable on a shared replay set. The slate was re-surveyed against the 2024–2026 literature and
found to have **no missing family that is both runnable on the agent substrate and absent**.

| Key | Method | Family | Substrate | Role |
|---|---|---|---|---|
| `csad_cck` | Chang–Cheng–Khorana CSAD | return dispersion | prices | the 25-year workhorse; classical anchor |
| `lsv` | Lakonishok–Shleifer–Vishny | trading flow | actions | classical anchor on the trading track |
| `sandhu` | Forman-Ricci on correlation graph (Sandhu 2016) | geometric price-graph | prices | the foundational geometric competitor |
| `srinivasan` | Ollivier-Ricci + neckpinch on correlation graph (2026) | geometric price-graph | prices | the *closest* competitor: same curvature, downstream graph |
| `lap_csad` | Laplacian-energy-augmented CSAD (Huang 2023) | spectral price-graph | prices | network-augmented classical |
| `jiang` | Ollivier-Ricci on reactive point processes (2023) | point-process geometric | actions/events | geometry without agent identity |
| `aa_mi` | action-agreement mutual information (Tessera 2026) | information-theoretic | actions | **same-substrate control**: isolates "geometry" from "actions" |
| `scheffer` | critical slowing down (variance + lag-1 AC, both required) | traditional EWS | stress signal | the generic EWS control; ⚠️ implemented, **not yet wired into the slate** (§6.9) |

**Grouping used by the table builders:**
`PRICE_GRAPH_BASELINES = (srinivasan, sandhu, lap_csad)` ·
`PAIRED_BASELINES = PRICE_GRAPH + (csad_cck)` ·
`PROFILE_BASELINES = PAIRED + (lsv, jiang, aa_mi)`.

**Cite-and-position, do not run** (decided; changing this needs written justification):
Neuro Ricci Flow (IEEE 2026 — no public code, price-manifold substrate), TDA/persistent-homology
bubble EWS, LPPLS confidence indicator (price-only, bubble-specific — optional appendix row
only), Samal 2021 (a curvature-notion study → belongs in the ablation axis), Sánchez García &
Gherghe 2024 (the critique we answer, not a competitor).

**Academic-integrity flags** if any of the 1C survey's suggestions are folded into the text:
the "Neural/Neuro Ricci Flow" venue is the IEEE Xplore flash-crash/contagion paper, **not IEEE
Access**; and a "Chen 2026" algorithmic-herding/13F citation that appeared in earlier drafts
**could not be verified** — it must be confirmed to exist before it enters the manuscript.

## 3.4 The claims ledger

Twelve claims. This is the unit of evaluation for the Stage-2 gate: the gate passes only when
**every claim that remains in the manuscript is graded at least MILD WIN**, or is explicitly
rescoped with restated text.

| ID | Claim | Statistic | Manuscript value | Macro(s) | Exp. | Status |
|---|---|---|---|---|---|---|
| **C1** | Primary detector fires a median **272 steps** before onset; recall 0.52, FAR 0.76, at OP_RECALL | cluster-bootstrap median lead + Wilson recall CI | 272 / 0.52 / 0.76 ⚠️ | `\leadKappaBarLoose`, `\recallKappaBarLoose`, `\farKappaBarLoose` | E02 | must regenerate |
| **C2** | Precision-oriented OP yields median lead **178** steps, CI [71, 407] | same, at OP_PRECISION | 178 / [71,407] ⚠️ | `\leadKappaBarVd`, `\leadKappaBarVdCI` | E01 | must regenerate |
| **C3** | β⁻ recalls **65%** of critical trajectories **318 steps** early (CI [272,344]), FAR 0.81 | β⁻ OR-Kendall detector at OP_BETA | 0.65 / 318 / 0.81 ⚠️ | `\betaMinusRecall`, `\betaMinusLead(+CI)`, `\betaMinusFAR` | E09 | must regenerate |
| **C4** | Agent graph precedes price-graph baselines by **40 steps** pooled (CI [18,68]) on co-firing trajectories | pooled same-event lag | 40 / [18,68] ❌ **was a hard-coded placeholder** | `\agentLeadPriceSteps(+CI)` | E12 | **must be produced, not regenerated** |
| **C5** | Paired lead advantage vs Srinivasan / Sandhu / Lap-CSAD / CSAD = 191.7 / 74.4 / 153.8 / −42.8 steps | paired-bootstrap median diff + exact permutation p + Holm | raw p 0.1135 / 0.203 / **0.03** / 0.624; n ∈ {6,8,9} ❌ **Holm → 0.34 / 0.41 / 0.12 / 0.62: none significant** | `\diff*Vd`, `\p*Vd` | E01, E02 | **overclaimed — must rescope** |
| **C6** | Discrimination is real when measured on the continuous score, with operating points named | score-AUROC + bootstrap CI | binary 0.48 ❌ (the bug); score-based **not yet computed** | `\aurocKappaBarVd` | E01, E05 | **THE reviewer gate** |
| **C7** | Directional consistency with classical instruments: γ̂₃ = −0.0072 (CI [−0.00769, −0.00602]); \|β₂\| −1.15 → −1.24 | cross-seed median + CI; sign stability | as listed ⚠️ | `\gammaThreeMedian(+CI)`, `\betaTwo*Median` | E07, E08 | regenerate; keep sign-consistency framing |
| **C8** | Out-of-domain Vicsek AUROC **0.99** (CI [0.98,1.00]); per-η medians monotone +0.08 → −0.26 | score-AUROC vs η label | 0.99 ⚠️ — appendix discloses an alternative scoring rule gives ≈ 0.64 | `\VicsekAUROC/lo/hi` | E13 | regenerate + carry the scoring-rule caveat into the body |
| **C9** | V_eff contracts during cascades and leads κ̄ by ~**15 steps** | cross-correlation peak lag + CI | ~15 ⚠️ | V_eff xcorr macros | E19-ancillary | regenerate |
| **C10** | Design ablations validate the construction; the cosine-edge row is a *positive control* (0/90 fires vs 11/90) | per-row regeneration from the shared cache | cosine 0/90 vs 11/90 ⚠️; several rows currently `n/a` | ablation table A01–A10 | E06 | regenerate all rows |
| **C11** | Curvature-conditioned forecasting head reduces cascade-window MAE | IQM MAE + bootstrap CI | ❌ **unbacked by code** | fig3 + IQM macros | E15, E16 | **[OWNER DECISION]** ship or rescope |
| **C12** | 13F fund-overlap template qualitatively recovers 2008Q4 / 2011Q3 / 2020Q1 / 2022Q1 stress | signal pre-dates or coincides with each stress quarter | prose only ⚠️ | appendix figure | E17 | keep qualitative; ⚠️ a hard-coded Sandhu–Forman reference table must be reproduced from raw data or labelled stylised |

## 3.5 What "SOTA" means for this paper

There is **no established leaderboard** for forward-looking herding detection on agent
substrates — this paper is proposing the benchmark as well as the method. So "SOTA" cannot mean
"top of a public table". It is operationalised as four conditions, and the paper is only
entitled to the word when all four hold:

1. **Beat every runnable comparator on the primary axis** (D1/D5: lead time under matched
   false-alarm control), with paired CIs and multiplicity correction reported *whatever they
   say*.
2. **Match or beat on discrimination** (D3), measured on the continuous score, not the alarm.
3. **Win outright on axes the baselines cannot contest** (D7 generality, D2 same-event lead,
   RQ2 complementarity) — capability wins, stated as capability wins.
4. **Report every axis where we do not win.** A method that is honest about its two
   non-significant rows is stronger, at review, than one that hides them — and the current draft
   is in violation of this condition (§3.7).

### The win rubric (used by the gate)

- **Quantitative claims (C1–C7, C9).**
  **HUGE** = effect in the claimed direction · 95% CI excludes the null · where a paired test
  applies, Holm-adjusted p < 0.05 · magnitude ≥ the manuscript's current headline · sign stable
  across the (k_σ,h_σ) sweep and under the disclosed kernel.
  **MILD** = right direction with a materially useful point estimate, but CI includes the null
  or p ≥ 0.05; sign stable in ≥ 4/5 sensitivity settings; **prose must frame it as directional /
  sample-limited, never as significant**.
  **NO WIN** = wrong direction, null-centred with unstable sign, or not computable from the
  shared cache.
- **Capability (C8).** HUGE = CI lower bound ≥ 0.90 with monotone per-η medians in the verified
  direction · MILD = point estimate > 0.80 · NO = ≤ 0.6 or inverted.
- **Robustness (C10).** HUGE = every row regenerated and conclusions stable across the grid ·
  MILD = regenerated with instabilities *disclosed* · NO = rows missing or contradicting.
- **Qualitative (C12).** HUGE = all four stress periods recovered with the signal pre-dating
  each · MILD = majority · NO = fails majority.
- **Conditional (C11).** Graded only if the forecasting head ships; otherwise rescoped out.

**[INVARIANT] The rescoping rule.** A claim that cannot reach MILD after the improvement loop
is **not forced**. It is weakened, demoted to appendix/future work, or removed — logged with its
restated text. The gate applies to the claim set *as it will appear in the final manuscript*.
The canonical example is C5: *"a positive point-estimate advantage over the geometric
price-graph baselines that is not significant after multiple-comparison correction at these
sample sizes"* is a shippable MILD statement; *"beats the geometric baselines"* is not.

## 3.6 SOTA target table — the numbers to hit

| Claim | MILD floor | HUGE target | Cheapest legitimate route to HUGE |
|---|---|---|---|
| C1 lead @ OP_RECALL | median lead > 0, CI excludes 0 | ≥ 272 steps, CI excludes 0, recall ≥ 0.52 with Wilson CI, FAR reported | more seeds (tightens CI); nothing else needed if the effect is real |
| C2 lead @ OP_PRECISION | median lead > 0 | ≥ 178, CI [.,.] excludes 0 | more seeds |
| C3 β⁻ | lead > 0 and recall > 0.5 | ≥ 318 steps and recall ≥ 0.65 | more seeds; pin the τ_neg threshold |
| **C4 same-event lead** | > 0 with CI excluding 0 | ≥ 40 steps, CI excludes 0, on a **large** co-fire set | **run at OP_RECALL** where far more trajectories co-fire → n grows from single digits to dozens |
| **C5 paired advantage** | positive point estimate, non-significance stated | Holm p < 0.05 on ≥ 1 geometric baseline | **the recall-oriented operating point**: n_paired goes from {6,8,9} to ~30–80. This is the single highest-leverage experiment in the project. |
| **C6 score-AUROC** | > 0.5 with CI excluding 0.5 | ≥ 0.75 with CI excluding 0.5, at both OPs | nothing to tune — it either separates or it does not (§3.7) |
| C7 γ₃ | negative median, sign-consistent across seeds | negative with CI excluding 0 and \|β₂\| shrinkage reproduced | pooled cluster-robust regression (E08) has far more power than per-seed |
| C8 Vicsek | point estimate > 0.80 | CI lower bound ≥ 0.90 **and** the alternative scoring rule disclosed | verify label direction first (R2) |
| C9 V_eff lead | positive peak lag | ≈ 15 steps with CI excluding 0 | more seeds |
| C10 ablations | all rows regenerated, instabilities disclosed | all rows + stable conclusions across the full grid | run E06 from the shared cache |
| C12 13F | majority of stress periods recovered | all four, signal pre-dating each | reproduce the reference series from raw data |

**Two structural notes on power.** (i) Seeds are the cheapest legitimate way to move any CI, and
because every table is a functional of one shared cache, added seeds propagate everywhere at
once with counts staying matched by construction. Doubling to 160 seeds/level (800 trajectories)
costs roughly one extra hour of wall-clock at 8 workers — see §5.1. (ii) Operating points are
**pre-registered**; moving one is a disclosed methodological change, never a tuning knob.

## 3.7 The three problems that decide whether this paper works

These are ranked by severity. Everything else in Stage 2 is secondary to them.

### P1 — The discrimination number does not exist yet (C6)

The reviewer wrote: *"Table 6 reports the headline configuration at Precision = 0.45, Recall =
0.04, AUROC = 0.48 (essentially random discrimination) … As written, a reader comparing Table 6
to the abstract will conclude the method does not work."*

**Diagnosis.** The 0.48 is a **binarised-alarm** AUROC computed at the precision-oriented
operating point, where the detector deliberately almost never fires. With a handful of positive
decisions the ROC is degenerate; near-chance is arithmetic, not evidence. Separately, at
OP_RECALL the reported recall (0.52) is *lower* than the reported subcritical FAR (0.76), which
is exactly what a binary AUROC below 0.5 encodes. Both tables were reporting different
operating points without saying so.

**The fix** (designed, coded, unrun): report AUROC on the **continuous score** — the maximum
post-baseline CUSUM excursion divided by the fitted σ — against the supercritical/subcritical
label, print (k_σ, h_σ) on every row, match seed counts across tables, and explain in prose that
near-chance *binary* AUROC at a sparse operating point reflects score sparsity, not detector
failure (the low-event-regime evaluation argument, Nikolopoulos 2025).

**⚠️ The honest risk.** *The paper's central defence rests on a number nobody has computed.* If
the score-AUROC also lands near 0.5, the correct conclusion is that κ̄⁺ *magnitude* does not
separate supercritical from subcritical trajectories, and the paper must be re-centred on the
statistics that do not depend on that separation — principally **C4** (same-event agent-vs-price
lead, a within-trajectory comparison) and **C3/RQ2** (complementary coverage). Plan for this
branch; do not discover it late.

### P2 — A significance claim that its own method contradicts (C5)

The body states the Lap-CSAD row is significant at α = 0.05 with p = 0.03. But 0.03 is the
**raw** sign-flip permutation p. Applying the repository's own Holm correction across the four
paired comparisons (0.1135, 0.203, 0.03, 0.624) gives **0.34, 0.41, 0.12, 0.62 — none below
0.05**. The paper advertises Holm adjustment and then reports the unadjusted number for the one
row that benefits.

This must be rescoped before submission. It is also, independently, the item most likely to be
caught by a hostile reviewer, because the reviewer already asked for p-values on every row.

**Root cause is power, not method.** With n_paired ∈ {6,8,9} and a median statistic, the exact
permutation test *cannot* reach p < 0.05 after Holm however large the effect: a clean 50–70-step
lead at n ≈ 10 gives raw p ≈ 0.031 and Holm ≈ 0.094. The only legitimate fixes are more paired
observations (the recall-oriented operating point; more seeds) or an honest restatement.

### P3 — Nothing has been regenerated

Every headline number traces to a superseded pipeline or a hard-coded fallback, and the
manuscript does not currently `\input` an aggregated macro file, so even a successful run would
not override the fallbacks. Until the shared cache runs and the consistency report is green,
**no number in the paper is defensible**, including the ones that are probably right.

## 3.8 Statistical protocol **[INVARIANT]**

Non-negotiable, because these are the commitments the manuscript makes in print:

1. **Paired p-values are exact sign-flip permutation tests** (exhaustive enumeration for n ≤ 20,
   Monte-Carlo with the (1 + hits)/(1 + n_perm) estimator above). **Never** a bootstrap-percentile
   substitute.
2. **Holm–Bonferroni across the paired family**, reported on every row including the appendix
   rows (LSV, Jiang) — not only on the rows that survive.
3. **AUROC on a continuous score**, never on a binarised alarm; with bootstrap CI; AUPRC
   alongside it in the imbalanced regime.
4. **Cluster bootstrap** for lead times (the unit of resampling is the seed, not the snapshot).
5. **Wilson intervals** for recall and FAR proportions.
6. **Newey–West HAC** standard errors in the CCK regressions; **seed-clustered (Liang–Zeger)**
   for the pooled version.
7. **Every proportion reports its denominator; every difference reports n_pairs.**
8. **No number is hand-typed into LaTeX.** A number ships with its emitter and its provenance
   JSON in the same change.

## 3.9 Methodological upgrades that would materially strengthen the result

These are not in the current design. Each is cheap relative to its effect on how a rigorous
reviewer reads the paper, and each is recommended for Stage 2.

1. **Report the classical change-point operating characteristic.** The detection literature
   compares detectors at *matched* false-alarm behaviour: expected detection delay versus mean
   time between false alarms (ARL₀ / ARL₁). "Median lead conditional on firing" is length-biased
   — firing indiscriminately buys lead. Reporting delay-vs-ARL₀ curves, with every comparator
   calibrated to the same ARL₀, converts the head-to-head from "our number is bigger" into the
   standard, unarguable comparison. **This is the single strongest available answer to
   'is the lead real or is it just a looser threshold?'**
2. **Report FAR per unit time, not per trajectory.** A whole-trajectory "did it ever fire" rate
   is confounded by horizon length and by the fact that subcritical trajectories have no event
   to stop the clock. False alarms per 1000 steps, on matched observation windows, is the
   comparable quantity.
3. **Pre-register the operating-point selection criterion** (e.g. maximise Youden's J on a
   held-out seed block, or fix ARL₀ = X) and report the full calibration surface. This removes
   the appearance that two operating points were chosen after seeing which flattered which claim.
4. **Promote C4 (same-event agent-vs-price lead) to a primary claim.** It is the cleanest
   instantiation of the thesis, it is a within-trajectory paired comparison immune to the
   sup/sub discrimination problem, and its current value is a placeholder that must be produced
   anyway. Run it at the recall operating point where the co-fire set is large.
5. **Add a permutation/negative control.** Shuffle agent identities within each snapshot
   (destroying who-acts-with-whom while preserving marginal activity) and show the lead
   collapses. This is the strongest possible evidence that the *structure*, not the activity
   level, carries the signal — and it costs one extra pass over the cached actions.
6. **Report a matched-substrate ablation ladder.** actions→AA-MI (no geometry) → global mean
   curvature (geometry, no sign split) → κ̄⁺/β⁻ (full method). This decomposes the contribution
   into "actions", "geometry", and "sign decomposition", which is exactly how a reviewer will
   want to attribute the gain.

---

# PART IV — THE FULL PICTURE AND THE SCOPE LINE

> The original GeomHerd vision is a multi-paper programme. The current manuscript is one carved
> slice of it. This part draws the line explicitly so that (a) nothing out of scope leaks into
> the paper and inflates its claims, and (b) nothing in scope gets quietly dropped.

## 4.1 The full programme (from the original master vision)

The founding design document set out a four-layer framework with six contributions and ten
experiments, targeting an eventual body of work rather than a single paper:

**Layer 1 — Simulator.** Multi-asset ABM with heterogeneous agents (fundamentalists with CARA
utility and portfolio rebalancing; O(n)-vector noise traders with multi-level herding;
opportunistic strategy-switchers; market makers), a dynamic social network, and persona vectors
encoding K behavioural dimensions.

**Layer 2 — Geometric measurement.** Ollivier-Ricci curvature, Ricci flow with neckpinch
surgery, cluster decomposition, intrinsic dimension estimation, aggregate fragility metrics,
the CSAD–curvature bridge, and singularity timing τ_sing.

**Layer 3 — Neural.** Hierarchical VQ / Kronos-style tokenisation of price *and* agent-action
streams; a curvature-conditioned autoregressive Transformer; a curvature-aware graph neural
network (GNRF/ARGNN/PIORF family) on the agent graph; a PINN solving the mean-field
Fokker–Planck equation, including the inverse problem of inferring herding propensity κ from
observed prices.

**Layer 4 — Applications.** Systemic-risk early warning; regime-aware price forecasting;
a herding-exploiting meta-strategy ("dragon rider") with live paper trading; social-trading
platform design experiments; AI-monoculture risk assessment.

**Plus two standalone research lines:**
- The **Behavioural Complexity Frontier** — a scaling law F(K) = F_max(1 − e^{−λK}) + ε(K) for
  how simulation fidelity improves with the number of behavioural dimensions in agent personas,
  and identification of the optimal complexity K\*. This is a full paper on its own and the most
  distinctive *non-geometric* idea in the programme.
- The **ZSM-MARL-ABM branch** — zero-sum-mindset-parameterised MARL agents in a multi-level
  herding ABM, with a psychologically calibrated trait index shaping the reward, aimed at
  social-trading platform design. A sibling paper sharing the GeomHerd measurement layer.

## 4.2 IN SCOPE — what Paper 1 (the current manuscript) covers

| Programme element | What Paper 1 actually does | Ledger claims |
|---|---|---|
| Geometric herding measurement on the agent graph | κ̄⁺ and β⁻ on the CWS action stream, with the full five-axis construction and its ablations | C1, C2, C3, C10 |
| Upstream-vs-downstream demonstration | same-event lead vs price-graph detectors; paired head-to-head vs the 8-comparator slate | C4, C5 |
| Discrimination | score-based AUROC at named operating points | C6 |
| The CSAD bridge | mean-field scaling identity + augmented-CCK validation (γ₃ sign consistency) | C7 |
| Out-of-domain transfer | Vicsek flocking, identical pipeline, no prices | C8 |
| τ_sing forward flow | used as a descriptor generator inside the triplet; ablated | C10 |
| V_eff vocabulary contraction | **fixed, non-learned** FSQ codebook; cross-correlation lead vs κ̄ | C9 |
| Real-data template | 13F fund-overlap graph, **qualitative only** | C12 |
| Forecasting head | curvature-conditioned MAE reduction — **conditional, ship or rescope** | C11 |

**Scope statement for the paper, in one sentence:** *Paper 1 establishes the instrument and the
evaluation protocol — that agent-graph curvature, sign-decomposed and wrapped in a sequential
detector, anticipates herding events earlier than price-based detectors on simulated substrates,
and anchors that quantity to the classical herding statistic.*

## 4.3 OUT OF SCOPE — and where each piece goes

Nothing below may be claimed, implied, or figure-referenced in Paper 1.

| Programme element | Status in Paper 1 | Destination |
|---|---|---|
| Behavioural Complexity Frontier (K\*, scaling law) | absent | **Paper 2** (its own contribution; largest standalone idea) |
| Joint price+action tokenisation and a trained Transformer at scale | only V_eff's fixed codebook survives | Paper 3 / Stage 5–6 extension |
| Curvature-aware GNN (GNRF / ARGNN / PIORF) on the agent graph | absent | Paper 3 |
| PINN / mean-field Fokker–Planck, inverse-κ estimation | absent | Paper 3 or a methods note |
| Curvature-aware MARL, ZSM reward shaping | absent | **ZSM sibling paper** (shares the measurement layer) |
| Live/paper trading meta-strategy, P&L, Sharpe | absent | Post-publication; never in an academic claim without a proper backtest protocol |
| Real-market backtests over 1998–2025 crisis episodes | absent; only the 13F qualitative template | **Stage 5** (see §5.4) — this is the reviewers' top ask |
| LLM persona substrate at headline scale | described as motivation; **CWS is the evaluated substrate** | Stage 5; language in Paper 1 must be scoped to exactly this |
| AI-monoculture risk product | framing only | Future work section, one paragraph |

**[INVARIANT] The LLM-substrate language rule.** The paper's framing mentions LLM-driven agent
simulation. Unless and until LLM-substrate traces flow through the identical pipeline and
produce a reported result, every such mention must be unambiguously *motivating* ("the class of
systems this instrument is designed for") and never *evidentiary* ("we evaluate on LLM agents").
A reviewer asking "where are the LLM results?" is a foreseeable and avoidable rejection.

## 4.4 The paper roadmap

```
  Paper 1  (current)   GeomHerd: the instrument + the protocol
                       agent-graph curvature, sign-decomposed, detector-wrapped,
                       validated on CWS + Vicsek, anchored to CSAD
                              │
             ┌────────────────┼────────────────────┐
             ▼                ▼                    ▼
  Paper 2              Paper 3               ZSM sibling
  Behavioural          Neural geometry:      Zero-sum-mindset MARL
  Complexity           tokenisation +        agents in a herding ABM,
  Frontier             curvature-conditioned platform-design
  (how much            forecasting + GNRF    experiments
  behaviour is                                 (shares GeomHerd's
  enough?)                                      measurement layer)
             └────────────────┼────────────────────┘
                              ▼
                    Applied line: real-market deployment
                    13F quantitative head-to-head · intraday order-flow
                    graphs · sector-ETF co-movement · on-chain co-trading
```

## 4.5 Scope discipline rules

1. A contribution belongs to Paper 1 only if it is **backed by code that runs and a number that
   regenerates**. Everything else is Future Work, in one paragraph, without figures.
2. A figure may not appear in Paper 1 unless its producing script is in the repository and its
   values carry provenance.
3. Extending scope *after* the numbers exist is far cheaper than shrinking it after a reviewer
   finds the gap. Default to the narrower claim.
4. When Stage 5 adds financial use cases, they are **additive evidence for the same
   instrument**, not new contributions requiring new theory. Keep the contribution count fixed.

---

# PART V — EXECUTION PLAN (STAGES 2–6)

> No calendar dates appear in this part by design. Where a task is compute-bound, an estimated
> wall-clock is given. Hard external deadlines that are outside our control are recorded once,
> in §6.8, and referenced from Stage 4.

## 5.0 Rules that apply to every stage

1. **[INVARIANT] One geometry pass, many detectors.** Curvature over every snapshot is the only
   expensive object. It is computed **once** per (sweep_value, seed) and cached. Every downstream
   number — both operating points, β⁻, the calibration sweep, all ablations, AUROC, the CCK
   regressions, the cross-correlations, the agent-vs-price lag — is a cheap functional of that
   cache. **Never recompute geometry inside an evaluator or a table builder.** This is what makes
   "the seed counts match across tables" true *by construction*, which is precisely what the
   reviewer demanded.
2. **[INVARIANT] Cache invalidation by content hash.** Every parameter that affects trace content
   is a hashed field of the cache config. Nothing content-affecting may live outside the hash.
3. **[INVARIANT] Numbers in prose == emitted macros.** No active `\providecommand` fallback may
   survive into a compiled PDF. A consistency report that diffs prose numbers against emitted
   macros must be green before any submission.
4. **[INVARIANT] Honesty over hype.** Every existing hedge survives every edit. A non-significant
   result is stated as non-significant. No cleanup pass may promote a hedge into a claim.
5. **[INVARIANT] Determinism.** All randomness through explicit seeded generators; master seed
   plus hashed per-unit derivation; one numpy thread per trajectory with parallelism across
   trajectories.
6. **Surface, never guess.** Anything on the §6.9 decision list is escalated, not resolved
   silently. Anything that changes what the paper *claims* is an owner decision by definition.
7. **Code quality bar** (the owner's standing instruction): no narration comments — a surviving
   comment explains a non-obvious *why*, never restates the code; Pydantic-validated configs at
   boundaries; dependency-injectable seams; typed public API; no dead branches; no hard-coded
   results anywhere in the package.

---

## 5.1 STAGE 2 — Codebase ready and experiments run

**Objective.** Every claim in Part III is computable from one shared cache and graded at least
MILD WIN, or honestly rescoped.
**Entry.** This document + the full repository + the owner's decisions.
**Exit.** The gate in §5.1.8 passes.

### 5.1.1 Step 0 — Asset reconciliation (do this first, it is cheap and it unblocks everything)

The material available to date is incomplete and internally inconsistent. Before any run:

- Obtain the **complete repository**, not a `.py`-only dump. Roughly 556 non-`.py` files —
  every `experiments/E*/config.yaml`, `expected_results.json`, `pyproject.toml`, `run.sh`,
  `configs/json/*`, docs — have never been in any agent's hands and cannot be reconstructed
  without inventing science.
- Obtain the **manuscript sources** (`.tex` tree + `refs.bib`). What was uploaded as `main.tex`
  in the last session was the owner's CV. `refs.bib` (44 real entries) *is* the paper's.
- **Resolve the architecture question:** does a content-hashed trace cache layer
  (`pipelines/traces.py`, "one geometry pass, many detectors") exist in the repository, or does
  the tree only have the `run_experiment → seed_runner → trajectory` path that recomputes
  geometry per experiment? Earlier documents assert both. **If the cache layer does not exist,
  building it is the first task of Stage 2** — it is simultaneously the performance strategy and
  the cross-table consistency guarantee.
- Run once on the owner's machine and record the output: `pip install -e ".[dev]"`, `pytest -q`,
  `python scripts/check_release.py --root .`. The prior test numbers (~197 pass / 14 skip) were
  produced under a *hand-written pytest shim* in a sandbox with no network and no POT wheel.
  They are a strong signal, not authoritative.

### 5.1.2 Step 1 — Pin the headline configuration **[OWNER DECISION where marked]**

Freeze, in one config, and hash it:

| Item | Value to pin | Note |
|---|---|---|
| Edge kernel | `edge_semantic: action_corr`, `edge_weight: binary` (windowed action agreement) | The config audit resolved this; earlier plans called the same thing "coactive_agreement". **Re-verify against the actual E01 config.** If any variant kernel exists that conditions on co-activity, treat the choice as a disclosed methodological decision with its own ablation row (R1). |
| Snapshot / window | Δt = 10, T_w = 100 | A legacy default of `snap_every = 50` exists — must not leak into headline runs |
| Sweep grid | {0.5, 0.8, 1.2, 1.8, 2.5} | schema defaults differ in at least one place; pin explicitly |
| Seeds | ≥ 80 per level; **160 recommended** | doubling seeds is the cheapest route to the CIs that C1–C5 need |
| Sign thresholds | κ₊ = +0.1, κ₋ = −0.1, and the β⁻ threshold | ⚠️ E09 quotes τ_neg = −0.4; reconcile and record **[OWNER DECISION]** |
| `n_assets` baseline gate | one value, recorded | `≥4` in one code path and `≥2` in another; this changes *which* baselines fire and therefore the paired-n counts (R4) |
| Transport | exact LP; POT installed | the pure-SciPy LP is correct but slow on dense graphs (§5.1.6) |

### 5.1.3 Step 2 — Build the shared cache

Run the headline slate's geometry once and cache it, resumable. Smoke first (wiring only —
smoke horizons are shorter than the ~step-400 herding onset, so smoke produces *no* events and
*no* meaningful numbers; never quote them).

### 5.1.4 Step 3 — The experiments, in priority order

Priority is by leverage on Part III, not by experiment number.

**Tier 1 — decides whether the paper works**
1. **E01 + E02** (precision and recall operating points on the same trajectories) — C1, C2, C5,
   C6. E02 is the power fix for C5: n_paired grows from {6,8,9} to roughly 30–80.
2. **E12 agent-vs-price lag** — C4. Currently a hard-coded placeholder; it is also the cleanest
   claim in the paper and should be run at the recall operating point where the co-fire set is
   large.
3. **Score-AUROC** — C6, from the same cache. This is the reviewer gate (§3.7 P1).
4. **E09 β⁻** — C3, and the complementarity argument for RQ2.

**Tier 2 — makes the paper defensible**
5. **E05 calibration sweep** (5×5) — the operating-point surface, so nothing looks cherry-picked.
6. **E06 ablations** (A01–A10) — C10, including the two rows the appendix admits are pending
   (V_eff drop-out; τ_sing triplet). The cosine-edge row is a *positive* control and must stay.
7. **E07 + E08 CCK** — C7; the pooled cluster-robust version has far more power than per-seed.
8. **E13 (+ E14) Vicsek** — C8, and Vicsek on the *same* lead metric as CWS answers the
   "apples and oranges" objection.
9. **The negative control** (§3.9 item 5) and the **matched-substrate ablation ladder** (item 6).

**Tier 3 — completeness and reviewer-proofing**
10. E04 N-scaling (66 / 200 / 500) · E10 sign-threshold sensitivity · E11 AA-MI sweep ·
    E18 compute benchmark · E19 stylized facts · E20 ORC-vs-AFR-3 · E17 13F retrospective.

**Conditional** — E15/E16 forecasting **[OWNER DECISION]**: ship the head or rescope C11. The
recommended default under any time pressure is **rescope**, and resurrect it in Stage 5/6.

### 5.1.5 Step 4 — Regenerate every table and macro from the one cache

- Every row prints its operating point, its n, and its seed count.
- AUROC columns come from the continuous score.
- Every paired row carries the exact permutation p **and** its Holm-adjusted value.
- The macro emitter writes the exact names in §6.4; a name mismatch silently reactivates a stale
  fallback and re-creates the reviewer contradiction.
- Aggregate the per-experiment macro files into one file the manuscript `\input`s, and add that
  `\input` to the main tex — otherwise regenerated values never override the fallbacks (F7).
- Emit a **consistency report** diffing every number in the prose against the emitted macros.

### 5.1.6 Compute budget (single workstation, order-of-magnitude)

Measured anchor: **one headline CWS trajectory (T = 1200, N = 66) ≈ 29–30 s single-threaded.**

| Job | Serial | With 8 workers | Notes |
|---|---|---|---|
| E01 cache, 400 trajectories | ≈ 3.2 h | ≈ 25–30 min | the fundamental unit |
| Same at 160 seeds/level (800 traj) | ≈ 6.5 h | ≈ 50–60 min | **recommended**: buys the CIs C1–C5 need |
| E02 recall OP | — | **< 1 min** *if* it re-applies the alarm rule to the cache; otherwise a second full run | this is why the cache matters |
| E05 calibration sweep (5×5) | — | ≈ 30 min from cache | |
| E06 ablations (10 configs) | ≈ 3 h | some rows need fresh geometry (cosine edges, Sinkhorn) | |
| E07 / E08 CCK | ≈ 5 min each | from cache | |
| E09 β⁻ | ≈ 10 min | from cache | |
| E10 sign-threshold grid | ≈ 1 h | from cache | |
| E11 AA-MI sweep | ≈ 2 h | | |
| E12 agent-vs-price lag | ≈ 10 min | pure join over per-trajectory outputs | |
| E13 / E14 Vicsek | ≈ 30 min each | | |
| E15 forecasting head | ≈ 4 h training | only if C11 ships | |
| E17 13F · E18 benchmark · E19 · E20 | ≈ 30 min / 2 h / 10 min / 30 min | | |
| E04 N-scaling | N=200 LP ≈ hours; **N=500 LP is the outlier** — 1.5–3 h on a large machine | consider Sinkhorn + k-NN sparsification, with an LP-vs-Sinkhorn agreement row at N=66 | |
| **Full slate, cache-backed** | **overnight** at 8–16 workers | | without the cache, multiply by ~the number of experiments |

**Performance finding to act on:** on the pure-SciPy exact-LP path, cost grows steeply with
graph *density* — a complete graph at n = 50 (1225 edges) takes ~19 s per snapshot versus
~0.15 s for a sparse graph of the same size. **Install POT** (its native network-simplex
`emd2` dispatches through the same injected backend and is far faster) and rely on the
sparsification. The entropic path is ~3–5× faster on dense graphs but is an approximation and
must be validated to ~4 decimal places against LP on a reference snapshot before being used for
anything headline.

### 5.1.7 Step 5 — Close the result-flipping risks

Each needs a written one-paragraph resolution in the scoreboard: **R1** kernel provenance,
**R2** Vicsek label direction, **R3** γ₃ sign under the stated CSAD estimand, **R4** the
`n_assets` gate, **R5** binary-metric sparsity framing. Full text in §6.2.

### 5.1.8 STAGE 2 EXIT GATE

Stage 2 is finished **only** when all of the following hold:

- [ ] Every ledger claim (C1–C12) is graded from regenerated numbers: statistic, CI, p where
      applicable, operating point, sensitivity flag, action.
- [ ] Every claim remaining in the manuscript is **at least MILD WIN**; every rescope is logged
      with its restated claim text.
- [ ] The consistency report is green: prose numbers equal emitted macros, no active fallback.
- [ ] Seed and trajectory counts are identical across every table and the provenance block — the
      reviewer's "reconcile before camera-ready" is *unreproducible*.
- [ ] Every paired row carries p and Holm-adjusted p, including appendix rows.
- [ ] R1–R5 each closed in writing; the C11 decision recorded with owner sign-off.
- [ ] At least three "better than prior work *at what*" sentences exist, each backed by a named
      CI (candidates: lead under FAR control; same-event agent-vs-price lead; score
      discrimination; RQ2 complementarity; out-of-domain generality; classical anchoring).
- [ ] `pytest` green on the owner's machine with POT installed (no skips), `pip install -e .`
      verified, release check clean.

**Improvement-loop rules.** Operating points are pre-registered; the calibration sweep is
reported in full, never cherry-picked. Every improvement iteration is a hash-invalidating change
with a written rationale. Label-touching tuning is forbidden. Budget **two** improvement rounds;
whatever is still below MILD after that gets rescoped rather than pursued.

---

## 5.2 STAGE 3 — arXiv manuscript, golden source

**Objective.** A production-ready arXiv LaTeX source in which every number is regenerated, every
claim matches its evidence, and a reader from either field can follow the argument.
**Entry.** Stage-2 gate PASS **and** the manuscript source in hand.
**Exit.** Clean compile, green consistency report, owner-approved diff summary, arXiv tarball.

### 5.2.1 Propagation (mechanical, but exacting)

- Ship the regenerated macro files with the source; verify **zero** active `\providecommand`
  fallbacks.
- Apply every rescope consistently across **abstract, introduction, results, and conclusion**. A
  rescope applied in the results but not the abstract is a *new* contradiction.
- Never hand-type a number. New number ⇒ emitter + provenance JSON in the same change.
- Preserve every hedge (§5.0 rule 4).
- Fix the known findings: F1 significance rescope · F2 score-AUROC · F5 macro/label naming
  (`\diffGongVd` vs "Lap-CSAD") · F6 Vicsek scoring-rule caveat into the body · F7 the missing
  aggregated-macro `\input`. Full list in §6.2.

### 5.2.2 Rigor and readability review — the cross-field problem

This is where the owner's recurring feedback lives: *readers from each field find the whole hard
to follow.* The math is not hard; the linkage is what fails. Protocol:

1. **Two-persona read.** Pass A as an agents/multi-agent-simulation reviewer: is the agent-graph
   story credible, is "upstream vs downstream" instantly clear, do the research questions
   telegraph the contributions? Pass B as a geometry/Ricci-flow reviewer: are the curvature
   definition, lazy-walk kernel, similarity-as-distance convention, and neckpinch time stated
   precisely and honestly, and is the CSAD bridge framed as a scaling identity rather than a
   theorem?
2. **One shared intuition device, introduced early and reused.** Part I §1.4's crowd-and-
   corridors picture (cohesion vs conduction) is the recommended one — a single image both
   audiences can carry through the whole paper.
3. **The Table-6 resolution told as a narrative**, not buried in a caption: state the objection,
   state why the binary metric was the wrong instrument at a sparse operating point, show the
   score-based number. A reviewer must see it was addressed head-on.
4. **Rigor audit.** Every number cites its macro; every comparison names its test and its
   correction; one symbol table enforced across the physics / geometry / finance vocabularies
   (notation collisions across three fields are a real readability tax here).
5. **Readability test.** A reader from either field can answer, in one sentence each: *what is
   measured · on what graph · why does it lead prices · better than prior work at what.* The
   last one uses the three axis statements from the Stage-2 gate.
6. **Trim.** Derivations to the appendix; prose around every table states the takeaway; figures
   self-contained.

**Exit:** reviewer report filed, all major comments resolved or owner-waived, content freeze.

---

## 5.3 STAGE 4 — AAAI-2027 submission-ready

**Objective.** Double-blind, desk-reject-proof AAAI main-track submission built from the Stage-3
source.
**Entry.** Stage-3 content freeze.
**Deadlines are external and fixed — see §6.8. Read that section before planning any of this.**

### 5.3.1 Format compliance

**From the official call (§6.8):**

- **Length: 7 pages of main content, 9 pages maximum total, anything beyond page 7 references
  only.**
- AAAI two-column **camera-ready** templates from the AAAI-27 Author Kit, used unmodified (no
  margin, font, or spacing tampering). US Letter. Trouble-free high-resolution PDF.
- Supplementary material comes in three kinds — technical supplement, multimedia archive, code
  and data archive — and **reviewers are not required to read any of it**. Therefore **everything
  evaluation-critical stays inside the seven pages**: the operating-point table, the score-based
  discrimination number, and the paired comparison with its corrected p-values, at minimum.
- The reproducibility checklist is **mandatory for all authors**.
- The current source is a longer single-column-style manuscript. **Expect a genuine compression
  pass, not a reformat**: proofs, extended ablations, and sensitivity grids move to the technical
  supplement.

**Confirm in the Author Kit before relying on them** (commonly true at AAAI, not verified here):
whether ethics statements count inside the seven pages; the exact treatment of acknowledgements
at submission; permitted font types; and any restriction on modifying the submission after the
paper deadline.

### 5.3.2 Anonymity (the desk-reject vectors)

- No author or affiliation information anywhere, **including PDF metadata**. The current
  manuscript carries eight author names, four affiliations, and a corresponding email (F3).
- Self-citations in third person.
- **No pointer to the paper's own preprint** or to any non-anonymous material. (Preprints
  themselves are explicitly permitted by AAAI; what is forbidden is the submission identifying
  itself with one.)
- Repository links only as anonymised supplementary code. The public repository organisation
  name and README must not de-anonymise.
- Grant numbers, acknowledgements, identifying URLs, and provenance JSONs containing local paths
  or usernames are all leak vectors. Run the release/anonymisation scanner over the *whole*
  archive, not just the `.tex`.

### 5.3.3 Dual-submission hygiene

AAAI will not consider a paper that is under review, accepted, or published at another archival
venue at the submission deadline. arXiv preprints and non-archival workshops are fine. Confirm
the paper is not concurrently under archival review elsewhere, and do not submit substantially
similar work elsewhere until an AAAI decision or withdrawal.

### 5.3.4 Adversarial desk-reject audit (run last, on the final PDF)

Page count and layout · font embedding · anonymity grep across text *and* metadata *and*
supplementary · reference completeness · checklist present · figure fonts embedded · no
placeholder text · compile warnings triaged. **Exit:** written audit log plus the exact upload
set (main PDF, checklist, supplementary archive).

### 5.3.5 Positioning for this venue

AAAI reviewers are multi-agent-systems and AI people, not financial econometricians. Lead with
the framing in §1.3: **an instrument and an evaluation protocol for measuring emergent
coordination in multi-agent simulations**, with a financial ABM as the testbed and flocking as
the out-of-domain check. Keep the finance machinery (CSAD, LSV, CCK regressions) as *anchoring
evidence* rather than as the spine.

---

## 5.4 STAGE 5 — Extension: more financial use cases

**Objective.** Broaden the evidence base along the axis the reviewers explicitly asked for, and
strengthen the "forward-looking" claim from "causal within a simulator" toward "predictive on
real data".
**Entry.** Stage 4 submitted.

### 5.4.1 The reviewers' specific ask — build this first

> Real-data simulation / past-data training, plotted on a time series that **visually shows the
> correspondence between the price K-line and the bubble direction or the stationary points of
> the Ricci flow**.

Concrete specification of the figure:

- **Two aligned panels sharing one time axis.** Top: OHLC K-line of the instrument or index.
  Bottom: κ̄⁺(t), β⁻(t) and τ_sing(t).
- **Mark on the shared axis:** Ricci-flow stationary / neckpinch points, detector alarm times,
  and the subsequent realised bubble-direction change or drawdown.
- **Annotate each alarm with its lead** relative to the event that followed it.
- **Strictly forward-looking evaluation:** every quantity at time t uses data up to t only;
  train on the past, mark the future. No whole-sample normalisation, no in-sample thresholds.

Candidate data: the 13F stress quarters already used qualitatively, plus one public price
dataset. This single figure is likely worth more to a reviewer than any additional table.

### 5.4.2 The use-case ladder

| Use case | Graph construction | What it buys | Effort |
|---|---|---|---|
| **13F fund overlap, quantitative** | funds as agents; edges = Jaccard overlap of quarterly holdings; sliding 4-quarter window | Upgrades C12 from qualitative to a real head-to-head against LSV / absorption ratio / CATFIN | Medium — the loader and graph builder already exist in some form |
| **Intraday order-flow imbalance** | traders or venues as nodes; edges = co-movement of signed order-flow imbalance | Highest-frequency demonstration; closest to a deployable monitor | High — data access |
| **Sector-ETF constituent co-movement** | constituents as nodes; edges = co-action proxied by flows | Public data, easy to reproduce; good for the library examples | Low |
| **Crypto on-chain co-trading** | wallets as agents; edges = co-trading in a window | The one domain where the *true* agent graph is fully observable — the strongest possible substrate for the paper's thesis | Medium; **strategically the most interesting** |
| **Algorithmic/AI monoculture** | trading models or LLM agents as nodes; edges = decision agreement | Connects to the AI-safety framing; extremely AAAI-relevant | Medium; needs a simulated fleet |
| **β⁻ alarm as a risk signal** | — | Acting on the contagion alarm (reduce exposure) versus not, on simulator paths | Low — but must be framed honestly as a simulator exercise, never as a strategy result |

**[INVARIANT] Real-data framing.** Until a proper out-of-sample protocol with a stated null and
multiple-comparison control exists, real-data material is a **template demonstration**, not a
performance claim. The paper is careful about this today; keep it that way.

---

## 5.5 STAGE 6 — The repository as a library

**Objective.** Turn a reproduction-only repository into an installable, documented instrument
that a third party can point at their own multi-agent system in an afternoon.
**Entry.** Parallel-safe; never on the critical path. Publish only after the owner's
de-anonymisation call.

### 5.5.1 The generalisation that actually matters

The scientific content is already substrate-agnostic; the code is not yet. The library's core
abstraction should be a **substrate contract**:

```
Substrate  →  yields, per step:  actions[t, i]   (required)
                                 prices[t, k]    (optional, only baselines need it)
                                 event_signal[t] (optional, for supervised evaluation)
```

Anything satisfying that contract — a hand-coded ABM, an LLM agent swarm, a Vicsek simulation,
a quarterly holdings file, an on-chain trade log — should flow through the identical
graph → curvature → signals → detector → evaluation pipeline with no pipeline edits.

### 5.5.2 Work items

- **Public API surface:** `Substrate`, `AgentGraphBuilder`, `CurvatureEngine` (transport backend
  behind a Protocol — already done), `Signals` (κ̄⁺, β⁻, τ_sing, V_eff), `Detector` (ABC with
  CUSUM / Kendall / z-score / EWMA / composite), `BaselineRegistry` (already done — adding a
  comparator is one registration), `Evaluator` (lead / recall / FAR / score-AUROC / paired
  tests), `MacroEmitter`.
- **Configuration:** one canonical Pydantic `OperatingPoint`; every boundary config Pydantic v2
  with `extra="forbid"`; hot loops keep plain structs (validate at the boundary, compute with
  structs); configs round-trip through `model_dump()` / `model_validate()`.
- **Quality gates:** `ruff` clean; `mypy --strict` (or pyright) clean on the public API; no
  unused public symbols; no commented-out code.
- **Packaging:** extras `{dev, figures, forecasting, substrates_llm}`; pinned hard dependencies;
  wheel builds and installs in a fresh virtualenv; the README quickstart runs verbatim and states
  which edge kernel is the public default **and why**.
- **Tests:** kernel correctness on graphs with known curvature (cycle / complete / barbell);
  detector behaviour on synthetic steps; statistics against closed forms; a data-integrity suite
  that fails if a placeholder value can reach a committed macro file; an injected-backend test
  proving the seam is real.
- **Worked examples** (this is what makes it a library rather than a repo) — at minimum:
  1. *Bring your own ABM* — 30 lines from an action matrix to a lead-time table.
  2. *LLM agent swarm* — persona simulator to alarm, with the response cache.
  3. *Flocking / robotics* — the Vicsek path, showing no prices are needed.
  4. *Real disclosure data* — the 13F holdings-overlap path.
  5. *Add your own comparator* — one `register_baseline(...)` call, zero pipeline edits.
- **Release hygiene:** MIT licence, citation file, a scanner that fails on secrets, absolute
  personal paths, author identifiers (for the anonymised archive), and the withheld LLM prompt
  corpora. Two artefacts are produced: the **anonymised supplementary archive** and the
  **public repository**.

---

# PART VI — REFERENCE

## 6.1 Global invariants **[INVARIANT — do not violate]**

1. **One geometry pass, many detectors.** Geometry is computed once per (sweep_value, seed) and
   cached; every downstream number is a cheap functional of that cache. Never recompute geometry
   in an evaluator or a table builder.
2. **Cache invalidation by content hash.** Every content-affecting parameter is a hashed field.
3. **Similarity-as-distance.** `d(i,j) = w(i,j)` — not `1 − w`, not `−log w`. Reversing it
   inverts the herding signal. The only `1 − w` anywhere in the pipeline is inside the curvature
   formula itself. Preserve the convention *and* the comment that explains it.
4. **The edge kernel is a disclosed scientific choice, not an implementation detail.** Its
   rationale — that unconditional window agreement can saturate at the sparsification threshold
   under fast activity switching, so the herding clique never densifies unless the kernel accounts
   for it — is scientific content, survives every refactor, and appears in the paper.
5. **Exact sign-flip permutation p-values, Holm-adjusted.** Never a bootstrap-percentile
   substitute; the manuscript advertises the exact test in print.
6. **Score-based AUROC, never binarised-alarm AUROC**, for any discrimination number.
7. **Prose numbers equal emitted macros.** No active `\providecommand` fallback in a compiled
   PDF; the consistency check fails the build otherwise.
8. **Deterministic replay.** Explicit seeded generators, master seed plus hashed per-unit
   derivation, no global RNG touches, one numpy thread per trajectory.
9. **No placeholder may reach a result.** Every emitted macro has a provenance JSON pointing at
   a real producer output. No hard-coded numeric results anywhere in the package.
10. **Honesty over hype.** Every hedge survives every edit. Non-significant is stated as
    non-significant. The rescoping rule exists so this never conflicts with "minimum win".
11. **The LLM-substrate language rule** (§4.3). Mentions of the LLM-driven substrate are
    *motivating* — "the class of systems this instrument is designed for" — and never
    *evidentiary* — "we evaluate on LLM agents" — until traces actually flow through the pipeline.
12. **"Forward-looking" means causal-and-measured** (§2.2): the detector uses only data up to
    time t, and its lead over an independently defined event is measured. It does not mean "we
    predict real crashes."

## 6.2 Risk register and open findings

### Result-flipping risks (must be closed in writing during Stage 2)

| ID | Risk | Status / required action |
|---|---|---|
| **R1** | **Edge-kernel provenance.** Are the headline numbers (272 / 318 / 40) from the same kernel the code now runs? | Config audit says the headline kernel is `action_corr` + `binary` and the code implements it. **Re-verify against the actual E01 config**, and if any variant exists, disclose the choice as a methodological decision with an ablation row. |
| **R2** | **Vicsek label direction.** `supercritical = η < 1.6` (low noise ⇒ ordered). | A sign flip silently inverts the out-of-domain result. Confirm the AUROC direction and the monotone per-η medians agree with the label before quoting C8. |
| **R3** | **γ₃ sign convention.** The bridge predicts γ₃ < 0 under the *stated* CSAD estimand. | Verify the regression's sign against the appendix symbol table. No seed is individually Newey–West significant; the paper frames γ₃ as **sign-consistency, not a hypothesis test** — keep that framing. |
| **R4** | **`n_assets` gate drift** (`≥ 4` in one path, `≥ 2` in another). | Changes which baselines fire, hence the paired-n counts {6,8,9}. Reconcile once and record the choice. |
| **R5** | **Binary-metric sparsity.** At the precision operating point, recall ≈ 0.037 and near-chance binary AUROC are **real**. | Lead with conditional lead and score-AUROC; show binary metrics only with the sparsity caveat attached, or a hostile reviewer re-raises the whole objection. |
| **R6** | **Forecasting head unbacked by code** (C11). | **[OWNER DECISION]** ship or rescope; record in the scoreboard. |
| **R7** | **README-promised scripts.** Several entry points the README documents may not exist. | Verify before any reproducibility claim ships. |
| **R8** | **13F data redistributability.** | If real-data material ships, confirm redistribution rights or publish the loader only. |
| **R9** | **Compute-vs-deadline.** The cache build is multi-hour; the improvement loop is capped at two rounds. | Mitigate by running the cache early and by rescoping rather than compressing the manuscript stages. |
| **R10** | **Gate-versus-honesty tension.** "All claims ≥ mild win" must never create pressure to inflate. | Containment: the rescoping rule, pre-registered operating points, no label-touching tuning, disclosed hash-invalidating changes. **Any agent feeling that pressure escalates to the owner.** |
| **R11** | **Anonymisation leakage.** Author names, affiliations, repository org name, README links, PDF metadata, provenance JSONs containing local paths. | Desk-reject vectors. Scanner over the whole archive plus the adversarial audit in §5.3.4. |

### Findings in the current manuscript (must be fixed before submission)

| ID | Finding | Severity |
|---|---|---|
| **F1** | **Significance overclaimed.** The body reports the Lap-CSAD paired row as significant at α = 0.05 with p = 0.03 — the *raw* permutation p. Holm across the four comparisons gives 0.34 / 0.41 / 0.12 / 0.62: **none significant.** | **Blocking** |
| **F2** | **AUROC contradiction.** The reported 0.48 is a binarised-alarm AUROC and flatly contradicts the "fires 272 steps early" narrative. The score-based replacement is coded but unrun. | **Blocking** |
| **F3** | **Anonymisation.** The manuscript carries eight author names, four affiliations, and a corresponding email. | Blocking for Stage 4 |
| **F4** | **Venue/template mismatch.** The manuscript source has been described both as ICML-2026-styled and as NeurIPS-styled; the target is AAAI-2027. Establish which template the current source uses on first contact. | Planning |
| **F5** | **Naming inconsistency.** The macro is `\diffGongVd` while the table row and prose say "Lap-CSAD". Internally consistent but a maintenance hazard — align on one name. | Minor |
| **F6** | **Vicsek scoring-rule sensitivity.** The body's 0.99 is the at-event score; the appendix discloses that an alternative scoring rule gives ≈ 0.64. Good that it is disclosed — but the body headline must carry the caveat. | Moderate |
| **F7** | **Macro wiring gap.** The main tex does not `\input` an aggregated macro file, so regenerated values would not override the `\providecommand` fallbacks even after a successful run. | **Blocking for any regeneration to matter** |
| **F8** | **Hard-coded reference values.** A Sandhu–Forman reference series in the 13F retrospective was hard-coded in legacy code. Reproduce it from raw data, or label it explicitly as stylised reference values. | Moderate |

## 6.3 Experiment catalogue

Twenty experiments, each with a single entry point and a config. "Claim" refers to §3.4.

| ID | Purpose | Claim | Est. wall-clock | Precondition |
|---|---|---|---|---|
| **E01** | Lead time, CWS, **precision** operating point (2.0, 4.0) | C2, C5, C6 | ~25 min @ 8 workers (400 traj) | none |
| **E02** | Lead time, CWS, **recall** operating point (0.5, 4.0) — *the power fix for C5* | C1, C5 | < 1 min from cache | E01 cache |
| **E03** | Lead time on the LLM-agent substrate | — (scope decision) | ~30 min from response cache; up to ~24 h if calling the API | populated LLM response cache |
| **E04** | N-scaling: N = 66 / 200 / 500 | C10 / robustness | minutes → hours; N=500 LP is the outlier | large-memory machine for N=500 |
| **E05** | Calibration sweep, 5×5 (k_σ, h_σ) | C6, C10 | ~30 min from cache | E01 cache |
| **E06** | Ten design ablations (A01–A10), incl. the cosine-edge **positive control** | C10 | ~3 h | none |
| **E07** | Augmented CCK regression, per seed (Newey–West) | C7 | ~5 min | E01 cache |
| **E08** | Augmented CCK, **pooled with seed-clustered SE** — far more power than per-seed | C7 | ~5 min | E01 cache |
| **E09** | β⁻ contagion detector | C3 | ~10 min | E01 cache |
| **E10** | Sign-threshold sensitivity (κ₊ × κ₋ grid) | robustness | ~1 h | E01 cache |
| **E11** | AA-MI sweep — is the comparator's degeneracy genuine or an artefact of our config? | fairness of C5 | ~2 h | none |
| **E12** | **Agent-vs-price lag** — the same-event lead | **C4** | ~10 min | E01 per-trajectory output |
| **E13** | Vicsek transfer, AUROC at the event | C8 | ~30 min | none |
| **E14** | Vicsek **lead time** with substrate-appropriate CUSUM calibration | C8 | ~30 min | E13 |
| **E15** | Curvature-conditioned forecasting head | C11 | ~4 h training | **[OWNER DECISION]** |
| **E16** | Forecasting paired significance test | C11 | ~10 min | E15 |
| **E17** | 13F real-data retrospective | C12 | ~30 min | data cache; see F8 |
| **E18** | Compute benchmark across (substrate, N, method) | D9 | ~2 h | none |
| **E19** | Stylized facts of the substrate (tail index, vol ACF, kurtosis) | setup credibility | ~10 min | none |
| **E20** | ORC vs AFR-3 curvature head-to-head | "why Ollivier not Forman?" | ~30 min | E01 cache |

**Recommended additions** (from §3.9): a **shuffled-identity negative control** and the
**matched-substrate ablation ladder** (actions → information-theoretic → unsigned curvature →
sign-decomposed curvature). Both are cheap functionals of the existing cache.

## 6.4 Authoritative macro table

Emitters must write **these exact names**; a mismatch silently reactivates a stale fallback.
"Fallback" is the value currently hard-coded in the manuscript — ⚠️ all are pending regeneration.

| Macro | Fallback ⚠️ | Source statistic |
|---|---|---|
| `\leadKappaBarLoose` / `\recallKappaBarLoose` / `\farKappaBarLoose` | 272 / 0.52 / 0.76 | recall-OP median lead, recall, subcritical FAR |
| `\leadKappaBarVd` / `\leadKappaBarVdCI` | 178 / [71, 407] | precision-OP median lead + CI |
| `\aurocKappaBarVd` | 0.48 ❌ | **score-based** AUROC (must replace the binary value) |
| `\diffSrinVd` / `\pSrinVd` | 191.7 / 0.1135 | paired diff + Holm p vs Srinivasan |
| `\diffSandhuVd` / `\pSandhuVd` | 74.4 / 0.203 | paired diff + Holm p vs Sandhu |
| `\diffGongVd` / `\pGongVd` | 153.8 / 0.03 ❌ | paired diff + Holm p vs Lap-CSAD (raw p shown where Holm was promised — see F1) |
| `\diffCSADVd` / `\pCSADVd` | −42.8 / 0.624 | paired diff + Holm p vs CSAD |
| `\betaMinusRecall` / `\betaMinusLead(+CI)` / `\betaMinusFAR` | 0.65 / 318 [272, 344] / 0.81 | β⁻ detector at OP_BETA |
| `\gammaThreeMedian(+CI)` | −0.0072 / [−0.00769, −0.00602] | augmented-CCK γ₃ |
| `\betaTwoBaseMedian` / `\betaTwoAugMedian` | −1.15 / −1.24 | β₂ shrinkage when curvature is added |
| `\agentLeadPriceSteps(+CI)` | 40 / [18, 68] ❌ **placeholder** | pooled same-event agent-vs-price lag |
| `\VicsekAUROC` / `lo` / `hi` | 0.99 / 0.98 / 1.00 | out-of-domain transfer |
| `run*` provenance macros | — | trajectory and seed counts |

Named operating points, printed on every row: `OP_RECALL = (0.5, 4.0)`,
`OP_PRECISION = (2.0, 4.0)`, `OP_BETA = (0.5, 4.0) + Kendall-τ`.

## 6.5 Asset inventory — what exists, what is missing

| Asset | Status |
|---|---|
| `refs.bib` — 44 real entries | ✅ present; **is** the paper's bibliography |
| Manuscript `.tex` tree | ❌ **not supplied** — a CV was uploaded under the filename `main.tex`. Stage 3 cannot begin without it. |
| Code — the partial dump (~55 `.py` files) | ⚠️ the Stage-1 overlay only: gate harness, baseline registry, transport seam, Scheffer detector, statistics, pipelines, tests, three scripts |
| Code — the other ~556 non-`.py` files | ❌ **never supplied**: every experiment `config.yaml`, `expected_results.json`, `pyproject.toml`, `run.sh`, `configs/json/*`, docs. No headline run is possible without them and none can be invented without fabricating science. |
| Shared trace-cache layer | ❓ **existence disputed between prior documents** — resolve first (§5.1.1) |
| Experiment results / panels | ❌ not supplied; only configs were ever seen |
| Founding vision documents | ✅ present — useful for Part IV scope decisions, **expired as execution plans** |
| Public README | ✅ present |

**Explicitly excluded from any public artefact:** LLM prompt corpora (withheld by the paper's own
broader-impact statement), credentials, internal hostnames, absolute personal paths.

## 6.6 Code state as of this document

**Landed and verified (offline, under a test shim — re-verify on the owner's machine):**
- Exact 1-Wasserstein by SciPy linear programming plus a log-domain-stable entropic fallback, so
  curvature is correct with or without POT installed. Validated against closed-form transport
  costs and textbook curvature signs.
- Exact sign-flip permutation p-values (exhaustive for n ≤ 20) replacing an earlier
  bootstrap-percentile p; Holm correction applied across the paired family and emitted as a macro.
- The continuous C6 discrimination score (max post-baseline CUSUM excursion / σ) recorded per
  trajectory, with score-AUROC and bootstrap CI wired into the panel and the macros.
- A Scheffer critical-slowing-down comparator requiring **both** hallmarks (lag-1 autocorrelation
  *and* variance inflation), which avoids the well-known false-positive mode of trend-only CSD.
- A declarative baseline registry: adding a comparator is one registration and zero pipeline
  edits.
- The optimal-transport backend behind a Protocol with proven dependency injection.
- The gate harness: claims ledger as data, the win rubric implemented, a scoreboard that appends
  rather than overwrites, records unsupplied claims as failures, and a CLI that exits non-zero
  unless the gate passes.
- Scripts: geometry benchmark, release/anonymisation scanner, headline-cache runner with macro
  aggregation, scoreboard builder.

**Known gaps**
- The Scheffer comparator is implemented but **not wired into the slate** — it needs a decision
  about which observable it runs on (§6.9).
- No content-hashed resumable geometry cache has been confirmed present (§5.1.1).
- `pip install -e .` and a real `pytest` run have never been exercised; POT was never executed;
  the prior "197 passed / 14 skipped" figure came from a hand-written test shim whose collector
  is scope-sensitive.
- No forecasting module.

## 6.7 Glossary and symbol table

| Symbol / term | Meaning |
|---|---|
| **κ (kappa)** | herding propensity — the coupling constant of the substrate model. Not to be confused with curvature. |
| **κ_c** | the critical value of the herding propensity; the phase-transition point |
| **κ_OR(i,j)** | Ollivier–Ricci curvature of edge (i,j) = 1 − W₁(μ_i, μ_j)/d(i,j) |
| **κ̄⁺ (`kappa_pos_mean`)** | mean curvature over positively curved edges — the **herding** signal |
| **β⁻ (`beta_minus`)** | fraction of strongly negatively curved edges — the **contagion** signal |
| **τ_sing** | first neckpinch iteration under forward discrete Ricci flow — a time-to-collapse estimate |
| **V_eff** | effective action vocabulary, exp(H(p)) over a fixed non-learned FSQ codebook (K = 64) |
| **τ\*** | event time: the first crossing of the substrate's order parameter above θ_event = 0.5 |
| **Δ (lead)** | τ\* − alarm_t, measured only when the alarm precedes the event |
| **FAR** | false-alarm rate on subcritical trajectories (which contain no event) |
| **(k_σ, h_σ)** | CUSUM slack and threshold in units of the baseline σ — the *operating point* |
| **W₁** | 1-Wasserstein (earth-mover) distance between the two lazy-walk neighbourhood measures |
| **α (laziness)** | probability the lazy random walk stays put; fixed at 0.5 for comparability with Sandhu 2016 |
| **T_w, w₀, Δt** | agreement window, sparsification threshold, snapshot cadence |
| **CSAD / CCK** | cross-sectional absolute deviation; the Chang–Cheng–Khorana herding regression |
| **LSV** | Lakonishok–Shleifer–Vishny trading-flow herding measure |
| **CWS** | the Cividino–Westphal–Sornette continuous-spin multi-asset agent-based model |
| **Vicsek** | the self-propelled-particle flocking model used as the out-of-domain substrate |
| **HUGE / MILD / NO WIN** | the three grades of the §3.5 rubric |
| **Rescope** | the honesty-preserving exit: weaken, demote, or remove a claim, with restated text logged |

## 6.8 External constraints — AAAI-27

Verified directly against the AAAI-27 submission-instructions and review-process pages at the
time this document was written. **Re-check before acting; where this table and the AAAI-27
Author Kit disagree, the Author Kit wins.**

| Item | Value |
|---|---|
| Submission site (OpenReview) | author registration opened 17 June 2026; paper submission opened 30 June 2026 |
| **Abstracts due** | **21 July 2026, 11:59 PM UTC-12 (AoE)** |
| **Full papers due** | **28 July 2026, AoE** |
| **Supplementary material and code due** | **31 July 2026, AoE** (3 days after the paper deadline) |
| Phase-1 rejection notifications | 24 September 2026 |
| Author feedback window | 19–25 October 2026 |
| Final accept/reject notification | 30 November 2026 |
| Camera-ready | 14 December 2026 |
| Conference | **16–23 February 2027, Montréal, Canada** |
| **Length** | **7 pages of main content; 9 pages maximum total; anything past page 7 is references only** |
| Format | AAAI two-column camera-ready templates from the AAAI-27 Author Kit; US Letter; trouble-free high-resolution PDF |
| Supplementary | three kinds — technical supplement, multimedia archive, code and data archive; **reviewers are not required to read any of it**, so anything critical to evaluation must be in the main body |
| Reproducibility checklist | mandatory — all authors must complete it |
| Tracks | Main Technical Track, plus a Special Track on AI for Social Impact (EAAI / IAAI / Journal / Doctoral-Consortium calls have their own, later deadlines) |
| Review process | two-phase. **Phase 1: three reviewers; sufficiently negative reviews mean rejection with no opportunity for author feedback.** Phase 2 adds reviewers up to five reviews total, and only Phase-2 papers reach the author-feedback window |
| Multiple submissions | authors on at most 10 AAAI-27 technical-track submissions; no author may be added after submission; overlapping submissions that are not distinct contributions may be summarily rejected |
| Preprints | an unrefereed preprint (arXiv, personal site, social media) or a non-archival workshop version is **not** a blind-review violation. But the submission must carry no citation or pointer to it, **and the preprint itself must not state that the work was submitted to AAAI-27** — violations may lead to summary rejection |
| Self-citation | third person ("Previously, X et al. showed…"); avoid citing unpublished work that would identify the authors; cite as "Anonymous" only where neither option works |
| First page | carries title, abstract, content areas and paper ID — **no** names, affiliations, or funding acknowledgements |
| Reproducibility evidence | code/data must actually be uploaded; AAAI states explicitly that "will be released after acceptance" must **not** be treated as evidence of reproducibility |

**Three implications worth internalising** (stated once, without building a schedule):

1. **The abstract registration is the cheapest gate and it comes first.** A title and abstract
   can be registered from the manuscript as it stands and refined afterwards, provided the change
   is not substantial.
2. **Phase 1 has no rebuttal.** Three reviewers see the paper first, and a sufficiently negative
   set of reviews ends it with no author response at all. The
   internal contradiction between the abstract and the ablation table (findings F1/F2) is exactly
   the kind of thing that ends a paper in Phase 1 — one reviewer has already said in writing that
   they could not evaluate whether the method works. Fixing it is not polish; it is survival —
   internal numerical consistency between the abstract and the tables is the single cheapest
   thing that keeps the paper alive long enough to be argued for.
3. **Seven pages is a hard compression, and the supplement does not rescue it.** Because
   reviewers need not read supplementary material, the operating-point table, the score-based
   discrimination number, and the paired comparison with corrected p-values must all live inside
   the seven pages. If the Stage-2 gate cannot be reached in time, **rescope the claims to what
   the regenerated numbers support** — never compress the rigor and anonymity passes. A
   desk-reject or an internally inconsistent paper costs far more than a narrower honest one, and
   the next submission cycle always exists.

## 6.9 Open decisions — escalate, never guess

| # | Decision | Why it matters | Recommendation |
|---|---|---|---|
| **D1** | **Ship or rescope the forecasting head (C11)?** | It is the largest unbacked claim and the riskiest single work item. | Rescope by default; resurrect as the lead item of a Stage-5/6 extension. |
| **D2** | **Which observable does the Scheffer CSD comparator run on** — aggregate return volatility, cross-sectional dispersion, or the curvature signal itself? | Determines whether the traditional-EWS control is a fair comparator; it is three lines of wiring once decided. | Cross-sectional return dispersion (closest to what a practitioner would monitor). |
| **D3** | **The β⁻ negative-curvature threshold**: −0.1 (sign-decomposition default) or −0.4 (quoted in the β⁻ experiment card)? | Changes C3's headline numbers. | Pin one, ablate the other in the sensitivity grid. |
| **D4** | **The `n_assets` baseline gate**: ≥ 2 or ≥ 4? | Changes which baselines fire and therefore every paired-n. | Pick the value that lets the most comparators run, and record it. |
| **D5** | **Add LPPLS as an appendix-only, price-only comparator?** | Pre-empts a "classical bubble-EWS" reviewer; pip-installable and one registration. | Hold unless a reviewer asks; if added, appendix only, with the observation-layer caveat. |
| **D6** | **Seeds per level: 80 or 160?** | The cheapest legitimate route to the confidence intervals C1–C5 need. | 160 — roughly one extra hour of wall-clock, and it propagates to every table at once. |
| **D7** | **Target venue confirmation and the current template.** | Determines the Stage-3 output format and the Stage-4 compression budget. | Confirm on first contact with the manuscript source. |
| **D8** | **Is the LLM substrate in scope for this paper?** | If not, every LLM mention must be scoped to *motivating* language. | Out of scope for Paper 1; motivating language only. |
| **D9** | **De-anonymisation timing for the public repository.** | The anonymised archive and the public repo are two different artefacts. | Publish the public repo only after the review outcome. |

---

## APPENDIX — Reconciliation notes

Where the superseded documents disagreed, this file resolves as follows, and the resolution is
recorded so that no future agent re-litigates it:

1. **Edge kernel.** Earlier plans named a `coactive_agreement` kernel as the scientific default,
   with a rationale about unconditional agreement saturating at the sparsification threshold. A
   later code audit found no such kernel in the tree and identified the headline kernel as
   windowed action agreement with binary weights. **Resolution:** treat the config as
   authoritative, verify against the actual headline config, and disclose whichever is used.
2. **Cache architecture.** One document describes a content-hashed `.npz` trace cache as the
   central invariant; another reports that the repository has no such layer and recomputes per
   experiment. **Resolution:** the invariant stands as a *requirement*; verifying and, if
   necessary, building it is the first architectural task of Stage 2.
3. **Test counts.** Figures of 128 / 148 / 158 / 164 / 197 passing tests appear across the prior
   reports; they are cumulative snapshots of the same growing suite under a hand-written shim.
   **Resolution:** none of them is authoritative; one real `pytest` run replaces all of them.
4. **The gate harness provenance.** One report corrects an earlier claim that the harness
   pre-existed — it was written during those sessions. **Resolution:** treat it as new code and
   review it as such.
5. **Venue.** The manuscript has been described as NeurIPS-styled, ICML-styled, and
   AAAI-targeted in different places. **Resolution:** finding F4; establish on first contact.
6. **Prior stage numbering.** The old plan's "Stage 1 / 2 / 3" (code → manuscript → enhancement)
   maps onto the current six-stage plan as: old 1A–1D + Workstream P → **Stage 2**; old 2A + 2B →
   **Stage 3**; old 2C → **Stage 4**; old 3A's horizontal expansion → **Stage 5**; old Workstream
   P's productionisation, generalised → **Stage 6**. No prior work item has been dropped; each has
   a home above.

---

## CLOSING NOTE

Two sentences matter more than the rest of this document.

**First: the paper's central defence — that discrimination is real when measured on the
continuous score rather than the binarised alarm — rests on a number that has never been
computed.** Compute it early. Everything else in Stage 2 is downstream of what it says, including
whether the paper's current framing survives.

**Second: the cleanest claim is not currently the headlined one.** The same-event
agent-versus-price lead is a within-trajectory, paired, apples-to-apples measurement of precisely
the thesis, immune to the discrimination problem above — and it is currently backed by a
hard-coded placeholder. Produce it, and consider leading with it.

*Start at §5.1.1 — asset reconciliation — and do not run anything at scale until the configuration
in §5.1.2 is pinned and hashed. Anything not covered above is either an owner decision (§6.9) or a
missing asset (§6.5): ask, do not invent.*
