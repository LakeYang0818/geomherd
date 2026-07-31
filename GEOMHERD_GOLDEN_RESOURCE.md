# GEOMHERD — GOLDEN RESOURCE

**Version 3.0** · single source of project truth · supersedes `GEOMHERD_GOLDEN_SOURCE.md` (v1.0)
and `GEOMHERD_MASTER.md` (v2.0) **in their entirety**, plus every `ORACLE*.md`,
`STAGE*_DELIVERABLE_*.md`, `HANDOFF.md`, `Research_Plan.md`, `Methodology.md` and chat summary.
Delete them. Anything handed to a future agent that is not this file is stale by definition.

**What changed in v3.0.** v1.0 wrote the storyline and the evaluation protocol. v2.0 wrote the
attack surface and the gate map. Neither had been checked against the *code as it actually runs*.
This version has: §3 and §4 are measured from the repository, not read off either document, and
they disagree with both in eight places. The claim ladder (§2) replaces the flat twelve-claim
list as the spine, because the twelve claims are not the same *kind* of claim and grading them on
one rubric is what let an unbacked headline sit next to a solid one.

**How to read it.**
- **[INVARIANT]** — non-negotiable; a refactor that changes it is a scientific change.
- **[OWNER]** — escalate, never guess.
- ⚠️ — a number in the current manuscript that has **not** been regenerated. Not quotable.
- **[MEASURED]** — established by running the code in this repository, not by reading a document.

**Reading order for a new agent:** §1 → §2 → §4 → §6 → §7. Nothing else is required to act.

---

## TABLE OF CONTENTS

| § | Part | For |
|---|---|---|
| 0 | Provenance and the canonical-source rule | everyone, first |
| 1 | The storyline — the paper from zero background | writing, reviewing, explaining |
| 2 | **The claim ladder** — five claims of increasing strength | everyone, always |
| 3 | Frozen definitions, and where code and manuscript diverge | running anything |
| 4 | The attack surface, ranked | planning work |
| 5 | The perk — why this stands out, and the defence | writing, positioning |
| 6 | Performance — dimensions, comparators, SOTA definition | experiments |
| 7 | Scope line — what Paper 1 covers and what it must not | every decision |
| 8 | Invariants | every commit |
| 9 | Assets — what exists, what is missing | before promising anything |
| 10 | Open decisions | escalation |

---

# §0 · Provenance and the canonical-source rule

Multiple manuscript variants exist and **they disagree numerically**. Fix the hierarchy and never
quote across levels.

| Rank | Artifact | Status | Use for |
|---|---|---|---|
| 1 | `geom_main.pdf` + `geom_supp.pdf` (anonymous, cache refresh 2026-05-05) | **CANONICAL manuscript** | every number, claim, framing |
| 2 | The code tree (`geomherd/`, `experiments/`, `scripts/`) | **CANONICAL for definitions** — beats the manuscript wherever they conflict (§3) | config values, encodings, kernels |
| 3 | `Arxiv_GeomHerd….pdf` (public, 12 May 2026, 8 named authors) | **PUBLIC AND STALE** — different numbers, contains a forecasting claim with no code | risk management only (INT-6) |
| 4 | `GeomHerd_compact.pdf`, `Methodology.md`, `GeomHerd.md`, `Research_Plan.md`, `Research_Framework.docx` | **EXPIRED as plans** (`Research_Framework` is a different project: ZSM-MARL) | scope archaeology only |

**[INVARIANT] Rule N — no number is hand-typed.** Every value in the paper `\input`s a macro
emitted from one frozen cache with a provenance JSON beside it. This was already an invariant and
was already violated; that violation is what produced the four-way numeric divergence above.

**[MEASURED] Rule N is enforced for results and not for configuration.** None of `w₀`, `|A|`,
seed counts, `baseline_w` or the operating point is emitted as a macro. That asymmetry — not
carelessness — is the mechanism behind every code-vs-manuscript divergence in §3. Correcting the
prose without closing it buys exactly one revision cycle.

---

# §1 · The storyline

> A reader with no background in Ricci geometry or multi-agent simulation should be able, after
> ten minutes here, to explain what we measure, on what, and why it matters. Every abstract,
> intro, talk and README is a *compression* of this section, never a re-derivation.

## 1.1 Herding is a phase transition

Markets break not because anyone plans it but because independent decisions stop being
independent. When the tendency to imitate crosses a threshold, the system changes character:
below it, individual quirks cancel and shocks are absorbed; above it, one agent's move recruits
its neighbours, whose moves recruit theirs, and a local nudge becomes a market-wide cascade.

Physics has a name — a **phase transition** — and a model class. In the
Cividino–Westphal–Sornette (CWS) model each noise trader holds an opinion vector on the unit
sphere (its allocation across assets) and updates it under a Hamiltonian whose coupling constant
κ is exactly "how much I weigh what my neighbours think". Sweep κ and three regimes appear:
subcritical (idiosyncratic), near-critical (asynchronous local bubbles), supercritical
(synchronised cascades), with the transition at κ_c.

The counter-intuitive part, and the reason this substrate was chosen: **contagion is transmitted
by the cautious agents.** Noise traders herd into asset A; its price rises; risk-averse
fundamentalists rebalance by selling A and buying B, C, D; that buying lifts B, C, D, which
recruits noise traders there. Prudence is the transmission channel.

Why this matters for the paper: it supplies a **ground-truth event**. We know which trajectories
are heading for a cascade and we can define, unambiguously, the moment it begins. Without a
ground-truth event you cannot measure "how early" anything is — which is precisely why the
existing literature reports coincidence rather than anticipation.

## 1.2 Everybody measures downstream

The standard herding toolkit measures **prices**:

- **CSSD / CSAD** (Christie–Huang 1995; Chang–Cheng–Khorana 2000). When everyone herds,
  individual returns cluster around the market return, so cross-sectional dispersion falls faster
  than linearly in market moves. Twenty-five years of empirical herding research runs on this.
- **Correlation-graph methods.** Build a graph over *assets* with correlation-derived edges and
  compute a network statistic — Laplacian energy (Lap-CSAD), or, closest to us,
  Ollivier–Ricci curvature (Sandhu 2016; Srinivasan 2026; Samal, Wang, Akgüller, Sánchez García).

Both share one structural weakness: **prices are the output of the coordination process, not the
process.** Return correlation is what herding *leaves behind*. Sánchez García & Gherghe (2024)
examined exactly the Sandhu indicator and concluded it is **ex-post, not predictive** — a
diagnosis, not a warning.

The image to keep: you can diagnose a traffic jam from the pattern of brake lights, but the jam
was decided a mile back, when drivers started matching each other's speed.

## 1.3 What multi-agent simulation changes

This is the hinge of the paper and the part that connects pure geometry to applied agentic AI.

In a real market you cannot see who is copying whom. Order flow is anonymised, intent is private,
the interaction graph is unobservable. So the literature had no choice: it measured the shadow,
because the object was invisible.

**In an agent-based or LLM-driven simulation the object is not invisible — it is the primary
output.** A simulator running N persona-conditioned agents *emits, at every step, exactly who did
what*. The interaction structure that real markets hide is sitting in memory and normally thrown
away.

> A multi-agent simulator is a **world model whose internal coordination state we usually
> discard.** GeomHerd is the instrument that reads it.

That also reframes who should care. As LLM-agent simulations become standard tooling — market
microstructure, policy sandboxes, social dynamics, AI-monoculture risk — those simulators need
**instruments**: well-defined, comparable, statistically grounded measurements of emergent
coordination, plus a protocol for deciding whether one instrument beats another. GeomHerd
contributes one instrument and one protocol. **Finance is the testbed, not the thesis.**

## 1.4 Why geometry, and what curvature sees that correlation cannot

The natural objection: if you have the action stream, why not compute a correlation and be done?

Because coordination has **shape**, and scalars destroy it. Two systems can share the same average
pairwise agreement while being structurally different:

- one large tightly interlocking clique — a single herd;
- two medium cliques joined by a handful of edges — two herds and a fuse between them.

The first is dangerous when it turns; the second is dangerous *now*, because a shock in one
cluster has a short high-traffic path into the other. Mean correlation cannot tell them apart.
Edge-level curvature can.

**Ollivier–Ricci curvature, in one sentence with no manifolds:** put a lazy random walker on each
endpoint of an edge, look at the two probability clouds over their neighbourhoods, and ask how
expensive it is to transport one cloud onto the other, relative to the length of the edge.

    κ(i,j) = 1 − W₁(μ_i, μ_j) / d(i,j)

- **κ > 0 — cheap transport.** Neighbourhoods overlap; i and j's social worlds are the same world.
  This is *herding* in structural form. (Smoothly: a sphere — geodesics converge.)
- **κ < 0 — expensive transport.** Neighbourhoods are disjoint and the edge is the only way
  across: a **bridge**, a bottleneck carrying all traffic between two communities. This is
  *contagion infrastructure*. (Smoothly: a saddle — geodesics diverge.)
- **κ ≈ 0 on a heavy edge — a neckpinch candidate.** Under Ricci flow this is where the geometry
  is about to tear.

Curvature is therefore not a fancier correlation. It is a **signed, local, structural** quantity
that distinguishes *cohesion* from *conduction* on the same graph at the same instant, per edge.
The whole method is built on that distinction.

**The Ricci-flow half.** Ricci flow evolves the metric so positively curved regions contract and
negatively curved regions stretch: `w ← w(1 − ε·κ)`. Run it forward from the graph you have *right
now* and cliques tighten while bridges thin until one pinches off — a **neckpinch**. The number of
iterations to the first pinch, **τ_sing**, is a time-to-collapse estimate produced by evolving the
current geometry forward. Prior financial Ricci-flow work runs flow-and-surgery to *decompose a
historical graph*; we run it to *estimate a time*. Same mathematics, opposite temporal direction.

**The picture to keep.** A crowd in a square. Correlation asks "are people moving the same way?"
Curvature asks "how tightly is the crowd packed, and where are the narrow corridors between the
packed parts?" Ricci flow asks "if the packing keeps going, how many more seconds until a corridor
closes?" All three are visible before anyone reaches the exit.

## 1.5 The four quantities

All four come from one expensive geometry pass.

| Signal | Plain language | Definition | Role | Code status |
|---|---|---|---|---|
| **κ̄⁺** (`kappa_pos_mean`) | how tight the herd is | mean κ over edges with κ > +0.1 | **primary herding detector** | ✅ persisted |
| **β⁻** (`beta_minus`) | how much contagion wiring exists | *fraction* of edges with κ < −0.1 | contagion detector (fraction) | ✅ persisted |
| **κ̄⁻** (`kappa_neg_mean`) | how *deep* the bridges are | mean κ over edges with κ < −0.1 | contagion **discrimination** statistic | ❌ **[MEASURED] never persisted** — see §3 |
| **τ_sing** | flow steps until the geometry tears | first neckpinch iteration under forward Ricci flow | forward-looking descriptor | ❌ **[MEASURED] implemented in `geometry/ricci_flow.py`, called by nothing** |
| **V_eff** | how much behavioural variety is left | exp(H(p)) over a fixed non-learned 3-D FSQ codebook, K = 4³ = 64 | information-theoretic companion | ✅ persisted (from returns) |

**Why the sign decomposition is itself a contribution.** Prior geometric work reports one number:
the global mean curvature. Averaging over signed edges cancels the two phenomena against each
other — a tightening herd (positive) and thickening bridge structure (negative) partially
annihilate in the mean. Splitting the spectrum at ±0.1 gives **two detectors with genuinely
different behaviour**: κ̄⁺ is precise, β⁻/κ̄⁻ is early and high-recall, so together they cover
different corners of the precision/recall plane. No single-scalar baseline can make a coverage
argument.

⚠️ **But note which statistic the contagion claim rests on.** The manuscript scores contagion
discrimination at AUROC 0.898 on the **depth** κ̄⁻, and reports the *fraction* β⁻ at AUROC 0.267.
The depth is the one that is not in the cache. That number is currently unrecomputable.

## 1.6 From a signal to an alarm

A signal that "rises during the crisis" proves nothing. Anticipation needs a detector, an event,
and a false-alarm budget.

1. **Baseline** — mean and σ of the signal over a pre-stress window, estimated **inside** each
   trajectory so no label leaks.
2. **Detector** — one-sided **CUSUM** (Page 1954), slack k·σ, threshold h·σ, firing at the first
   cumulative deviation past the threshold. On the contagion side, OR-combined with a Kendall-τ
   slope test so a slow monotone drift also fires.
3. **Event** — τ* = first time the substrate's order parameter crosses θ_event = 0.5. A property
   of the *simulator*, not of our signal.
4. **Lead** — Δ = τ* − alarm_t.
5. **Cost** — false-alarm rate on trajectories with no event, disclosed beside every recall.
6. **Operating points are named, pre-registered, and printed on every row.**

Item 6 exists because its absence produced the reviewer's central complaint.

**[INVARIANT] Two leads, always reported together.**
*Conditional* median lead (over trajectories that fired) flatters a rare-firing detector: it is
length-biased, because the trajectories it fires on are the easy ones. *Censored* mean lead credits
a non-detection with zero. In the reference build a detector with recall 0.05 posted a conditional
median lead of **200** and a censored mean lead of **10**. Never report a lead in a table that does
not also carry its FAR and its recall.

## 1.7 The theoretical anchor: the CSAD bridge

Why should a geometric quantity have anything to do with herding as economists have measured it
for 25 years? Because under a mean-field approximation they are the same object from two sides:

    CSAD_t = σ_ξ √(2/π) · (1 − κ̄_OR(t))^{1/2} + O(N^{−1/2})

Cross-sectional absolute deviation is *monotonically decreasing* in mean curvature. As the
geometry tightens, dispersion collapses. Same phenomenon; the geometric side is computed on the
upstream object and is therefore available earlier.

**[INVARIANT] Honesty about its status.** This is a **dominant-order scaling identity, not a
theorem.** The step computing the closed-form W₁ between near-degenerate kernels has no remainder
bound. The manuscript says so; no editing pass may quietly upgrade it to "theorem" or "proof". Its
job is to make the interpretation principled and to generate a falsifiable prediction we then test:

> Augmented CCK: CSAD_t = α + γ₁|R_m,t| + γ₂R²_m,t + **γ₃·κ̄_t** + ε_t, prediction **γ₃ < 0**,
> with |γ₂| shrinking when curvature is included.

Framed as **sign-consistency across seeds**, not as a hypothesis test, because individual seeds are
not Newey–West significant. Keep that framing.

## 1.8 The same story, four ways

**To a geometer.** Discrete Ollivier–Ricci curvature on a time-varying weighted graph whose edges
are behavioural agreement; the curvature spectrum decomposed by sign into a cohesion functional and
a bridge-density functional; the forward discrete Ricci flow's first neckpinch used as a stopping
-time estimate. Distance convention `d(i,j) = w(i,j)` — similarity as distance — which is what
makes curvature read agreement-density and preserves the sign of the herding signal.

**To an agents/LLM researcher.** Multi-agent simulators produce an action stream we normally throw
away. We turn it into a dynamic interaction graph and measure the geometry of emergent
coordination, giving a quantitative, comparable early-warning signal for when a population of
agents is about to synchronise — plus a benchmark protocol for judging such signals against each
other. It runs on any substrate emitting discrete actions: hand-coded ABM, LLM personas, flocking
particles.

**To a quant.** A herding indicator computed on order *intent* rather than realised returns,
evaluated like a change-point detector — detection delay under matched false-alarm control —
against CSAD, LSV and the curvature-on-correlation-graph literature, with paired bootstrap CIs and
multiple-comparison correction.

**To a sceptical reviewer.** The claim is not "curvature is high during crashes". It is: *an alarm
defined only on data up to time t fires a measurable number of steps before an independently
defined event, more often and earlier than the same alarm rule applied to price-derived signals,
at a matched false-alarm budget — and this survives multiple-comparison correction, or is
honestly reported as not surviving it.*

## 1.9 The pipeline

```
  SUBSTRATE   any system emitting a discrete action per agent per step
  CWS agent-based market (headline) · Vicsek flocking (out-of-domain)
  LLM persona simulator · on-chain wallets · 13F holdings
              │  actions A[t, i]        (prices only feed the baselines)
              ▼
  AGENT GRAPH  G_t over N agents, every Δt = 10 steps
  edge weight = action agreement over window T_w = 100
  sparsify at w₀   ·   distance d(i,j) = w(i,j)   [INVARIANT]
              ▼
  CURVATURE    κ_OR per edge, exact LP W₁, laziness α = 0.5
              ▼
  SIGNALS      κ̄⁺ (cohesion) · β⁻, κ̄⁻ (bridges) · τ_sing (flow) · V_eff (entropy)
              ▼
  DETECTOR     one-sided CUSUM on a pre-stress baseline (+ Kendall-τ on the bridge side)
              ▼
  EVALUATION   lead vs τ*, at a MATCHED false-alarm budget, paired against 8 comparators
```

---

# §2 · The claim ladder **[the spine of the project]**

These are five different claims of increasing strength. The manuscript currently mixes them.
**Separate them in prose and defend them separately.** The single most common failure mode in this
project is defending L2 evidence with L4 language.

| # | Claim | What it requires | Status |
|---|---|---|---|
| **L1 — Discrimination** | The continuous curvature statistic separates coordinating from non-coordinating trajectories | score-AUROC + CI | ✅ 0.921 [0.894, 0.946] ⚠️ — **but see INT-1, INT-3, INT-13** |
| **L2 — Ordering** | On the same trajectory the agent-graph alarm precedes the price-graph alarm | within-trajectory paired test | ⚠️ 80 steps on "361 paired trajectories", p<10⁻⁴ — **arithmetically impossible as reported (INT-2)** |
| **L3 — Anticipation, not a threshold artifact** | The lead survives matched false-alarm budgets and quantile-matched thresholds | censored detection delay at common FAR; quantile-matched θ | ❌ **not done.** The paper concedes it: *"A censored detection-delay comparison at a common false-alarm budget is the right end-to-end statistic and we do not report one."* |
| **L4 — Genuine prediction** | At time *t*, the statistic predicts an **unrealised** future | counterfactual ensemble branching / hazard model | ❌ **does not exist.** τ_sing, the descriptor sold as forward-looking, scored a lead of **−93 steps** in the arXiv table and is **not computed at all** in the current code |
| **L5 — Real markets** | The same operator, unchanged, fires before real stress events at a disclosed FAR | multi-event real-data panel + matched controls | ❌ one on-chain attempt, **failed its own feasibility gate** |

**What the paper is entitled to say today:** L1, and L2 once INT-2 is fixed.
**What "forward-looking" in the title currently means:** L2.
**What reviewers read it as:** L4/L5.

That gap is the whole problem — and it is closable. L3 is post-processing over an existing cache.
L4 and L5 are new but cheap relative to their effect.

**[INVARIANT]** "Forward-looking" means *causal-and-measured*: the detector uses only data up to
time t and its lead over an independently defined event is measured. It never means "we predict
real crashes" until L5 has evidence.

---

# §3 · Frozen definitions, and where the code and the manuscript diverge

## 3.1 The authoritative configuration

Read from the code, to be propagated into the manuscript:

```
substrate      CWS (Cividino–Westphal–Sornette n-vector)
               N = 66 noise traders (+ N/10 fundamentalists), n_a = 4 assets,
               T = 1200, action_mode = "position", κ_c = n_a = 4
sweep          κ/κ_c × 80 seeds = 400 trajectories (240 super / 160 sub)
action alphabet  [MEASURED] A = {±1, ±2, ±3, ±4},  |A| = 8      # see M-2 below
edge kernel    action_corr (windowed identical-action frequency), binary weights
window         T_w = 100 ; snapshot Δt = 10 ; sparsify threshold w₀
curvature      κ_OR = 1 − W₁(μᵢ,μⱼ)/d(i,j), α = 0.5, exact LP W₁, Dijkstra ground metric
               d(i,j) = w(i,j)   ← similarity-as-distance, [INVARIANT], see M-6
sign split     κ₊ = +0.1, κ₋ = −0.1
event          τ* = min{t : V_a(t) > 0.5},  V_a(t) = ‖mean_i σ_i(t)‖ ∈ [0,1]
```

## 3.2 The divergence ledger

**The code is right and the manuscript is wrong on five counts.** Each is a desk-level credibility
hit if a reviewer diffs the method section against the artifact. **Two of them additionally block
downstream computation**, because the value is genuinely *unpinned* — several live candidates and
nothing in the repo decides. That distinction is the useful output of the reconciliation gate.

| ID | Manuscript says | Code says | Verdict | Gates |
|---|---|---|---|---|
| **M-1** | "sparsify at **w₀ = 0.5**" (§2.1) | `AgentGraphConfig.threshold = 0.25` | **Manuscript wrong.** Worse: the ablation grid reports `A05_threshold_0.50 → AUROC 0.447`, so the method section documents the configuration the ablation shows *destroys the signal*, and §3.5 says so two pages later. **Fix to 0.25 everywhere.** | submission |
| **M-2** | "A = {buy, hold, sell}, \|A\| = 3" | `action_mode="position"`: `act = sign(σ[i,k])·(k+1)`, k = argmax\|σᵢ\| | **Both prior documents wrong.** The manuscript says 3; MASTER v2.0's correction says `2n_a+1 = 9`. **[MEASURED] the realised alphabet is 8.** σ lives on the unit sphere, so the argmax coordinate is never exactly zero and **0 is never emitted**. Chance agreement is 0.125, not 0.111 and not 0.333. | submission |
| **M-3** | "across **400 supercritical seeds**" (§3.3) | 240 supercritical / 160 subcritical | **Manuscript internally inconsistent** — the supplement already says 240. Pick 240 or say "all 400 trajectories". | submission |
| **M-4** | Fig. 1: "κ̄ rises through the geometric threshold θ_geom = 0.30" | Detection is CUSUM on a rolling baseline; no fixed 0.30 threshold exists anywhere | A schematic describing a rule the paper does not use. Relabel as illustrative or redraw with the actual alarm. | submission |
| **M-5** | supplement: CUSUM baseline window **W = 10** | arXiv and `reviewer_response.py`: **35**; config dataclass default: **20** | **[MEASURED] THREE live values, not two.** Every lead number depends on which runs, and nothing decides. **Pin before any run** — D2 recommends 35. | **downstream** |
| **D1** | OP_RECALL = (0.50, 4.0) [arXiv] / (0.50, 2.0) [canonical] | **[MEASURED]** `experiments/common.py::OP_RECALL = (0.5, 2.0)`; the `CusumCfg` dataclass defaults to **(2.0, 4.0)**, which *is* OP_PRECISION | Worse than a two-way split: running any experiment off the bare config reports the **precision** point while the prose quotes the **recall** point, and no table says so. **Pin before any run.** | **downstream** |
| **D3** | β⁻ threshold τ_neg = −0.4 (E09 card) | sign-decomposition default −0.1 | Pin −0.1, ablate −0.4. Blocks the β⁻ recalibration. | submission |

## 3.3 Structural defects in the instrument itself

These are not bookkeeping. Each one changes a reported number.

**M-6 — the metric-consistency defect. [highest technical risk in the project]**
The **numerator** W₁ is measured in the weighted *shortest-path* metric; the **denominator** is the
*direct* edge weight. They agree only when the direct edge is the geodesic. Under `d = w` a strong
edge is a **long** edge, so any 2-hop detour costs ≥ 2·w₀ — and **every edge with w > 2·w₀ is not a
geodesic.** In a forming herding clique w → 1, so *none* of the clique edges are. The defect is
concentrated exactly in the regime where the signal is claimed, and it **inflates |κ| there**.
Until the audit runs, treat AUROC 0.921 and every lead as an **upper bound**. This is one cheap
diagnostic (no optimal transport at all) away from being either a non-issue or a headline-flipping
issue. **[MEASURED]** on reference graphs: a *uniform* clique is perfectly consistent (1.00) while a
*core + weak periphery* graph is 0.67–0.71 with the worst edge overstating by 1.5–1.8×. Which one
the real snapshots resemble is an empirical question, not a judgement call.

**M-7 — the dyad artifact.** An isolated 2-node component has μᵢ = μⱼ = (½, ½), so W₁ = 0 and
**κ = +1 exactly** — above any real clique (K₄ gives +0.667, K₅ +0.625). A fragmented,
*non-coordinating* subcritical graph therefore reads as maximal positive curvature. **[MEASURED]**
in the reference end-to-end build, adding the degree-aware guard moved AUROC **0.27 → 0.83**.
Expect movement. `e17_gate`'s saturation check has been detecting this all along without naming it.

**M-8 — mutual inactivity counts as agreement.** `_agreement_binary` iterates `np.unique(A)`, which
**includes 0**, so two agents that both do nothing "agree". On CWS this is inert *because 0 never
occurs* (M-2) — which is precisely why it has never been caught. **[MEASURED]** on a 97 %-inactive
substrate: mean pair agreement 0.934 and **100 % of pairs survive w₀ = 0.25**. The graph is complete
and carries no information. This is the untested path the entire real-data track depends on
(INT-5), and it must be closed before any on-chain or 13F run.

**M-9 — orientation is assumed, not declared.** Every detector is scored as "higher = more
alarming". That is **false** for CSAD, Lap-CSAD, V_eff, Jiang and the bridge depth κ̄⁻. An inverted
detector reflects its AUROC across chance, which is indistinguishable from "carries no signal" —
and Table 3 has three rows sitting just below 0.5 (LSV 0.438, AA-MI 0.434, Jiang 0.481). Whether
those are weak baselines or *mis-declared* baselines decides whether "we beat this baseline" is
safe to write. **[MEASURED]** in the synthetic check, a deliberately mis-declared comparator scored
0.19 as configured and 1.00 flipped.

**M-10 — the units trap.** `signals` and `snap_times` live in **snapshot space**; `event_t` lives in
**simulator steps**. Differencing them naively multiplies every lead by the stride — 10× under the
frozen config. Every lead must be emitted in **both** units with the ratio asserted equal to the
stride.

**M-11 — the co-fire bound.** `n_paired ≤ min(recall_ours, recall_other) × n_eligible`. A reported n
above that bound cannot exist whatever the p-value beside it says. This is the tripwire that
catches INT-2.

## 3.4 Two laws that decide feasibility before any compute

**Feasibility law.** Expected co-active agreements per pair over a window of W buckets:

    E = W · p² / |A|   ≥ 3      (p = P(an agent acts per bucket))

Below E ≈ 3 the agreement matrix is noise and no threshold rescues it.

| Configuration | p | \|A\| | W | E | |
|---|---|---|---|---|---|
| CWS, position encoding | ≈ 1 | 8 | 100 | 12.5 | ✅ |
| on-chain, **trade-event** encoding | 0.032 | 3 | 24 | **0.008** | ❌ this is why the first real-data run failed |
| on-chain, **position** encoding | ≈ 1 | 3 | 24 | 8.0 | ✅ |

**Resolution law.** The finest lead a panel can resolve is ≈ **9 / rate** buckets. **[MEASURED]** the
1600-row on-chain export gives rate ≈ 0.048 at a 30-wallet panel ⇒ **32-hour resolution**; it cannot
support an hours-scale lead claim at *any* parameter setting. An hours-scale claim is a
**data-volume requirement, not a tuning choice.** The fix is pulling more data; nothing else works.

**Power law (paired tests).** The exact sign-flip test has a p-floor of 2⁻ⁿ one-sided. At n = 5 the
smallest attainable p is 0.031; after Holm across three comparators, **nothing below n ≈ 8 can ever
reach 0.05** however large the effect. The fix for a non-significant paired row is **n** — recall-side
operating points, more seeds — and never rhetoric.

---

# §4 · The attack surface, ranked

🔴 can sink the paper · 🟠 costs a reviewer's confidence · 🟡 must be tidy

| ID | Problem | Sev | Closed by |
|---|---|---|---|
| **INT-1** | **FAR 0.912 at the winning operating point.** Every significant paired result is computed where the detector fires on 91 % of *non-event* trajectories. A reviewer reads: *"of course it's early, it's always on."* The paper concedes the right statistic is missing. | 🔴 | A1 matched-FAR frontier + A2 label repair |
| **INT-2** | **361 > 240.** The headline paired set is "361 trajectories where both alarms fire before τ*", but only 240 are supercritical. Either subcritical runs also produce τ* — in which case the sup/sub label is not the event label — or it is a bookkeeping error. Same arithmetic in Table 2: n_paired = 47 against a comparator with recall 0.07. | 🔴 | A2, I2 |
| **INT-3** | **Metric inconsistency inflates \|κ\| in the supercritical regime** (M-6). | 🔴 | I1 |
| **INT-13** | **The dyad artifact** (M-7): fragmented subcritical graphs read as maximal positive curvature, so the reported separation may be *reversed in origin* — the guard moved AUROC 0.27 → 0.83 on the reference build. | 🔴 | G6 dyad guard + full re-emit |
| **INT-4** | **Density beats curvature** on discrimination (0.974 vs 0.894) and the rebuttal is prose, not evidence. | 🟠 | F1 degree-preserving rewiring null |
| **INT-5** | **The kernel the real-data track needs has never been exercised.** `A10_coactive_kernel` reproduces `A00_headline` to three decimals because CWS has no inactivity, so coactive ≡ binary. Real on-chain data is 97 % inactive, so the real-data result would be driven by an **untested** kernel (M-8). | 🟠 | R2 |
| **INT-6** | **Public/stale divergence + double-blind exposure.** The arXiv version is named, contains withdrawn numbers and an unbacked forecasting figure. | 🟠 | I4 |
| **INT-7** | **Baselines look handicapped, not beaten.** CSAD and LSV computed on an n_a = 4 cross-section; LSV scores 0.438 with recall 1.00 in *both* regimes; Lap-CSAD never fires; AA-MI returns a degenerate flag on **400/400** trajectories; the two price-graph baselines return *identical* paired statistics. Every one reads as an implementation failure. | 🟠 | F2 home-turf protocol + F3 n_a scaling + M-9 orientation audit |
| **INT-8** | **Circularity of the lead.** κ̄⁺ crossing an agreement threshold and V_a crossing 0.5 are two functionals of the same action stream with *unmatched stringency*. | 🟠 | A3 quantile-matched thresholds |
| **INT-9** | **τ_sing unevaluated and, [MEASURED], not even computed** — `ricci_flow.py` is called by nothing. Sold as contribution 3. | 🟠 | A4, or demote |
| **INT-10** | **β⁻ at recall 0.01.** Not a result. And the statistic the 0.898 is scored on (κ̄⁻ depth) is not in the cache. | 🟠 | M2 recalibration + persist κ̄⁻, or report as a negative result |
| **INT-11** | **Prop. 1 is a scaling heuristic** with an admitted missing remainder bound; the empirical test (γ̂₃ = −0.00026, 67 % sign consistency) is very weak evidence. | 🟡 | M3 special case + numerical scaling |
| **INT-12** | **Vicsek is n = 1 OOD substrate**, 20 seeds/η, scoring-rule sensitive (0.99 at-event vs ≈ 0.64 under an alternative rule). | 🟡 | F4 |

## 4.1 The numbers ledger — the three-way divergence

Every row is the *same claim* reported differently. Publish one column; archive the rest.

| Quantity | arXiv (stale) | Canonical main | Note |
|---|---|---|---|
| Median lead, recall point | 272 @ (0.50,4.0) | **213** @ (0.50,2.0), CI [179,247] | |
| Median lead, precision point | 178, CI [71,407] | **154**, CI [135,173] | |
| Recall / FAR at recall point | 0.52 / 0.76 | **0.869 / 0.912** | ← INT-1 |
| score-AUROC | *(binary 0.48 reported)* | **0.921** [0.894,0.946] | ← the C6 fix |
| Same-event agent-vs-price lead | 40 pooled *(hard-coded placeholder)* | **80**, CI [60,120], 0.681 of **361** pairs | ← INT-2 |
| Paired advantage vs Srinivasan / Sandhu | 191.7 (p .11) / 74.4 (p .20) | **140 / 140**, Holm p<10⁻⁴, n=47 | ← INT-2 again |
| Lap-CSAD paired row | 153.8, **p = 0.03** *(raw p sold as significant)* | **absent** — Lap-CSAD never fires | |
| β⁻ contagion | recall 0.65, lead 318, AUROC 0.80 | recall **0.01**, lead 489, AUROC(fraction) **0.267**, AUROC(depth) 0.898 | ← depth not persisted |
| γ̂₃ (augmented CCK) | −0.0072, CI [−0.00769,−0.00602] | **−0.00026**, negative in 0.670 of seeds | 28× smaller |
| Vicsek | **AUROC 0.99** [0.98,1.00] | qualitative monotone only (+0.08 → −0.26) | alt. rule ≈ 0.64 |
| τ_sing | lead **−93**, AUROC 0.48 | described, **never evaluated** | |
| Forecasting head | headline claim, Fig. 4 | **removed** | |

Two structural reads:
1. **The canonical revision is more honest and mostly stronger.** But the arXiv is public, and a
   reviewer who finds it sees the same experiments with a 28× larger γ̂₃, a 65× larger β⁻ recall,
   and an OOD AUROC since withdrawn.
2. **Two contributions in the canonical contribution list are unsupported:** τ_sing has no
   experiment, and β⁻ fires on ~1 % of trajectories.

---

# §5 · The perk — why this stands out

## 5.1 Three layers of differentiation

| Layer | Claim | Contestable by a baseline? |
|---|---|---|
| **Substrate pivot** | measure the object (agent coordination), not the shadow (prices) | No — price-graph methods structurally cannot |
| **Instrument innovation** | signed, edge-level, detector-wrapped, flow-forecast curvature | Partially — Forman/AFR-3 is a real alternative (E20) |
| **Capability** | runs where prices do not exist | No — this is a capability win, state it as one |

## 5.2 Perk A — forward-looking, not backward-looking

Five things make the temporal direction real rather than rhetorical:

1. **Causal detector.** CUSUM baselines are estimated on the first W samples of each trajectory
   only. Future data cannot move a past alarm — this is asserted by a test, not assumed.
2. **An independently defined event.** τ* comes from the simulator's own order parameter, fixed
   before any detector runs.
3. **The lead is measured, not asserted**, and at a *matched* false-alarm budget once L3 lands.
4. **Ricci flow is a forecast operator.** τ_sing evolves the *current* geometry forward and reports
   iterations to first neckpinch. Prior work (Ni 2019; Srinivasan 2026) runs flow-and-surgery to
   decompose a historical graph. Same mathematics, opposite temporal direction.
5. **Same-event comparison.** On trajectories where *both* alarms fire before the event, the gap
   between them is measured directly: one trajectory, one event, two detectors, one number.

**Free argument the paper should already be making:** κ̄⁺(t) reads a **trailing** T_w = 100 window
while V_a(t) is instantaneous — so the construction is *handicapped* by ~T_w steps. Saying so costs
nothing and makes the measured lead much harder to explain away.

**What "forward-looking" does *not* yet mean:** not an out-of-sample forecast on real data; not a
trained predictive model; not real-crash prediction. Those are L4/L5 roadmap.

## 5.3 Perk B — the instrument innovation

The reviewer question to survive is *"isn't this just Ollivier–Ricci on a different graph?"*
Six specific changes:

1. **New substrate with a defended construction.** Nodes are *individual agents* — not persona
   super-nodes (which average away the heterogeneity that produces structure) and not assets (which
   would rebuild the price-correlation graph we are getting upstream of). Five construction axes
   ablated, not asserted.
2. **Similarity-as-distance.** `d = w`, deliberately not `1−w` and not `−log w`. Reversing it
   inverts the herding signal. A real modelling decision with a consequence. **[INVARIANT]** — and
   see M-6, which is the honest cost of that choice.
3. **Sign decomposition into two operational scalars**, converting a descriptive index into two
   detectors occupying different precision/recall corners.
4. **Ricci flow as forecast, not segmentation** (τ_sing).
5. **A detector-theoretic wrapper.** The geometry literature reports *levels*; we report *alarms*,
   with named operating points and a false-alarm budget.
6. **An information-theoretic companion needing no graph.** V_eff from a *fixed, non-learned* FSQ
   codebook — no fitting step, no leakage. A measurement, not a model.

Plus the CSAD bridge: the first formal link between graph curvature and the canonical statistical
herding measure. Prior work (Lap-CSAD) augmented CSAD with Laplacian energy by analogy; we derive
a scaling relation.

## 5.4 Perk C — a capability the baselines structurally cannot have

Every price-graph baseline requires prices. GeomHerd requires only *actions*.

- **Out-of-domain transfer.** The identical pipeline runs on Vicsek self-propelled particles, where
  "price" is meaningless. No price-graph method can even be *attempted*. State this as a capability
  claim, not a marginal accuracy win.
- **Same-substrate fairness.** AA-MI also runs on the action stream, so the win is not merely
  "actions beat prices" — it is that *geometry* beats a same-substrate information-theoretic
  summary. (Conditional on fixing INT-7: AA-MI currently returns degenerate on 400/400.)
- **Deployability wherever intent is observable.** LLM agent swarms, algorithmic trading fleets,
  copy-trading platforms, disclosed 13F holdings, on-chain co-trading.

## 5.5 Positioning against the closest work

| Work | What it does | What it lacks that we have |
|---|---|---|
| **Sandhu 2016** (Sci. Adv.) | ORC on stock correlation networks spikes in crises; attributes it to "the well-known herding effect" | The attribution is never formalised or measured; price substrate; no detector, no lead |
| **Srinivasan 2026** | Ricci flow + neckpinch surgery on the NASDAQ-100 correlation graph | Surgery used retrospectively for segmentation; no anticipation metric |
| **Sánchez García & Gherghe 2024** | Extends the Sandhu indicator, concludes it is **ex-post, not predictive** | This is the critique GeomHerd exists to answer — cite as motivation, not competitor |
| **Samal 2021** | Compares four curvature notions over 32 years | A curvature-*notion* study — belongs in our ablation axis, not the baseline slate |
| **Lap-CSAD (Huang 2023)** | Augments CSAD with Laplacian energy | A scalar spectral summary of a price network; we supply a signed edge-level object and a derived scaling law |
| **Jiang 2023** | ORC on multivariate reactive point processes | Closest on "events not prices"; still observation-layer, no agent identity |
| **Neuro Ricci Flow (IEEE 2026)** | Neural-ODE-learned Ricci flow on a returns+ESG manifold | Most advanced competing geometric method — but reads the price layer, inheriting exactly the lag we critique. No public code. **Cite and position; do not re-implement.** |
| **LLM market simulators** (TwinMarket, FCLAgent, MASS, FinCon) | Build the agentic worlds | They *produce* the substrate; none *measure* its coordination geometry. We are the instrument layer above them. |

**One-sentence position:** *prior geometric finance measures the shadow after the fact; we measure
the object before the fact, with a detector and an error budget.*

## 5.6 The attacks that will come, and the answers

| Attack | Answer |
|---|---|
| "You only work in a simulator where you happen to observe everything." | Correct, and stated. The contribution is an instrument for observable-intent systems, plus templates where intent *is* disclosed. Real-market forward evaluation is roadmap, not claim. |
| "Table 6 says AUROC ≈ 0.48; your method is random." | Binarised-alarm AUROC at a deliberately sparse operating point is near-chance *by construction*. Discrimination is measured on the continuous score. **Only an answer once the score-AUROC exists and survives the dyad guard and the metric audit.** |
| "Your advantage over the geometric baselines is not significant." | True at n ∈ {6,8,9}, and it must be said in the abstract. The fix is power, not rhetoric. |
| "Of course it's early, it fires on 91 % of non-events." | The matched-FAR frontier. This is the single highest-value missing experiment. |
| "Why Ollivier and not Forman, which is cheaper?" | The ORC-vs-AFR-3 head-to-head (E20). Report both. |
| "Isn't the agent graph just a proxy for the correlation graph?" | The same-event lead is the direct measurement of the gap; AA-MI controls "actions vs prices" separately from "geometry vs summary statistic". |
| "Your event definition is arbitrary." | θ_event = 0.5 on the substrate's own order parameter, fixed before any detector runs, reported with sensitivity. |
| "The theory is hand-waved." | Explicitly labelled a dominant-order scaling identity with a missing remainder bound, used to generate a falsifiable prediction we then test. |

---

# §6 · Performance — dimensions, comparators, SOTA

## 6.1 The measurement dimensions

Performance is not one number. An agent asked "how good is GeomHerd?" answers along these axes.

| # | Dimension | Statistic | Why it matters |
|---|---|---|---|
| **D1** | **Detection delay at matched FAR** (primary) | Kaplan–Meier censored time-to-alarm at common FAR budgets ∈ {0.05, 0.10, 0.20, 0.25}; median + CI | The only comparison that answers "is the lead real or just a looser threshold?" **This replaces "conditional median lead" as the primary statistic.** |
| **D2** | **Same-event lead vs price** | median(alarm_price − alarm_agent) on co-firing trajectories, with `cofire_bound` printed | The cleanest apples-to-apples statement of "upstream leads downstream"; within-trajectory, immune to cross-method calibration |
| **D3** | **Discrimination** | **score**-AUROC on the continuous max post-baseline CUSUM excursion, + bootstrap CI; AUPRC in the imbalanced regime | Threshold-free evidence that magnitude separates regimes |
| **D4** | **Detection profile** | precision / recall / **FAR per 1000 steps** at each *named* operating point | Honest cost of the lead. Per-trajectory "did it ever fire" is confounded by horizon length |
| **D5** | **Head-to-head advantage** | paired-bootstrap median difference + **exact sign-flip p** + Holm, with n_paired *and* its ceiling | Whether the lead beats alternatives, not merely that it is positive |
| **D6** | **Classical anchoring** | augmented-CCK γ̂₃ sign consistency; \|β₂\| shrinkage; LSV directional agreement | Connects to 25 years of herding econometrics |
| **D7** | **Generality / OOD** | Vicsek score-AUROC + per-η monotonicity + the capability statement | An axis no price-graph method can contest |
| **D8** | **Robustness** | design ablations; (k_σ,h_σ) calibration surface; T_w / w₀ / α / Δt sensitivity; N-scaling; ORC vs AFR-3; **degree-preserving rewiring null**; **identity-shuffle negative control** | Whether conclusions survive the construction choices *and* the density confound |
| **D9** | **Cost** | wall-clock and memory per trajectory across (substrate, N, transport backend) | Reviewers ask; decides deployability |
| **D10** | *(L4)* **Prediction of unrealised futures** | AUROC(h) against a counterfactual-branching label | Would upgrade "detection" to "prediction" |
| **D11** | *(L5)* **Real-event panel** | ≥ 2/3 held-out events lead at control FAR ≤ 0.10 | The reviewers' explicit ask |

## 6.2 The comparator slate

Eight comparators, implemented behind a registry and **run**, not merely cited.

| Key | Method | Family | Substrate | Role | Orientation |
|---|---|---|---|---|---|
| `csad_cck` | Chang–Cheng–Khorana CSAD | return dispersion | prices | the 25-year workhorse | **lower = alarm** |
| `lsv` | Lakonishok–Shleifer–Vishny | trading flow | actions | classical anchor, trading track | higher |
| `sandhu` | Forman-Ricci on correlation graph | geometric price-graph | prices | foundational geometric competitor | higher |
| `srinivasan` | ORC + neckpinch on correlation graph | geometric price-graph | prices | *closest* competitor: same curvature, downstream graph | higher |
| `lap_csad` | Laplacian-energy-augmented CSAD | spectral price-graph | prices | network-augmented classical | **lower = alarm** |
| `jiang` | ORC on reactive point processes | point-process geometric | events | geometry without agent identity | **lower = alarm** |
| `aa_mi` | action-agreement mutual information | information-theoretic | actions | **same-substrate control** — isolates "geometry" from "actions" | higher |
| `scheffer` | critical slowing down (variance **and** lag-1 AC, both required) | traditional EWS | stress signal | generic EWS control | higher |

`PRICE_GRAPH = (srinivasan, sandhu, lap_csad)` · `PAIRED = PRICE_GRAPH + (csad_cck)` ·
`PROFILE = PAIRED + (lsv, jiang, aa_mi, scheffer)`.

**[INVARIANT] Every orientation is declared and audited.** See M-9. A detector scored in the wrong
direction is not a weak baseline, it is a reversed one, and "we beat it" is unsafe to write until
the audit runs.

**Cite-and-position, do not run** (decided; changing this needs written justification): Neuro Ricci
Flow (no public code, price-manifold substrate), TDA/persistent-homology bubble EWS, LPPLS
(price-only, bubble-specific — optional appendix row), Samal 2021 (a curvature-notion study →
ablation axis), Sánchez García & Gherghe 2024 (the critique we answer).

**Academic-integrity flags.** The "Neuro Ricci Flow" venue is the IEEE Xplore flash-crash/contagion
paper, **not IEEE Access**. A "Chen 2026" algorithmic-herding/13F citation from earlier drafts
**could not be verified** — confirm it exists before it enters the manuscript.

## 6.3 What "SOTA" means here

There is **no established leaderboard** for forward-looking herding detection on agent substrates —
this paper proposes the benchmark as well as the method. So SOTA is four conditions, and the word
is earned only when all four hold:

1. **Beat every runnable comparator on D1** (detection delay at matched FAR), with paired CIs and
   multiplicity correction reported *whatever they say*.
2. **Match or beat on D3**, measured on the continuous score, after the dyad guard and the metric
   audit.
3. **Win outright on axes the baselines cannot contest** — D7 generality, D2 same-event lead,
   complementary coverage — stated as *capability* wins.
4. **Report every axis where we do not win.** A method honest about its non-significant rows is
   stronger at review than one that hides them.

### The win rubric

- **Quantitative.** **HUGE** = right direction · 95 % CI excludes null · Holm p < 0.05 where a
  paired test applies · magnitude ≥ the current headline · sign stable across the (k_σ,h_σ) sweep.
  **MILD** = right direction with a materially useful point estimate but CI includes null or
  p ≥ 0.05; sign stable in ≥ 4/5 sensitivity settings; **prose must frame it as directional /
  sample-limited, never as significant.** **NO WIN** = wrong direction, unstable sign, or not
  computable from the shared cache.
- **Capability.** HUGE = CI lower bound ≥ 0.90 with monotone per-η medians · MILD = point estimate
  > 0.80 · NO = ≤ 0.6 or inverted.
- **Robustness.** HUGE = every row regenerated and conclusions stable · MILD = regenerated with
  instabilities *disclosed* · NO = rows missing or contradicting.

**[INVARIANT] The rescoping rule.** A claim that cannot reach MILD after the improvement loop is
**not forced**. It is weakened, demoted to appendix/future work, or removed — logged with its
restated text. The canonical example: *"a positive point-estimate advantage over the geometric
price-graph baselines that is not significant after multiple-comparison correction at these sample
sizes"* is a shippable MILD statement; *"beats the geometric baselines"* is not.

## 6.4 Statistical protocol **[INVARIANT]**

These are commitments the manuscript makes in print.

1. Paired p-values are **exact sign-flip permutation tests** (exhaustive for n ≤ 20). Never a
   bootstrap-percentile substitute. **The p-floor 2⁻ⁿ is printed beside every row.**
2. **Holm–Bonferroni across the paired family**, reported on every row including appendix rows —
   not only on the rows that survive.
3. **AUROC on a continuous score**, never on a binarised alarm; with bootstrap CI; AUPRC alongside.
4. **Cluster bootstrap** for lead times — the unit of resampling is the seed, not the snapshot.
5. **Wilson intervals** for recall and FAR proportions.
6. **Newey–West HAC** in per-seed CCK regressions; **seed-clustered (Liang–Zeger)** pooled.
7. **Every proportion reports its denominator; every difference reports n_pairs *and* its ceiling.**
8. **No number is hand-typed into LaTeX.** A number ships with its emitter and provenance JSON in
   the same change.
9. **Every lead is reported in both snapshot and step units**, with the ratio asserted (M-10).
10. **Both leads, always** — conditional median *and* censored mean, beside recall and FAR (§1.6).

---

# §7 · Scope line

## 7.1 IN SCOPE — Paper 1

| Element | What Paper 1 does |
|---|---|
| Geometric herding measurement on the agent graph | κ̄⁺, β⁻, κ̄⁻ on the CWS action stream, full five-axis construction with ablations |
| Upstream-vs-downstream demonstration | same-event lead vs price-graph detectors; paired head-to-head at **matched FAR** |
| Discrimination | score-AUROC at named operating points, after the dyad guard and metric audit |
| The CSAD bridge | mean-field scaling identity + augmented-CCK γ₃ sign consistency |
| Out-of-domain transfer | Vicsek flocking, identical pipeline, no prices |
| Density control | degree-preserving rewiring null + identity-shuffle negative control |
| V_eff vocabulary contraction | fixed non-learned FSQ codebook; cross-correlation lead vs κ̄ |
| τ_sing | **[OWNER]** ship with an evaluation (L4) or demote to a described descriptor |
| Real-data template | qualitative only, explicitly framed as a template |

**Scope statement, one sentence:** *Paper 1 establishes the instrument and the evaluation protocol —
that agent-graph curvature, sign-decomposed and wrapped in a sequential detector, anticipates
herding events earlier than price-based detectors on simulated substrates at a matched false-alarm
budget, and anchors that quantity to the classical herding statistic.*

## 7.2 OUT OF SCOPE

Nothing below may be claimed, implied or figure-referenced in Paper 1.

| Element | Destination |
|---|---|
| Behavioural Complexity Frontier (K*, scaling law) | **Paper 2** — its own contribution, the largest standalone idea |
| Joint price+action tokenisation, trained Transformer at scale | Paper 3 |
| Curvature-aware GNN (GNRF / ARGNN / PIORF) | Paper 3 |
| PINN / mean-field Fokker–Planck, inverse-κ estimation | Paper 3 or a methods note |
| Curvature-aware MARL, ZSM reward shaping | **ZSM sibling paper** (shares the measurement layer) |
| Live/paper trading, P&L, Sharpe | Post-publication; never an academic claim without a backtest protocol |
| Real-market backtests over crisis episodes | Tier B (§ MODEL_GOALS) — the reviewers' top ask |
| LLM persona substrate at headline scale | Tier B; language in Paper 1 scoped to exactly this |
| AI-monoculture risk product | Future-work paragraph |

**[INVARIANT] The LLM-substrate language rule.** Unless and until LLM-substrate traces flow through
the identical pipeline and produce a reported result, every mention is unambiguously *motivating*
("the class of systems this instrument is designed for") and never *evidentiary* ("we evaluate on
LLM agents"). A reviewer asking "where are the LLM results?" is a foreseeable, avoidable rejection.

## 7.3 Scope discipline

1. A contribution belongs to Paper 1 only if it is **backed by code that runs and a number that
   regenerates**. Everything else is Future Work, one paragraph, no figures.
2. A figure may not appear unless its producing script is in the repository and its values carry
   provenance.
3. Extending scope *after* the numbers exist is far cheaper than shrinking it after a reviewer finds
   the gap. **Default to the narrower claim.**
4. Tier-B use cases are **additive evidence for the same instrument**, not new contributions
   requiring new theory. Keep the contribution count fixed.

---

# §8 · Global invariants

1. **One geometry pass, many detectors.** Geometry is computed once per (sweep_value, seed) and
   cached; every downstream number is a cheap functional of that cache. Never recompute geometry in
   an evaluator or a table builder.
2. **Cache invalidation by content hash.** ⚠️ **[MEASURED] the hash covers the config, not the
   signal list** — adding a signal does *not* invalidate stale traces. Delete or re-key the cache
   directory before any rebuild that adds a signal.
3. **Similarity-as-distance.** `d = w`, not `1−w`, not `−log w`. Reversing it inverts the herding
   signal. The only `1−w` anywhere is inside the curvature formula. Preserve the convention *and*
   the comment explaining it.
4. **The edge kernel is a disclosed scientific choice**, not an implementation detail. Its rationale
   survives every refactor and appears in the paper.
5. **Exact sign-flip permutation p-values, Holm-adjusted, with the p-floor printed.**
6. **Score-based AUROC, never binarised-alarm AUROC**, for any discrimination number.
7. **Prose numbers equal emitted macros.** No active `\providecommand` fallback in a compiled PDF.
8. **Deterministic replay.** `simulate()` derives its RNG from `sha256(master_seed | sweep_value |
   seed)` and touches no global state — so actions are **exactly reproducible without a cache**, and
   any diagnostic that needs actions should regenerate rather than force a rebuild.
9. **No placeholder may reach a result.** Every emitted macro has a provenance JSON.
10. **Honesty over hype.** Every hedge survives every edit. Non-significant is stated as
    non-significant. The rescoping rule exists so this never conflicts with "minimum win".
11. **Density is measured on the UNGUARDED graph.** It is the co-activity control; guarding it makes
    the curvature-vs-density comparison not like-for-like.
12. **`kappa_neg_mean` is negative-oriented.** More negative = deeper bridges. Never take an
    absolute value, or the sign decomposition loses the thing it decomposes.
13. **Do not tune a threshold to make a gate pass.** If the measured collision probability exceeds
    w₀, or a feasibility gate fails, that is a finding — report it.

---

# §9 · Assets

## 9.1 What exists

| Asset | Status |
|---|---|
| `geomherd/` core package (115 `.py` files) | ✅ present in the condensed dump |
| `refs.bib` — 44 real entries | ✅ present |
| `geomherd_ext/` audit layer — **28 smoke tests passing** | ⚠️ **only `wo0_gate.py` and `wo1_gate.py` supplied.** `adapter`, `detect`, `frontier`, `labels`, `metric_audit`, `onchain`, `orc`, `rewire_null`, `smoke` exist on the owner's machine and were **not uploaded** |
| `PATCH_trajectory.md` | ✅ present, **not applied** |
| Founding vision documents | ✅ present; expired as execution plans |

## 9.2 What is missing and blocks work

| Missing | Blocks |
|---|---|
| **Every `config.yaml`** (`experiments/*/config.yaml`) | Every gate command in the runbook names one. The condensed dump is `.py`-only by construction (`condense.py` globs `*.py`). **Nothing can run without these and none can be invented without fabricating science.** |
| **`geomherd_ext/` sources** (9 of 11 modules) | Shipping a "whole codebase" would clobber 28 passing tests with reconstructions |
| Manuscript `.tex` tree | Manuscript stages |
| `pyproject.toml`, `run.sh`, `configs/json/*`, `expected_results.json` | Reproducibility claims |
| Frozen cache / results panels | Every regeneration |
| POT installed | Exact-LP path is 5–20× slower without it |

**[OWNER] Upload before Task 3 Step 1:** the `experiments/*/config.yaml` files and the nine missing
`geomherd_ext/*.py` modules. Without them the only honest options are (a) ship additive files only,
or (b) ship reconstructions clearly marked as such for diffing. Both are worse than the ten seconds
it takes to zip them.

## 9.3 Code entry points that matter

| Path | Role | State |
|---|---|---|
| `geomherd/geometry/agent_graph.py` | graph construction; three kernels | ✅ (`coactive` untested — INT-5; counts inactivity as agreement — M-8) |
| `geomherd/geometry/ollivier_ricci.py` | κ_OR, exact LP + Sinkhorn, `d = w` | ✅ (metric defect M-6) |
| `geomherd/geometry/ricci_flow.py` | τ_sing | ⚠️ **[MEASURED] implemented, called by nothing** |
| `geomherd/pipelines/trajectory.py` | the only place geometry is computed | ⚠️ missing `kappa_neg_mean`, `dyad_edge_share`, `tau_sing` — see `PATCH_trajectory.md` |
| `geomherd/substrates/cws.py` | CWS; `action_mode="position"` | ✅ |
| `geomherd/substrates/realdata.py` | on-chain substrate | ⚠️ **unwired** (`>>> INTEGRATE`) |
| `reviewer_response.py` | matched-FAR, density control, censored delay, rewiring | ⚠️ **`load_cache` raises `NotImplementedError`** — Track A gated on ~30 lines |
| `patches/e12_metric_audit.py` | the M-6 audit | ⚠️ **cannot run against the cache** — reads `actions`, and `TraceRecord` has no such field |
| `patches/e17_gate.py` | real-data gate + feasibility calculator | ✅ use as the R1 gate |
| `experiments/E21_negative_control/run.py` | identity shuffle | ✅ implemented, **unrun** |
| `scripts/{build_cache,emit_paper_macros,run_gate,verify_paired_set}.py` | cache → macros → gate | ✅ (macro `\input` wiring gap) |

---

# §10 · Open decisions — escalate, never guess

| # | Decision | Recommendation |
|---|---|---|
| **D1** | OP_RECALL = (0.50, 2.0) or (0.50, 4.0)? And is the dataclass default (2.0, 4.0) — i.e. OP_PRECISION — being silently used? | Moot after the frontier lands: publish the frontier and *name points on it*. Until then pin (0.50, 2.0) and print it on every row. **Blocks G4/G5.** |
| **D2** | CUSUM baseline window W = 10, 20 or 35? | Pin **35** (matches `reviewer_response.py` and arXiv); disclose as sensitivity. **Blocks G4/G5.** |
| **D3** | β⁻ threshold τ_neg = −0.1 or −0.4? | Pin −0.1 (the sign-decomposition default); ablate −0.4. Blocks the β⁻ recalibration. |
| **D4** | Label definition: parameter (κ > κ_c) or realised event? | **Report both; lead with realised event.** The parameter label answers "was the system fragile"; the event label answers "did coordination happen". A detector must be scored against the second. |
| **D5** | Keep τ_sing as a contribution? | Only if it gets a positive result under the L4 test; else demote to a described descriptor. It is currently computed nowhere. |
| **D6** | Rename the statistic if the metric audit fails? | Yes — "Ollivier-type agreement-transport index"; keep the curvature literature as motivation. |
| **D7** | arXiv v2 timing vs the double-blind window | Post v2 built from the canonical cache; check venue arXiv policy before the deadline. |
| **D8** | Seeds per level 80 → 160? | Yes if compute allows — it tightens every CI at once, costs ~1 extra hour at 8 workers, and is the only legitimate fix for the paired-power problem. |
| **D9** | Router/MEV filtering policy on chain | **Pre-register** a filter (contract-vs-EOA, known-router list, tx-count cap) and report with **and** without. Never choose after seeing results. |
| **D10** | Which observable does the Scheffer comparator run on? | Implemented but not wired into the slate. |

---

## Closing note — the two facts that matter most

1. **The paper currently proves that one functional of the action stream crosses its threshold
   before another one does.** That is L2. It is real and it is defensible. It is not what the title
   promises.
2. **To claim what the title claims it needs three more things:** a **matched false-alarm**
   comparison, a prediction of an **unrealised future**, and the **same operator firing before a
   real event** on data where the agent layer is genuinely observable. All three are reachable, and
   the third one is sitting in a data pull.
