# GeomHerd — Research notes (EN)

A working document explaining the framing, design choices, and scope behind
the GeomHerd paper. Companion to `main.tex` and `TASKS.md`.

## 1. The problem

Herding in financial markets is a real and well-studied phenomenon.
Christie and Huang (1995) and Chang, Cheng, and Khorana (2000) gave the
field its standard estimators (CSSD, CSAD); a long empirical literature
documents herding episodes across markets, asset classes, and stress
regimes. Agent-based models from Lux–Marchesi onward reproduce the same
qualitative behavior from microfoundations.

Two operational gaps in this body of work motivate GeomHerd.

**Gap 1: dispersion is downstream.** Return-dispersion estimators measure
the consequence of clustering (returns moving together) rather than the
condition that produces it (the agent network being aligned). They are
noisy in the cross-section, biased ex post, and silent on which agent
sub-structure is driving the cluster.

**Gap 2: no structural localization.** Even when herding is detected,
existing measures do not point to the parts of the network most likely to
amplify the cluster into a cascade. There is no operational notion of
"which edge is about to break" inside a CSAD framework.

## 2. The proposal

GeomHerd is a measurement framework, not a forecasting algorithm. The
single design decision that distinguishes it from the prior literature is
where the geometry is computed:

> Build the geometry on the **agent interaction graph**, not on the
> asset returns graph.

The agent graph is causally upstream of returns. If the agent graph is
fragmented, no amount of price coordination is sustainable. If the agent
graph is tightly clustered with thin bridges, the structural conditions
for cascading herding already exist regardless of what prices look like.

On that graph we compute Ollivier–Ricci (OR) curvature, edge by edge.
The qualitative facts are clean:

- Edges interior to tightly aligned communities take κ_OR > 0.
- Edges bridging two communities take κ_OR < 0.
- Bottleneck edges that would produce over-squashing in a GNN take κ_OR ≪ 0.

The herding regime is therefore visible in the curvature distribution as a
characteristic bimodality: a positive intra-cluster mode plus a strongly
negative bridge mode. We confirmed this in calibrated ABMs (Experiment E2
in the paper): intra-cluster mean κ_OR ≈ +0.29; bridge mean κ_OR ≈ −0.88.

## 3. The actionable feature: pinch points and τ_sing

Curvature alone gives a measurement. To make the framework operational we
need to identify where stress is most likely to fail.

A **pinch point** is an edge with strongly negative curvature whose two
endpoints lie inside large positive-curvature components. In topological
language it is the thin neck connecting two thick lobes; in network
language it is the edge whose removal severs the largest amount of
intra-cluster coordination. These edges concentrate flow under stress and
are the structurally fragile parts of the cluster.

We track κ_p(t), the edge-min curvature over the pinch set. The
**singularity time τ_sing** is the first time κ_p crosses an adaptive
threshold κ\*. Operationally, τ_sing is the timestamp at which the
herding cluster has formed a fragile bridge to the rest of the network.
In the validation runs τ_sing leads volatility spikes by 8–24 model steps
in the trace shown; the multi-seed distribution is the M5/E6 deliverable.

## 4. Why this connects to standard tools

The geometry has to be reconcilable with the existing dispersion-based
toolkit, otherwise it is just a parallel construction.

Under O(n) mean-field assumptions and a linear price-impact model
(Assumptions 1 and 2 in Section IV) we derive

> CSAD_t = σ_ξ √(2/π) · (1 − κ̄_OR(t))^{1/2} + O(N^{−1/2}),

away from the critical point. The non-linear regression of
Chang–Cheng–Khorana then takes γ_2 < 0, recovering the canonical herding
sign. The relationship breaks down at criticality, where dispersion
diverges through critical fluctuations while κ̄_OR saturates; the two
regimes are distinguishable by the divergence rate.

Empirically (Experiment E4, Figure 3 panel e) the curvature signal leads
CSAD by approximately 20 model steps in cross-correlation. This is the
operational consequence of the fact that the agent graph moves first.

## 5. Compression: V_eff

For downstream use the full curvature field has too many entries. A
two-level vector quantization fits the natural hierarchy: edge-level
geometry → component-level geometry. The summary statistic
V_eff(t) = exp(−Σ p_k log p_k) over level-2 token frequencies collapses
near criticality, giving a low-frequency early-warning signal that
complements τ_sing.

## 6. Forecasting

The geometry is attached to a small transformer head as a side channel
via AdaLN-Zero conditioning. The side channel is zero-initialized so the
model recovers the pure return-volume baseline at step zero and only
spends capacity on geometry where it is informative.

This part is the smallest contribution in the paper. The framework's
value is the measurement, not the forecasting.

## 7. Validation

Eight numbered experiments, all on calibrated agent-based models with
known ground truth.

- E1 reproduces Chen 2013 stylized facts.
- E2 establishes curvature discrimination of herding vs fragmented
  regimes (effect size > 2).
- E3 exhibits V_eff collapse and critical-slowing in volatility
  autocorrelation across a near-critical sweep.
- E4 tests the CSAD–curvature bridge.
- E5 selects K_2 = 8 by BIC.
- E6 tests τ_sing as an early-warning index (in progress for the
  multi-seed distribution).
- E7 is a single-seed strategy proof of concept (overlay on
  warning/cascade state machine).
- E8 compares the overlay against LPPLS, volatility targeting, and
  raw-CSAD thresholds.

## 8. Honest scope

This is a framework paper. The strong claims are:

- κ̄_OR on the agent graph distinguishes herding regimes with large
  effect size (E2).
- Proposition 1 holds in the mean-field limit and is consistent with
  the empirical functional form in E4 panel a.
- Curvature leads CSAD by ≈ 20 steps in the validation models (E4
  panel e).

The paper is explicit about what the strong claims are not: E7 is a
single-seed proof of concept; the augmented Chang–Cheng–Khorana fit in
E4 panel c is illustrative, not the test of the proposition. Multi-seed
cross-asset replication (Task M5) is required before any tradeable claim.

## 9. What is genuinely new vs prior work

The OR curvature on financial networks is not new — Sandhu et al.
(2016) used it on equity-correlation graphs as a fragility indicator.
The novel parts here are:

1. **Agent graph, not asset graph.** This is the conceptual move.
2. **Pinch points and τ_sing.** A specific structural feature with a
   first-passage definition usable as an early-warning timestamp.
3. **CSAD bridge.** A direct analytical connection to the standard
   dispersion estimator.
4. **Hierarchical V_eff.** A scalar that captures geometric complexity
   loss near criticality.

The contribution sits at the intersection of econophysics, optimal
transport, and discrete differential geometry, with the agent graph as
the unifying object.

## 10. Open questions

- Best practical proxy for the agent graph in real markets. Candidates
  in priority order: 13F holdings overlap, broker-dealer order routing,
  insider-filing co-occurrence, on-chain co-activity (for crypto).
- Calibration of κ\* from a pre-stress window. Currently a percentile;
  a more principled choice would tie to the local autocorrelation
  scaling.
- Robustness of V_eff to graph-construction noise. Edge-weight
  perturbations should affect κ̄_OR more than V_eff because the latter
  pools by component.

## References

See `refs.bib` for the full list. Key entries: Christie–Huang 1995;
Chang–Cheng–Khorana 2000; Lux–Marchesi 1999; Cont–Bouchaud 2000;
Chen 2013; Cividino–Sornette; Ollivier 2009; Lin–Lu–Yau 2011;
Sandhu et al. 2016; Topping et al. 2022 (over-squashing);
Cuturi 2013 (Sinkhorn); van den Oord 2017, Razavi 2019 (VQ-VAE);
Peebles–Xie 2023 (AdaLN-Zero); Filimonov–Sornette 2013 (LPPLS);
Bailey–López de Prado 2014 (deflated Sharpe).
