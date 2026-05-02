# GeomHerd_3Papers_Evolution.md

---

## 1. The split at a glance


|                                      | **P1 — Diagnostic Toolkit**                                                                                                                                                            | **P2 — Behavioral Complexity Frontier**                                                                                                                       | **P3 — Curvature-Conditioned Forecasting**                                                                                              |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| **Core claim**                       | Three structural / information-theoretic diagnostics on the **interaction graph** of a multi-agent simulator detect coordination earlier and more locally than output-side statistics. | The behavioral persona dimension `K` of a multi-agent simulator obeys a saturation scaling law `F(K) = F_max(1 − e^{−λK}) + ε(K)` with a kink at `K* ≈ 6–12`. | A geometric side-channel from the simulator's interaction graph improves token-level financial forecasting via AdaLN-Zero conditioning. |
| **NeurIPS positioning**              | *Diagnostic toolkit* paper for multi-agent simulators (precedent: Tessera 2025, ZSC-Eval, JaxMARL, BenchMARL, DEBATE).                                                                 | *Scaling-law* paper for behavioral simulation (precedent: Kaplan 2020 neural scaling laws, Henderson 2018 deep RL that matters).                              | *Foundation-model side-channel* paper for time-series forecasting (precedent: Kronos AAAI 2026, AdaLN-Zero, FSQ/BSQ).                   |
| **Object of study (ML-native)**      | Multi-agent simulators (MARL, LLM-agent, ABM).                                                                                                                                         | Multi-agent simulators *parameterized by* persona dimension.                                                                                                  | Multi-agent simulators viewed as a *data source* for a forecasting model.                                                               |
| **Tools brought from ML**            | Discrete Ricci curvature (Topping 2022, BORF 2023, PIORF 2025); VQ codebook utilization (FSQ 2024, BSQ 2025); change-point / EWS (Boettiger 2012, Bury 2021).                          | Scaling-law fitting; rliable bootstrap CIs (Agarwal 2021); ablation methodology.                                                                              | AdaLN-Zero (Peebles 2023); curvature-aware GNN architectures (GNRF, ARGNN); causal autoregressive transformer (Kronos).                 |
| **Headline figure**                  | D2 effect-size `                                                                                                                                                                       | d                                                                                                                                                             | > 2`; D5 lead` 8–24` simulator steps.                                                                                                   |
| **Object of validation**             | Three financial ABMs + one cross-domain simulator (Vicsek).                                                                                                                            | Same financial ABMs at varying `K`; six-index calibration.                                                                                                    | Real S&P 500 / Shanghai daily prices; Kronos baseline.                                                                                  |
| **What's deliberately out of scope** | Forecasting; persona-dimension calibration; trading.                                                                                                                                   | Geometry pipeline (only consumed, not introduced); forecasting.                                                                                               | Diagnostic theory; persona-dimension theory (both *imported* from P1, P2).                                                              |
| **Submission target**                | NeurIPS 2026 main track.                                                                                                                                                               | NeurIPS 2027 main track or ICML 2026.                                                                                                                         | Workshop or full submission depending on P1/P2 outcomes.                                                                                |


---

## 2. What each paper takes from the original document

### 2.1 P1 inherits


| Original section                               | Disposition in P1                                                                  |
| ---------------------------------------------- | ---------------------------------------------------------------------------------- |
| Acts I, II.1–II.5 (storyline.md)               | KEEP, but reframed as multi-agent-simulator diagnostic story.                      |
| Section III–V of `main.tex` (method)           | KEEP, retargeted to NeurIPS single-column.                                         |
| Section VII (experiments E1–E4, E6)            | KEEP.                                                                              |
| Section VII (E5 codebook BIC selection)        | KEEP.                                                                              |
| Section VII (E7, E8 strategy)                  | DROP (→ P3 if any).                                                                |
| Proposition 1 + proof sketch                   | KEEP, demoted from theorem-emphasis to "consistency check with prior measurement." |
| Figures 1, 2, 4 (curvature, validation, V_eff) | KEEP.                                                                              |
| Figure 3 (5-panel CSAD bridge)                 | KEEP (a)(b)(e); demote (c)(d) to supplementary.                                    |
| Figure 5 (pinch point)                         | KEEP, **must be multi-seed**.                                                      |
| Figures 6, 7 (strategy, end-to-end)            | DROP.                                                                              |
| Risk register (most rows)                      | KEEP.                                                                              |


### 2.2 P2 inherits


| Original section                                                     | Disposition in P2                         |
| -------------------------------------------------------------------- | ----------------------------------------- |
| Act III (storyline.md): BCF motivation, conjecture, Tier 1–5 catalog | CORE.                                     |
| Section VIII / Discussion subsection on Li et al. 2026               | CORE.                                     |
| Experiment E5 BCF sweep                                              | CORE.                                     |
| Risk row "BCF functional-form defensibility"                         | CORE.                                     |
| Application 5: AI monoculture                                        | KEEP as broader-impact section.           |
| Geometry pipeline, V_eff, τ_sing                                     | IMPORTED FROM P1 (cited, not re-derived). |


### 2.3 P3 inherits


| Original section                                                   | Disposition in P3                                                    |
| ------------------------------------------------------------------ | -------------------------------------------------------------------- |
| Act IV.1 (storyline.md): curvature-conditioned forecasting         | CORE.                                                                |
| Section V–VI of `main.tex`: tokenization + AdaLN-Zero side-channel | CORE.                                                                |
| Experiment E7, E8 reframed as "forecasting downstream task"        | CORE.                                                                |
| MARL / dragon-rider / strategy                                     | OPTIONAL — kept only if multi-seed cross-asset replication succeeds. |
| Geometry pipeline, V_eff, τ_sing                                   | IMPORTED FROM P1.                                                    |
| BCF-selected K*                                                    | IMPORTED FROM P2 (sets simulator's `K`).                             |


---

## 3. How the papers evolve — the dependency graph

```
                 ┌──────────────────────────────────────────┐
                 │        Original GeomHerd document         │
                 │    (5 input files, six contributions)     │
                 └──────────────────────────────────────────┘
                                     │
                ┌────────────────────┼────────────────────┐
                ▼                    ▼                    ▼
  ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐
  │  Paper 1 (P1)        │ │  Paper 2 (P2)        │ │  Paper 3 (P3)        │
  │  Diagnostic Toolkit  │ │  BCF Scaling         │ │  Forecasting         │
  │  (NeurIPS 2026)      │ │  (NeurIPS 2027)      │ │  (workshop/full)     │
  └──────────────────────┘ └──────────────────────┘ └──────────────────────┘
                ▲                    ▲                    ▲
                │                    │                    │
                │                    │ uses P1's          │ uses P1's
                │                    │ {κ̄_OR, V_eff,      │ {κ̄_OR, V_eff,
                │                    │  τ_sing}            │  τ_sing}
                │                    │ as fidelity        │ as side-channel
                │                    │ targets            │ inputs
                │                    │                    │
                │                    │                    │ uses P2's K* to
                │                    │                    │ pick simulator
                │                    │                    │ behavioral richness
                └────────────────────┴────────────────────┘
                  P1's diagnostic outputs are
                  the *measuring instruments* both
                  P2 and P3 require. P1 must come first.
```

**Key dependencies, stated as one-line claims:**

- **P1 → P2.** P2 cannot define "fidelity" without a measurable target. P1 contributes three: `κ̄_OR^{(sim)}`, `V_eff^{(sim)}`, `τ_sing^{(sim)}`. P2's coupling claim ("CSAD–curvature R² is maximized near K*") is *false* without P1's bridge proposition having been established.
- **P1 → P3.** P3's geometry side-channel `g_t = (κ̄_t, V_eff_t, κ_p_t)` is exactly P1's three diagnostics. P3 imports them and the AdaLN-Zero side-channel architecture is a transparent consumer of P1's outputs.
- **P2 → P3.** P3 must choose `K` for its simulator. Without P2 it is a hyperparameter; with P2 it is a principled choice (`K = K`*).

---

## 4. Order of submission and rationale


| Submission slot                      | Paper | Rationale                                                                                                                                                                    |
| ------------------------------------ | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **NeurIPS 2026 (May 2026 deadline)** | P1    | Strongest empirical results (`                                                                                                                                               |
| **ICML 2026 / NeurIPS 2027**         | P2    | Scaling-law machinery requires significant ABM compute (10 K values × 100 trials × 6 indices); not a 3-month sprint. Worth doing with full P1 toolkit in hand.               |
| **Workshop or full submission**      | P3    | Forecasting comparisons need careful baselines (Kronos, TimesFM, Chronos) and the cross-asset multi-seed replication called out as the "Task M5" item in the original draft. |


**Why P1 first, even though P3 is the most "applied":** the diagnostic toolkit is *what the other two papers measure with*. Submitting P3 first would put us in the position of saying "geometry helps forecasting" without having defined geometry rigorously, and reviewers would (rightly) push back. Submitting P2 first would force us to argue what "fidelity" means without having a measurement instrument. The diagnostic toolkit is the dependency neither of the others can hide.

---

## 5. Branding consistency across the three papers


|                             | Recurring asset                                                     | What stays the same                      | What changes per paper                                                        |
| --------------------------- | ------------------------------------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------------------- |
| **Title pattern**           | "Diagnosing / Calibrating / Forecasting … on the Interaction Graph" | The phrase *interaction graph*.          | Verb (Diagnosing / Calibrating / Forecasting).                                |
| **Glossary**                | `κ̄_OR`, `V_eff`, `τ_sing`, `K`, `K`*                               | All five symbols.                        | P1 introduces them; P2/P3 cite back to P1's definitions.                      |
| **Cross-domain experiment** | Vicsek model + financial ABMs                                       | Same simulator family used in all three. | P1 emphasizes generality; P2 emphasizes calibration; P3 ignores cross-domain. |
| **Shared figure**           | One "interaction-graph curvature" pedagogical figure                | Same color palette, same notation.       | P1: full version. P2: cited with one sentence. P3: imported as supplementary. |
| **Repository**              | `geom-herd/` monorepo                                               | Same Hydra config layout.                | Each paper releases a tag (`v1.0` for P1, `v2.0` for P2, `v3.0` for P3).      |


---

## 6. Risk-of-cannibalization map

A genuine risk with multi-paper splits is that reviewers of paper N see paper N+1's preprint and mark paper N as incremental. Mitigation:


| Pair                                                         | Risk                                                                                                               | Mitigation                                                                                                                                                                                                                                                        |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **P1 vs. P2**                                                | A reviewer of P1 might see the BCF / persona-dimension storyline as the "real" contribution and want it folded in. | P1 explicitly mentions BCF as future work and cites P2 as "in preparation"; P1's empirical claims (D1–D6) do not depend on `K = K`* — they hold across reasonable persona configurations.                                                                         |
| **P1 vs. P3**                                                | A reviewer of P1 might want to see a forecasting result.                                                           | P1's discussion contains one paragraph saying "downstream forecasting is a separate paper because it requires careful TSFM-baseline comparisons; we do not claim the diagnostic produces tradeable signals." This is honest and correct.                          |
| **P2 vs. P3**                                                | If P3 is submitted before P2, P3 has to choose `K` arbitrarily.                                                    | Submit in order P1 → P2 → P3, OR submit P2 and P3 simultaneously to different venues.                                                                                                                                                                             |
| **P1 vs. existing curvature work (Sandhu 2016, Masum 2026)** | "Isn't this just curvature on a different graph?"                                                                  | P1's distinguishing moves are (i) the *agent* graph (causally upstream), (ii) the *pinch-point* feature (not just mean curvature), (iii) the *codebook-collapse* connection, (iv) the *cross-domain* generality experiment. None of these are in Sandhu or Masum. |


---

## 7. The "minimum publishable" version of each paper

If timeline pressure forces a smaller scope, here is what each paper still has to contain to be defensible:

**P1 minimum:**

1. The three diagnostics defined unambiguously on the agent graph.
2. D2 (curvature discrimination) at `|d| > 2` with bootstrap CIs across ≥30 seeds.
3. D5 (pinch-point lead time) with multi-seed distribution.
4. A brief consistency check with the standard output-side estimator (Proposition 1, sketch only).
5. One cross-domain demonstration (Vicsek minimal experiment, ≤1 GPU-hour budget).
6. Honest scope statement.

**P2 minimum:**

1. The BCF definition and scaling-law conjecture.
2. F(K) curve at K ∈ {2, 4, 6, 8, 12, 16, 32} with ≥30 trials per K.
3. K* identification with bootstrap CI.
4. Top-3 dimension-importance ablation.
5. P1's diagnostics imported as fidelity targets.

**P3 minimum:**

1. Curvature-conditioned forecasting head described.
2. Comparison vs. exactly two strong baselines (Kronos + price-only autoregressive) on at least two assets.
3. Honest single-asset proof-of-concept reframed as such (no P&L claims).
4. P1's diagnostics imported; P2's K* used to set simulator richness.

---

## 8. Decision points and open questions per paper


|                          | P1                                                                      | P2                                                                                                                                           | P3                                                                                                                              |
| ------------------------ | ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **Open question**        | Should we include or omit the augmented CCK regression panel?           | Is exponential-saturation the right family vs. power-law?                                                                                    | Should the side-channel be on agent graph or on a derived stock-graph proxy?                                                    |
| **Recommended decision** | Move to supplementary; main text uses Proposition 1 panel (a) directly. | Report all three families; choose the one with lowest BIC; document both.                                                                    | Agent graph, with one-paragraph note that stock-graph proxy is the natural extension to real markets without agent-data access. |
| **Earliest go/no-go**    | After D5 multi-seed has run. If τ_sing lead-time CI excludes 0 → go.    | After K = 8 seed ≥ 30 fits. If F(K) shows no kink → reframe as "monotonic improvement, no kink"; still publishable but as a different paper. | After single-asset baseline beats Kronos on RankIC by a clear margin. If not → workshop only.                                   |


---

## 9. Companion files

- `Original_GeomHerd_Pool.md` / `Original_GeomHerd_Pool_ZH.md` — full source pool.
- `GeomHerd_Paper1_Doc.md` / `GeomHerd_Paper1_Doc_ZH.md` — long backbone document for P1.
- LaTeX manuscript skeleton — produced once P1's section-level outline is locked.

For P2 and P3, similar Doc and skeleton files will be produced on the same template once P1 is in submission.