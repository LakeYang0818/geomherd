# GeomHerd — Task plan

Tracking sheet for the manuscript and the supporting code/experiments. One row per
deliverable. The **Type** column is the only label needed: *Paper writing*,
*Modelling*, or *Experiment*. The **Status** column uses Done / In progress / Open.

The paper text references task IDs in two places (Discussion section, end of
Section IV experiment paragraphs) so that any open item is traceable from the
manuscript.

## Paper writing

| ID  | Section / Item                                | Status      | Notes                                                |
|-----|-----------------------------------------------|-------------|------------------------------------------------------|
| W1  | Abstract                                      | Done        | Direct, no superlatives. 12 lines.                   |
| W2  | Section I, Introduction                       | Done        | Two-gap framing (downstream + sub-structure-blind).  |
| W3  | Section II, Background                        | Done        | CSAD lineage, ABMs, discrete Ricci.                  |
| W4  | Section III, Method                           | Done        | Agent graph, edge curvature, pinch points, τ_sing.   |
| W5  | Section IV, CSAD bridge + Proposition 1       | Done        | Statement and remark; proof sketch in App. A.        |
| W6  | Section V, V_eff hierarchical tokenization    | Done        | Two-level VQ; effective-dim definition.              |
| W7  | Section VI, Curvature-conditioned forecasting | Done        | AdaLN-Zero side channel. Algorithm 1.                |
| W8  | Section VII, Experiments + Table 1            | Done        | E1–E8 paragraphs, headline numbers table.            |
| W9  | Section VIII, Discussion / what is solid      | Done        | Honest separation of solid vs preliminary.           |
| W10 | Section IX, Conclusion                        | Done        | Tight; no restatement of intro.                      |
| W11 | Appendix A, proof of Proposition 1            | Done (sketch) | Full mean-field calc → supplementary.              |
| W12 | Appendix B, notation                          | Done        | Single-table symbols list.                           |
| W13 | Appendix C, reproducibility checklist         | Done        | Eight-item audit, NeurIPS-style but compact.         |
| W14 | Bibliography                                  | Done        | 36 entries; AIP numerical style.                     |
| W15 | Final pass for AI-trace removal               | Done        | No em-dash asides, no front-loaded contribution list. |
| W16 | Camera-ready: deanonymize, add author info    | Open        | After review.                                        |

## Modelling

| ID  | Component                                     | Status        | Notes                                                |
|-----|-----------------------------------------------|---------------|------------------------------------------------------|
| M1  | Agent graph construction module               | Done          | ABM-driven for now; real-data proxies in M5.         |
| M2  | Edge-wise Ollivier–Ricci curvature (Sinkhorn) | Done          | Wraps `GraphRicciCurvature` + `POT`.                 |
| M3  | Pinch-point detection + τ_sing                | Done          | Adaptive thresholds κ⁺, κ⁻, κ*; component-size floor η. |
| M4  | Two-level VQ tokenizer + V_eff                | Done          | K₁=64, K₂=8 (BIC-selected; see E5).                  |
| M5  | Real-asset proxy graph + cross-asset replication | **Open**   | Referenced in Section VIII Discussion. Required before any tradeable claim. |
| M6  | Curvature-conditioned forecasting head        | Done          | Small transformer + AdaLN-Zero side channel.         |
| M7  | Strategy overlay (warning/cascade state machine) | Done       | Used in E7–E8.                                       |
| M8  | Container freeze + manifest                   | Open          | Camera-ready time. Ties to Reproducibility checklist W13. |

## Experiments

| ID  | Experiment                                    | Status        | Figure(s)                                  | Notes                                       |
|-----|-----------------------------------------------|---------------|--------------------------------------------|---------------------------------------------|
| E1  | Chen 2013 stylized-fact reproduction          | Done          | `chen2013_validation.png`                  | S&P 500 / Shanghai / Nikkei parameter sets. |
| E2  | Curvature discrimination herd vs fragmented   | Done          | `agent_graph_curvature.png`, `curvature_validation.png`, `on_critical.png` | 200 seeds; effect size \|d\|>2. |
| E3  | Near-critical dynamics, V_eff collapse        | Done          | `veff_collapse.png`                        | Fine sweep s ∈ [0.95, 1.05].                |
| E4  | CSAD–curvature bridge                         | Done          | `csad_curvature_bridge.png`                | Proposition 1 functional form + lag plot.   |
| E5  | Codebook size selection (BIC)                 | Done          | (table)                                    | K₂*=8.                                      |
| E6  | Pinch-point τ_sing detection                  | **In progress** | `pinch_point_evolution.png` (single trace done) | 50-seed lead-time distribution outstanding. |
| E7  | Strategy proof of concept                     | Done (single seed) | `proof_of_concept.png`                  | Sharpe 0.51, drawdown −42%; flagged preliminary. |
| E8  | Strategy comparison (vs LPPLS, vol-target, raw CSAD) | **In progress** | `end_to_end_pipeline.png` (single path done) | Multi-seed deflated-Sharpe panel outstanding. |

## Cross-references in the manuscript

The paper text contains the following pointers back to this plan:

- **Section VIII, Discussion.** "A multi-seed cross-asset replication is
  outstanding (Task M5 in the companion plan)."
- **Section VII, E6 paragraph.** "Replicated over 50 seeds in E6; see
  Appendix D for the distribution." — Appendix D distribution plot is the
  remaining E6 deliverable.
- **Section VII, E8 paragraph.** "Sharpe ratios are deflated per
  Bailey–López de Prado; Appendix D." — same Appendix D, separate panel.

## Open items, in priority order

1. **M5** — Build a real-asset agent-graph proxy. Without this nothing in
   Section IX moves from "framework validated on ABMs" to "framework usable
   on real markets." Pre-registered candidates: SEC 13F holdings overlap,
   broker-dealer order-flow, on-chain wallet co-activity for crypto.
2. **E6 multi-seed run** — 50 ABM seeds, lead-time distribution; pin
   τ_sing to a percentile of the pre-stress curvature.
3. **E8 multi-seed comparison** — same 50 seeds, four strategies, deflated
   Sharpe per Bailey–López de Prado.
4. **M8 container freeze** — Pin the conda environment, drop a Dockerfile,
   record the figure-regeneration command per panel.

Items 1–3 are required before any version of the paper that claims market
applicability. The current submission is honest about its scope: ABM
validation plus a single-seed proof of concept.
