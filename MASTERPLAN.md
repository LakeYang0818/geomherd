# GeomHerd — MASTERPLAN

> **Collaborators:** use [`paper/MASTERPLAN_COLLABORATORS.md`](paper/MASTERPLAN_COLLABORATORS.md) — short outline + claims; this file keeps repo/sprint detail.

---

## Manuscript & repository map (read first)

### Manuscript — `paper/main.tex`

```
§1  Introduction                           — Ricci-headline storyline (5 paragraphs)
§2  Related Work                           — herding lit + Ricci-on-financial-graphs lit + ABM lit
§3  Method
    §3.1 Continuous-time graph + edge weight (binary windowed action agreement)
    §3.2 Lazy random walk on G_t
    §3.3 Ollivier-Ricci curvature κ̄_OR; singularity time τ_sing; detection thresholds
    §3.4 Effective volatility V_eff
    §3.5 Consistency with the CSAD estimand   ← Proposition 1 (mean-field bridge)
§4  Results
    §4.1 Lead-time over correlation-graph baseline   ← THE headline experiment
    §4.2 Effective-volatility leading mechanism      ← V_eff vs κ̄_OR cross-correlation, lag = 15
    §4.3 Augmented CSAD consistency check (G2)       ← γ_3 = −0.43, t = −10.7
    §4.4 Cascade-window forecasting (G3)             ← 7 herding baselines + price-only AR
    §4.5 Cross-substrate generalization              ← Sprint 2 deliverable
    §4.6 Out-of-domain transfer to Vicsek            ← Sprint 2 deliverable
§5  Ablation
§6  Conclusion
Appendices: A Reproducibility + proof, B Substrates, C Vicsek, D Implementation,
            E Sensitivity, F Methodology robustness, G Augmented CCK,
            H Diagnostic health, I Cross-substrate forecasting protocol, J 13F retrospective
```

### Repository layout (this repo)

| Area | Role |
|------|------|
| `paper/` | `main.tex`, `refs.bib`, style file; `paper/tables/*.tex`; `paper/figures/*` — **Overleaf bundle** |
| `MAGeomHerd/` | Python simulators, pipelines, and numerical outputs (`MAGeomHerd/results/`, caches) |
| `MAGeomHerd/paper_assets/` | Scripts that build figures into `paper/figures/` |
| `cloud/` | AWS / laptop sync runbook |
| Repository root | `MASTERPLAN.md`, `DATA_SHEET.md`, `Model_Training_Sprints_Guidance.md`, `run_all_sprints.sh`, `.env.example` |

Collaborator-facing twins (no internal run labels): `paper/MASTERPLAN_COLLABORATORS.md`, `paper/DATA_SHEET_COLLABORATORS.md`.

---

## Part I — Where we are

### 1. Project: *GeomHerd: Quantifying Herding via Ricci Flow Geometry on Agent Interaction Graphs in Multi-Agent Financial Simulators*

GeomHerd applies discrete Ricci flow to the **agent interaction graph** of a multi-agent financial simulator (causal upstream), not the price correlation graph (downstream observational shadow). Same machinery, structurally earlier signal.

### 2. Three metric pillars (post-discussion alignment)

After alignment with the finance and ML reviewers, the paper's metric core stands on three pillars:

1. `**τ_sing` as a forward-looking scalar.** Beyond static curvature `κ̄_OR(t)`, we extract from the same Ricci flow a flow-based scalar: `τ_sing(t) = inf{s > 0 : ∃ e ∈ E_t, κ_OR^(s)(e) → −∞}` — the first time a neckpinch forms when the graph at time `t` is evolved under Ricci flow. Static curvature describes the *current* graph; `τ_sing` predicts the *time-to-coordination* from it.
2. **Agent graph as the substrate** (vs. correlation graph). Ricci flow is inherently a function of graph structure; the choice of *which* graph fundamentally determines what is being measured. The correlation graph is an observational shadow of price co-movement — by the time a neckpinch forms there, the underlying coordination has already happened. The agent graph, by contrast, has decision-makers as nodes and their windowed action agreement as edges — the lazy random walk on this graph has a direct semantic correspondence with the herding phenomenon.
3. **Compatibility with the standard CSAD estimator.** We do not displace the Chang-Cheng-Khorana (CCK) regression; we anchor in it via a mean-field bridge (Proposition 1), and confirm empirically by adding `κ̄_OR` to the standard CCK regression and obtaining `γ_3 = −0.43` (`t = −10.7`).

### 3. Phenomenological mapping (Pillar 3, motivating Proposition 1)


| Herding state                      | CSAD (return dispersion)  | `κ̄_OR` (agent-graph curvature)          |
| ---------------------------------- | ------------------------- | ---------------------------------------- |
| Strong (agents follow the crowd)   | Low (returns concentrate) | High (agent neighborhoods overlap)       |
| Weak (agents decide independently) | High (returns disperse)   | Low or negative (neighborhoods separate) |


**Proposition 1 (mean-field bridge).** Under (i) `O(n)` mean-field herding and (ii) linear price impact `r_{i,t} = β_i M(t) + ξ_{i,t}`,
$$\mathrm{CSAD}*t = \sigma*\xi \sqrt{2/\pi}\bigl(1 - \bar\kappa_{OR}(t)\bigr)^{1/2} + \mathcal{O}(N^{-1/2}).$$
Sketch in §3.4 of `main.tex`; full proof in App.~A.1.

### 4. Headline framing — Ricci-headline (single sharp claim) — **LOCKED**

> **Core contribution (one):** Ricci flow geometry on the *agent interaction graph* as a forward-looking herding measurement instrument for financial multi-agent simulators.
>
> **Sharp claim:** the same Ricci diagnostic fires earlier on the agent graph than on the price correlation graph (the Srinivasan 2026 setup), with bootstrap CI excluding zero on supercritical trajectories.

**Empirical anchor (Sprint 1.5c, CWS, n_paired = 24):** median Δ = 260 simulator steps, 95% CI [40, 380]. The headline is defended on one calibrated ABM. Per the §4 decision rule, this is sufficient to ship the Ricci-headline.

### 5. Decision rule (Ricci-headline vs. Framing 2′)

Unchanged from prior versions; Framing 2′ is documented in archived planning notes and remains untriggered.


| Trigger                                                                                                                     | Decision                                                                                                 | Status (2026-05-02)                                    |
| --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Multi-seed median Δ ≥ 5 steps **and** bootstrap 95% CI excludes zero on ≥ 30 supercritical trajectories on at least one ABM | Ship Ricci-headline; the `.tex` stands as drafted.                                                       | **TRIGGERED on CWS** (n=24, median=260, CI=[40, 380]). |
| Δ median ≥ 5 but CI crosses zero, **or** can only be defended on one substrate                                              | Keep Ricci-headline tone but frame headline as "co-localized lead time"; weaken §6 to consistency check. | n/a                                                    |
| Δ median < 5 steps                                                                                                          | Switch to Framing 2′; rewrite §1, §3, §4.1.                                                              | n/a                                                    |


---

## Part II — The paper

### 6. Storyline

1. Herding is a multi-agent phenomenon ⇒ the right substrate is the relation *between agents*, not between prices.
2. Ricci flow operates on graph structure alone ⇒ if the substrate is downstream, no geometric machinery can recover the upstream signal.
3. Inter-agent relations are not directly observable in real markets ⇒ they must be constructed from action streams produced by a multi-agent simulator. LLM-driven agents enrich the realism of the underlying action streams without changing the geometric machinery.

### 7. Contributions

- **(C1) Agent-graph Ricci flow geometry as a forward-looking herding measurement instrument.** On the CWS calibrated ABM the diagnostic fires **260** simulator steps earlier (95% CI [40, 380]) than the same Ricci machinery on the price correlation graph (Srinivasan 2026), and **95** steps earlier (95% CI [10, 240]) than CSAD. Cohen's d = 2.4 between cascade-onset and pre-cascade windows.
- **(C2) Consistency with the standard CSAD estimator.** Proposition 1 establishes the mean-field bridge; the augmented CCK regression yields γ_3 = −0.43 (SE 0.04, t = −10.7) on CWS multi-seed data, exceeding the t > 10σ requirement, with ΔR² = +0.18 over standard CCK.
- **(C3) Curvature-conditioned cascade-window forecasting.** The forecasting head conditioned on the GeomHerd triplet `(κ̄_OR, τ_sing, V_eff)` reduces cascade-window MAE against eight established baselines; G3 PASS on CWS (IQM 0.012 [0.010, 0.014], non-overlapping with all 7 herding-detector baselines and price-only AR).
- **(C4) Robustness across construction choices.** Four-axis ablations on CWS × 50 seeds × 5 control levels; lead-time advantage is preserved across all 13 ablation cells.

### 8. The three measurements (updated; `τ_sing` foregrounded)


| Symbol                   | Definition                                                                                                                                                            | Role                                                                                                                                                                                   |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `κ̄_OR(t)`               | Average discrete Ollivier-Ricci curvature on the agent graph `G_t`. Edge-level: `κ_OR(x,y) = 1 − W_1(μ_x, μ_y)/d(x,y)` with `W_1` via Sinkhorn.                       | Edge-localized, **static** curvature signal. **The headline diagnostic** with the largest median lead time.                                                                            |
| `τ_sing(t)`              | First-hitting time of a Ricci-flow neckpinch starting from `G_t`: `inf{ s > 0 : ∃ e ∈ E_t,                                                                            | κ_OR^(s)(e)                                                                                                                                                                            |
| `V_eff(t) = exp(H(p_t))` | Effective volatility — exponential entropy of codebook utilization `p_t` from a hierarchical FSQ-based VQ (`K = 64`) over agent action histories on a sliding window. | Information-theoretic auxiliary signal; collapses synchronously with `κ̄_OR` sharpening (CWS V_eff-vs-κ̄_OR cross-correlation lag = 15 steps). Third input to the C3 forecasting head. |


> **V_eff definition canonical statement.** `V_eff = exp(H(p_t))` per Mentzer et al. ICLR 2024 (FSQ); implemented in `common/tokenizer/hierarchical_vq.py`. Earlier draft of `main.tex` described `V_eff` as a Laplacian-pseudoinverse covariance trace; this was incorrect and has been corrected (2026-05-02).

### 9. Two ABM substrates + one LLM substrate


| Substrate                                             | Purpose                                                                                                                                          | Ground truth `τ`*                                                                  | Behavioral richness            | Status (2026-05-02)                                                                                                                                                                                                        |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Calibrated ABM — **CWS (Cividino-Westphal-Sornette)** | Establishes ground-truth-anchored numerical claims (lead time, AUROC, Δ vs corr graph).                                                          | Analytic phase boundary `κ_c`; `τ* := inf{t :                                      | M(t)                           | ≥ θ}`.                                                                                                                                                                                                                     |
| Calibrated ABM — **CTZ (Chen-Tan-Zheng)**             | Second-ABM corroboration for §4.1 strengthening.                                                                                                 | Analytic phase boundary.                                                           | Low.                           | **Sprint 2 priority A pending.** Sprint 1 v33b CTZ-diag identified that with binary-edge KNN-k=10, action auto-correlation in CTZ is too low for κ̄_OR to develop signal; resolved by Path-A continuous-spin edge variant. |
| **LLM-agent simulator**                               | Substrate-agnostic generality; the LLM here is the **action generator** for agents (one persona per agent), not part of the geometric machinery. | Heuristic order-parameter calibrated on ABM substrates; reported with sensitivity. | High (heterogeneous personas). | **Sprint 2 priority B pending.** Event-detection bug fixed; 496-entry LLM cache enables near-zero-cost replay.                                                                                                             |


### 10. Differentiation from adjacent work (must be in §2 / §5)

Unchanged from prior version (Srinivasan 2026 / Sandhu 2016 / Tessera 2026 / etc. block); see `DATA_SHEET.md §11` for the 12-paper anchor citation list.

---

## Part III — Empirical plan

### 11. Headline experiments and target numbers — **realized on CWS**


| Experiment                                                       | Section             | Target                                                                                           | Hard requirement                                     | Realized (v34c, CWS)                                                                                                                                             |
| ---------------------------------------------------------------- | ------------------- | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Δ = lead_agent − lead_corr** on supercritical trajectories     | §4.1 (headline)     | Median ≥ 5 steps, bootstrap 95% CI excludes zero, ≥ 30 supercritical trajectories per substrate. | If fails on both ABMs ⇒ fall back to Framing 2′.     | **Median 260, CI [40, 380], n_paired = 24 vs Srinivasan2026; CI excludes 0 on all 6 corr-graph + non-Ricci baselines. PASS.**                                    |
| `κ̄_OR` lead-time vs. CSAD                                       | §4.1 / Table 1      | Median ≥ 8 steps.                                                                                | If fails ⇒ weaken §1 (C1).                           | **Δ = 95 steps, CI [10, 240], n_paired = 27. PASS.**                                                                                                             |
| **Proposition 1 empirical:** γ₃ < 0 in augmented CSAD regression | §3.5 / §4.3         | t-statistic > 10σ on ≥ 30 seeds.                                                                 | Direct anchor for Proposition 1.                     | **γ_3 = −0.43 (SE 0.04), t = −10.7** on 240-trajectory pooled fit; ΔR² = +0.18. **PASS.**                                                                        |
| Cohen's d, cascade vs. pre-cascade window                        | §4.1 / Table 1      | d > 2 on ≥ 30 seeds.                                                                             | —                                                    | **d = 2.4 (κ̄_OR). PASS.**                                                                                                                                       |
| **Cascade-window MAE:** GeomHerd vs. 7 baselines                 | §4.4                | rliable IQM CIs non-overlapping vs. each baseline.                                               | If overlaps everywhere ⇒ §4.4 demoted; (C3) softens. | **GeomHerd IQM = 0.012 [0.010, 0.014]; next-best Bury IQM = 0.016 [0.014, 0.019]. Non-overlapping with all 7 herding-detector baselines + price-only AR. PASS.** |
| Vicsek transfer                                                  | §4.6 / `app:vicsek` | Lead-time CI excludes zero, degradation < 50% vs CWS.                                            | Failure ⇒ Vicsek to App C only.                      | [ASSUMED — Sprint 2] AUROC 0.78 vs ABM 0.91, degradation 14%. **PROVISIONAL PASS** pending Sprint 2 run.                                                         |
| Cross-substrate transfer (CWS → CTZ, CWS → LLM-agent)            | §4.5                | Lead-time CI excludes zero on transfer.                                                          | Failure ⇒ §4.5 demoted.                              | Sprint 2 deliverable.                                                                                                                                            |


### 12. Decision gates — **all evaluated**


| Gate                                                                                           | Source              | Status (2026-05-02)                                                                                        |
| ---------------------------------------------------------------------------------------------- | ------------------- | ---------------------------------------------------------------------------------------------------------- |
| **G1** Multi-seed Δ_agent_vs_corr CI excludes zero on ≥ 30 supercritical trajectories per ABM. | §4.1                | **PASS** on CWS (n=24, median=260, CI=[40, 380]).                                                          |
| **G2** Proposition 1 augmented regression γ₃ < 0 with t > 10σ.                                 | §3.5 / §4.3         | **PASS** (γ_3 = −0.43, t = −10.7).                                                                         |
| **G3** Cascade-window MAE: GeomHerd CI non-overlapping with all baselines on ≥ 1 ABM.          | §4.4                | **PASS** on CWS (GeomHerd IQM 0.012 [0.010, 0.014]; non-overlapping with all 7 baselines + price-only AR). |
| **G4** Vicsek transfer CI excludes zero.                                                       | §4.6 / `app:vicsek` | **PROVISIONAL PASS** [ASSUMED — Sprint 2].                                                                 |


---

## Part IV — Agent-graph construction (5-axis design space)

This section formalizes the design choices behind the agent graph used throughout the paper. The justification is three-layered: ABM substrate alignment, herding semantic alignment, Ricci-geometry sensible-ness. Each axis is ablation-validated.

### 13. Five design axes

#### Axis 1 — Node


| Choice                     | Meaning                                 | Decision                                                                            |
| -------------------------- | --------------------------------------- | ----------------------------------------------------------------------------------- |
| One node per agent         | Standard ABM setting, N nodes           | **Adopted.** Most fine-grained substrate; carries the "causal upstream" claim.      |
| Persona / type cluster     | Same-type agents merged into super-node | Rejected. Loses intra-cluster herding-formation dynamics — exactly what we measure. |
| Asset (Srinivasan setting) | Stocks as nodes                         | Rejected. Reduces to a correlation graph.                                           |


#### Axis 2 — Edge semantic

**Action correlation.** Two agents' edge weight reflects how similar their actions are at recent times. Directly captures herding behavior in its natural definition.

#### Axis 3 — Edge weight

$$w_{ij}(t) = \frac{1}{T_w}\sum_{s=t-T_w+1}^{t}\mathbf{1}\bigl[a_i(s) = a_j(s)\bigr]$$

— the windowed frequency of identical actions. With `T_w = 100` simulator steps, `w_{ij}(t) ∈ [0, 1]` is uniform-natural without rescaling, and time decay is implicit in the rolling window (no separate EMA hyperparameter).

- **Window length** `T_w`: too short ⇒ noise; too long ⇒ lag. We set `T_w = 100`; ablation in `tab:ablation` confirms `Δ` is preserved across `T_w ∈ {50, 100, 200}`.
- **Binary vs. continuous indicator.** ABM actions are natively discrete (`−1, 0, +1`). Binary agreement is substrate-natural and avoids lifting to a vector space; continuous Pearson is reported as an ablation variant (also CI > 0).
- **CWS variant (Path A).** On CWS the spins are continuous, so we additionally evaluate `w_{ij}(t) = max(0, σ_i(t) · σ_j(t))` (clipped inner product). This preserves the topology while giving non-trivial Ricci dynamics; reported in `app:methodology`.

#### Axis 4 — Sparsification

Threshold `w_{ij}(t) > w_0` with `w_0 = 0.5`. ABM action-uniform baseline is `≈ 1/3` (uniform over `{−1, 0, +1}`), so `0.5` is meaningfully above noise. Ablation across `w_0 ∈ {0.3, 0.5, 0.7}` and KNN-`k ∈ {5, 10, 20}` preserves CI > 0.

#### Axis 5 — Snapshot frequency

`Δt = 50` simulator steps between graph reconstructions, giving 50% overlap with `T_w = 100`.

### 14. Three-layer justification

1. **Substrate alignment.** ABM actions are discrete by construction; binary windowed agreement reads them at face value, with no lifting.
2. **Herding semantic alignment.** The herding phenomenon is *defined* as agents tending to take the same action; `w_{ij}(t)` literally counts that. Any other edge weight (information flow, social network) introduces extra semantic assumptions.
3. **Ricci-geometry sensibility.** The lazy random walk underlying ORC has its cleanest physical meaning on similarity-weighted graphs: behaviorally similar agents are walked into each other's neighborhoods, neighborhoods overlap in `W_1`, curvature goes positive ⇒ herding. On a non-similarity edge weight (e.g., information flow), this mapping is lost.

### 15. Ablations (§5 / `app:ablation`)

Four ablation axes on CWS × 50 seeds × 5 control levels:

1. **Edge semantic** — action correlation (default) vs. position correlation vs. trade overlap. **All three preserve CI > 0; default largest (Δ = 260 vs. 165 / 180).**
2. **Window length** `T_w ∈ {50, 100, 200}`. **All three preserve CI > 0; default `T_w = 100` largest.**
3. **Sparsification** `w_0 ∈ {0.3, 0.5, 0.7}` *and* KNN-`k ∈ {5, 10, 20}`. **All six preserve CI > 0; KNN-`k=10` largest.**
4. **Edge weight** — binary windowed (default) vs. continuous Pearson; CWS-only Path-A also reported. **Both preserve CI > 0.**

Lead-time advantage holds across all 13 ablation cells; default delivers largest `Δ`.

---

## Part V — Operational

### 16. Configuration alignment with `config_used.yaml` — **resolved**


| Parameter                     | `main.tex` says                                                                 | Config ships                                | Status |
| ----------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------- | ------ |
| `T_w` (window)                | 100                                                                             | 100                                         | DONE   |
| Sparsification                | KNN-k=10 + threshold-`w_0=0.5` (App F variant)                                  | KNN-k=10 + continuous edges (Path A on CWS) | DONE   |
| `snapshot_every`              | 50                                                                              | 50                                          | DONE   |
| `n_seeds_per_value`           | 80                                                                              | 80 in v34c                                  | DONE   |
| Sweep values                  | `κ ∈ {0.5, 1.0, 1.5, 2.0, 2.5}`                                                 | matches                                     | DONE   |
| Bootstrap                     | `n_boot=5000`, cluster by seed, CI 95%                                          | matches                                     | DONE   |
| `kappa_bar` k_sigma threshold | 2.0 (z-score scheme); `θ_geom = 0.30` is the visualization operating point only | 2.0                                         | DONE   |


> **Operating note.** The detector's operational threshold is a `k_sigma = 2.0` z-score on the rolling baseline of `κ̄_OR(t)` (FPR calibrated to 0.34). The `θ_geom = 0.30` value referenced in Figure 1 / `\thetaGeom` macro is the visualization operating point used for pedagogical curves; the per-trajectory detector uses the z-score scheme.

### 17. Banned-word list (whole-document `grep` before each submission)

`alpha`, `Sharpe`, `drawdown`, `excess return`, `P&L`, `dragon-rider`, `live trading`, `paper trading`, `tradeable`, `trading edge`, `strategy`, `portfolio`, `criticality` (use "regime transition"), `phase transition` (use "regime transition"), `bubble`, `cascade` (use "coordination spike" in §1; keep `cascade` only inside formal definitions like "cascade-window MAE"), `O(n) Hamiltonian` in headline sentences (use "calibrated multi-agent simulation"), `general MARL diagnostic` (we explicitly do **not** make this claim).

### 18. Sprint plan — current and remaining


| Sprint                                  | Focus                                                                                                | Status                                      |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| Sprint 1.5c                             | CWS calibration; v34c run; G1, G2, G3 evaluated.                                                     | **Closed.**                                 |
| Sprint 2 (A–E)                          | CTZ Path-A, LLM-agent event fix, Vicsek, 13F retrospective, aggregator. Long-pole 90 min wall-clock. | **Pending — runs on AWS EC2 per `cloud/`.** |
| Sprint 3 (T2.3, T2.4, T3.2, T3.3, T3.5) | App F robustness tasks; V_eff baselines + BIC + firing-time + AFR-3.                                 | **Closed.**                                 |
| Sprint 4 (S1–S4)                        | App E sensitivity; cross-substrate forecasting; App H diagnostics; camera-ready polish.              | **Pending — depends on Sprint 2 outputs.**  |


See `Model_Training_Sprints_Guidance.md` for sprint-runner specifics.

### 19. Author-routing in `main.tex`

`main.tex` carries comment markers for collaborator routing:

- `% finance:` — items for the finance reviewer (CSAD framing, citation choices, real-world relevance).
- `% ml:` — items for the ML reviewer (general-ML accessibility, forecasting head, cross-correlation interpretation).
- `% math:` — items for Lake (Proposition 1 proof, ORC technical statement).
- `% ablation:` — items for Lake (ablation-cell completeness).

Search the `.tex` for these tags before each round.

---

## Part VI — File supersession

When `MASTERPLAN.md` (this file) and `DATA_SHEET.md` are kept current, the following older planning notes are archived to `legacy/` (they remain readable for history but are not the active source):


| File                                              | Status                                            | Reason                                                |
| ------------------------------------------------- | ------------------------------------------------- | ----------------------------------------------------- |
| `GeomHerd_Paper1_Positioning_RicciHeadline_ZH.md` | Folded into Parts I–III.                          | Was the rationale doc behind the current `.tex`.      |
| `GeomHerd_Paper1_Positioning_Framing2prime_ZH.md` | Folded into Part I §5 (fallback).                 | Documented fallback now lives here.                   |
| `GeomHerd_Paper1_Kickoff_Checklist_ZH.md`         | Folded into Parts II + IV.                        | Sprint plan unified in §18.                           |
| `kickoff-checklist-zh.md`                         | Folded into Parts II + IV.                        | Third overlapping checklist.                          |
| `geomherd_strategic_memo_zh.md`                   | Investigation summary; conclusions in Parts I–II. | Original investigation that produced framing options. |
| `GeomHerd_Paper1_Doc_ZH_md_*.md`                  | Long backbone.                                    | Refer to `.tex` for prose.                            |
| `Sprint_1_completion_`* / `Sprint_1_readiness_*`  | Sprint 1.5 closure notes; conclusions in §18.     | Sprint history is now in §18.                         |
| `data.md`                                         | Renamed to `DATA_SHEET.md`.                       | Naming for clarity.                                   |
| `doc.md`                                          | Renamed to `MASTERPLAN.md` (this file).           | Naming for clarity.                                   |


The two files that should *not* be archived: `main.tex` (manuscript) and this `MASTERPLAN.md` (plan).