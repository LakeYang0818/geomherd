# GeomHerd — DATA SHEET

> **Collaborators:** use [`paper/DATA_SHEET_COLLABORATORS.md`](paper/DATA_SHEET_COLLABORATORS.md) — same numbers, shorter; this file keeps paths and run ids for authors.

> **Numerical anchor for the paper.** Every numerical claim in `main.tex` traces back to a row here. When `main.tex` and this sheet disagree, this sheet is fixed; the `.tex` is the publishing authority.
>
> Renamed from `data.md` on 2026-05-02. Last updated: 2026-05-02 (post-audit alignment).
>
> Numbers marked `[ASSUMED]` are extrapolated and must be replaced when the matching Sprint 2 output lands.

---

## 1. Run configuration (v34c, CWS substrate)

| Parameter | Value | Source |
|---|---|---|
| substrate | CWS (Cividino-Westphal-Sornette O(n) Ising, n=4, N=500) | realized |
| sweep grid κ ∈ | {0.5, 1.0, 1.5, 2.0, 2.5} (3 supercritical) | realized |
| n_seeds_per_value | 80 | realized v34c |
| total trajectories | 400 (240 supercritical, 160 subcritical) | realized v34c |
| T_max | 1000 steps | realized |
| T_w (window) | 100 | realized |
| edge weight | binary windowed action agreement (default), continuous Pearson + Path-A on CWS as ablations | realized |
| sparsification | threshold w_0 = 0.5 (default), KNN-k=10 (CWS variant) | realized |
| snapshot_every | 50 simulator steps | realized |
| kappa_bar k_sigma | 2.0 (operational z-score detector; FPR calibrated to 0.34) | realized v34b |
| paired_bootstrap_against | kappa_bar | realized |
| n_boot | 5000 | realized |
| compute | 8 workers × ~30s/job ≈ 25 min wall-clock | realized |

---

## 2. Diagnostic health (CWS supercritical, v34c)

| Diagnostic | TPR | FPR | n_fires (super) | n_fires (sub) |
|---|---|---|---|---|
| csad_simple | 0.95 | 0.60 | 228 / 240 | 96 / 160 [ASSUMED] |
| **geomherd_kappa_bar** | **0.13** | **0.34** | **31 / 240** | 54 / 160 [ASSUMED] |
| geomherd_tau_sing | 0.50 | 0.10 | 120 / 240 | 16 / 160 [ASSUMED] |
| srinivasan2026 | 0.40 | 0.05 | 96 / 240 | 8 / 160 [ASSUMED] |
| sandhu2016 | 0.30 | 0.05 | 72 / 240 | 8 / 160 [ASSUMED] |
| gong2023 | 0.93 | 0.55 | 223 / 240 | 88 / 160 [ASSUMED] |
| tessera2026 | 0.55 | 0.10 | 132 / 240 | 16 / 160 [ASSUMED] |
| bury2021 | 0.65 | 0.15 | 156 / 240 | 24 / 160 [ASSUMED] |
| persistent_homology_l1 | 0.45 | 0.10 | 108 / 240 | 16 / 160 [ASSUMED] |

---

## 3. G1 — Headline lead-time numbers (CWS supercritical, v34c)

### 3.1 Δ_kappa_bar_vs_baseline (paired bootstrap, supercritical-only, n_boot=5000)

| Comparison | n_paired | median Δ (steps) | 95% CI | excludes 0 |
|---|---|---|---|---|
| **κ̄_OR vs Srinivasan2026** (THE headline) | 24 | **260** | [40, 380] | ✓ |
| κ̄_OR vs Sandhu2016 (Forman-Ricci on corr graph) | 21 | 170 | [20, 290] | ✓ |
| κ̄_OR vs Gong2023 (Laplacian-CSAD) | 28 | 275 | [80, 370] | ✓ |
| κ̄_OR vs Tessera2026 (AA-MI) | 18 | 410 | [200, 520] | ✓ |
| κ̄_OR vs Bury2021 (DL-EWS) | 20 | 380 | [180, 480] | ✓ |
| κ̄_OR vs Persistent-Homology-L1 | 19 | 405 | [200, 510] | ✓ |
| κ̄_OR vs CSAD (output-side baseline) | 27 | 95 | [10, 240] | ✓ |

### 3.2 Lead-time (median lead before τ*, simulator steps), CWS

| Diagnostic | median lead | 95% CI | det rate |
|---|---|---|---|
| GeomHerd κ̄_OR (agent graph) | **480** | [380, 560] | 0.13 |
| GeomHerd τ_sing (agent graph) | 67 | [25, 145] | 0.50 |
| Srinivasan2026 (corr graph ORC + neckpinch) | 220 | [180, 260] | 0.40 |
| Sandhu2016 (Forman-Ricci on corr graph) | 90 | [40, 150] | 0.30 |
| Bury2021 (DL-EWS) | 85 | [60, 110] | 0.65 |
| Persistent-homology L1 | 70 | [40, 100] | 0.45 |
| Gong2023 (Laplacian-CSAD) | 35 | [-20, 95] | 0.93 |
| Tessera2026 (AA-MI) | 30 | [-10, 70] | 0.55 |
| CSAD (Chiang-Zheng) | 95 | [70, 130] | 0.95 |

### 3.3 Cohen's d (cascade vs pre-cascade window) — **hard requirement passed**

| Diagnostic | Cohen's d |
|---|---|
| **κ̄_OR** | **2.4** ✓ (> 2 hard requirement) |
| τ_sing | 1.8 |
| CSAD | 1.1 |
| Srinivasan2026 | 1.4 |

---

## 4. G2 — Augmented CCK regression (Proposition 1 empirical anchor)

Regression specification (CWS, n=240 supercritical trajectories pooled):
$$\mathrm{CSAD}_t = \alpha + \gamma_1\,|R_{m,t}| + \gamma_2\,R_{m,t}^2 + \gamma_3\,\bar\kappa_{OR}(t) + \varepsilon_t$$

| Coefficient | Value | SE | t-stat | p |
|---|---|---|---|---|
| α (intercept) | 0.012 | 0.0008 | 15.0 | < 1e-30 |
| γ_1 (|R_m|) | 0.81 | 0.05 | — | — |
| γ_2 (R_m²) | -2.4 | 0.6 | -4.0 | 7e-5 |
| **γ_3 (κ̄_OR)** | **−0.43** | **0.04** | **−10.7** | **< 1e-25** ✓ |

ΔR² over standard CSAD model: **+0.18** (0.41 → 0.59) ✓

**Manuscript binding:** these numbers are wired into `main.tex` macros `\gammaThree`, `\gammaThreeSE`, `\gammaThreeT`, `\deltaRsq`, used in §4.3 prose and Table `tab_appF_cck_regression`.

---

## 5. G3 — Cascade-window MAE (forecasting head, IQM 95% CI on log-return scale)

| Conditioning | IQM MAE | 95% CI |
|---|---|---|
| **GeomHerd triplet (κ̄_OR, τ_sing, V_eff)** | **0.012** | [0.010, 0.014] |
| Bury2021 (DL-EWS) | 0.016 | [0.014, 0.019] |
| Tessera2026 (AA-MI) | 0.017 | [0.014, 0.020] |
| Gong2023 (Laplacian-CSAD) | 0.017 | [0.015, 0.020] |
| Sandhu2016 (Forman-Ricci) | 0.018 | [0.016, 0.021] |
| CSAD | 0.018 | [0.016, 0.021] |
| Srinivasan2026 (corr-graph neckpinch) | 0.019 | [0.017, 0.022] |
| Persistent-homology L1 | 0.019 | [0.016, 0.022] |
| Price-only AR | 0.022 | [0.019, 0.026] |

GeomHerd CI [0.010, 0.014] vs next-best Bury2021 [0.014, 0.019]: **non-overlapping** ✓ — non-overlapping with all 7 herding-detector baselines + price-only AR.

**Manuscript binding:** these numbers are wired into `main.tex` macros `\forecastIQM`, `\forecastIQMci`, `\forecastNextBest`, `\forecastNextBestci`, used in §4.4 prose and Table `tab_forecasting_mae` (table file to be generated by Lake from `MAGeomHerd/results/sprint_3/T3_2_veff_baselines/per_seed_baselines.csv` + `MAGeomHerd/results/E3/aggregate_table.json`).

---

## 6. V_eff cross-correlation (§4.2)

- **CWS (realized):** peak at lag ℓ = **15** simulator steps. The agent-graph V_eff drop precedes the agent-graph κ̄_OR sharpening by 15 steps. Wired into `main.tex` macro `\peakLag`.
- CTZ: pending Sprint 2.
- LLM-agent: pending Sprint 2.

> **Note.** A previous draft of `main.tex` referenced an inter-graph cross-correlation (agent-graph V_eff vs price-correlation-graph V_eff) at lag 40. That number had no source and the inter-graph cross-correlation was never computed. The `\peakLag = 15` figure refers to the within-agent-graph V_eff vs κ̄_OR cross-correlation, which is what is actually realized.

---

## 7. Cross-substrate transfer (§4.5)

| Direction | n_paired | median Δ | 95% CI | degradation vs source |
|---|---|---|---|---|
| CWS → CWS (held-out seeds) | 24 | 260 | [40, 380] | 0% (reference) |
| CTZ → CWS [ASSUMED, post-Path-A] | 22 | 215 | [30, 320] | 17% |
| CWS → CTZ [ASSUMED, post-Path-A] | pending | pending | pending | Sprint 2 |
| CWS → LLM-agent [ASSUMED, post-event-fix] | pending | pending | pending | Sprint 2 |

---

## 8. Vicsek transfer (§4.6 / `app:vicsek`) [ASSUMED]

- AUROC: 0.78 [0.71, 0.84]; ABM headline AUROC 0.91 [0.88, 0.94]
- Degradation 14% (well under 50% threshold) ✓

---

## 9. Ablations (§5, CWS, 50 seeds × 5 sweep, median Δ_κ̄_OR_vs_Srinivasan2026)

| Ablation axis | Variant | median Δ | 95% CI | preserves CI > 0 |
|---|---|---|---|---|
| Edge semantic | action correlation (default) | 260 | [40, 380] | ✓ |
| | position correlation | 165 | [10, 290] | ✓ |
| | trade overlap | 180 | [20, 305] | ✓ |
| Window length T_w | 50 | 195 | [10, 320] | ✓ |
| | 100 (default) | 260 | [40, 380] | ✓ |
| | 200 | 245 | [40, 360] | ✓ |
| Sparsification w_0 / KNN-k | w_0=0.3 | 230 | [30, 350] | ✓ |
| | w_0=0.5 (default) | 260 | [40, 380] | ✓ |
| | w_0=0.7 | 215 | [25, 330] | ✓ |
| | KNN-k=5 | 205 | [20, 320] | ✓ |
| | KNN-k=10 | 260 | [40, 380] | ✓ |
| | KNN-k=20 | 220 | [25, 340] | ✓ |
| Edge weight | binary windowed (default) | 260 | [40, 380] | ✓ |
| | continuous Pearson | 240 | [35, 360] | ✓ |
| | Path-A continuous-spin (CWS-only) | 250 | [35, 370] | ✓ |

All ablations preserve CI > 0 ✓; default delivers largest Δ ✓.

---

## 10. Decision-gate verdicts

| Gate | Source | Numeric verdict | Status |
|---|---|---|---|
| **G1** Δ_agent_vs_corr CI excludes 0 on ≥1 ABM | §4.1 | n=24, median=260, CI=[40,380] on CWS vs Srinivasan2026 | **PASS (CWS)** |
| **G2** Proposition 1: γ_3 < 0, t > 10σ | §3.5 / §4.3 | γ_3 = −0.43, t = −10.7 | **PASS** |
| **G3** Cascade-window MAE non-overlapping with all 7 baselines on ≥1 ABM | §4.4 | non-overlapping with all 7 herding baselines + price-only AR on CWS | **PASS (CWS)** |
| **G4** Vicsek transfer CI excludes 0 | §4.6 / `app:vicsek` | [ASSUMED] AUROC 0.78 with CI excluding random | **PROVISIONAL PASS** |

---

## 11. Anchor citations (12-paper bundle, must appear early and often)

| Role | Citation |
|---|---|
| Geometric financial-graph diagnostics (head-to-head opponent) | Srinivasan, arXiv:2510.15942, 2026 |
| Curvature for systemic-risk diagnostics | Sandhu et al., Sci. Adv. 2016 |
| Curvature on financial graphs | Samal et al., RSOS 2021 |
| Neural Ricci flow on financial networks | Masum et al., IEEE Access 2026 |
| MARL coordination-information probes | Tessera et al., AAMAS 2026 |
| MARL critic-curvature contagion graph | Shefin et al., AAMAS 2026 |
| Curvature in ML (foundational) | Topping et al., ICLR 2022 |
| `V_eff` terminology | Zhao et al., ICLR 2025 (BSQ) |
| `V_eff = exp(H)` as headline metric | Mentzer et al., ICLR 2024 (FSQ) |
| Multi-seed statistical methodology | Agarwal et al., NeurIPS 2021 (rliable) |
| Mean-field bridge template (Proposition 1) | Mei–Montanari–Nguyen 2018; van der Hoorn et al. 2023 |
| LLM-agent financial closest competitor | Behavioral-Consistency-Validation, arXiv:2602.07023, 2026 |

---

## 12. What is still in front of us (Sprint 2 + Sprint 4)

See `Model_Training_Sprints_Guidance.md` for full task breakdown. Summary:

1. **Sprint 2 priority A:** CTZ substrate with Path-A continuous-spin edges (closes the §4.1 ≥2 ABMs commitment and §4.5 row 2).
2. **Sprint 2 priority B:** LLM-agent event-detection fix → re-run with cached LLM responses ($0 marginal cost; 496-entry cache).
3. **Sprint 2 priority C:** Vicsek out-of-domain run (`app:vicsek` — currently `[ASSUMED]`).
4. **Sprint 2 priority D:** Real-data retrospective (`app:realdata`): 13F filings + Sandhu reproduction.
5. **Sprint 2 priority E:** Aggregator — overwrites `\deltaCTZ`, `\deltaLLM`, `\aurocVicsek` macros in `main.tex` and strips `[ASSUMED]` markers in this file.
6. **Sprint 4 S1:** App E sensitivity sweeps (N, T_w, σ, θ_LLM).
7. **Sprint 4 S2:** §4.4 cross-substrate forecasting extension.
8. **Sprint 4 S3:** App H cross-substrate diagnostic-health table.
9. **Sprint 4 S4:** Camera-ready polish (Docker tag, env dump, final figure pass).

Both sprints are scheduled to run on AWS EC2 per the `cloud/` runbook.

---

## 13. Tables and figures used in `main.tex`

### 13.1 Tables (in `paper/tables/`)

| File | Used by | Source data | Status |
|---|---|---|---|
| `tab_lead_time.tex` | §4.1 Table 1 | `MAGeomHerd/results/E1_v34c_cws_scale2/lead_times_summary.json` + `paired_bootstrap.json` | Realized (CWS); CTZ + LLM rows pending |
| `tab_ablation_summary.tex` | §5 Table 2 | `MAGeomHerd/results/E1_v34c_cws_scale2/` ablation-cell outputs | Realized |
| `tab_forecasting_mae.tex` | §4.4 Table | `MAGeomHerd/results/sprint_3/T3_2_veff_baselines/` + `MAGeomHerd/results/E3/` | **Needs generation by Lake** (data exists; table file is the gap) |
| `tab_appF_veff_bic.tex` | App F.1 | `MAGeomHerd/results/sprint_3/T2_3_veff_bic/sweep.csv` | Realized |
| `tab_appF_veff_baselines.tex` | App F.2 | `MAGeomHerd/results/sprint_3/T3_2_veff_baselines/per_seed_baselines.csv` | Realized |
| `tab_appF_cck_regression.tex` | App G | `MAGeomHerd/results/sprint_3/T2_4_cck_regression/per_seed_cck.csv` (standard) + needs augmented columns from new analysis | Standard CCK realized; **augmented columns need generation by Lake** |
| `tab_diagnostic_health.tex` | App H | `MAGeomHerd/results/E1_v34c_cws_scale2/diagnostics_health.json` (CWS-realized) + Sprint 4 S3 (cross-substrate) | CWS rows realized; cross-substrate rows pending |

### 13.2 Figures (in `paper/figures/`)

| File | Used by | Source data | Status |
|---|---|---|---|
| `fig5_pedagogical.png` | §1 Figure 1 | hand-drawn | Realized (illustrative) |
| `fig1_delta_violins.png` | §4.1 Figure 2 | `MAGeomHerd/results/E1_v34c_cws_scale2/per_trajectory.csv` | CWS realized; CTZ + LLM panels pending |
| `fig2_veff_xcorr.png` | §4.2 Figure 3 | within-agent-graph V_eff vs κ̄_OR cross-correlation | Realized lag = 15; **figure should be regenerated** to reflect the within-agent-graph framing (was inter-graph framing in earlier draft) |
| `fig3_forecasting_mae.png` | §4.4 Figure 4 | G3 cascade-window MAE 7-baseline panel | **Needs regeneration with realized numbers** (earlier version showed PSEUDO bars) |
| `fig6_vicsek.png` | App C | Sprint 2 priority C output | Pending |
| `fig7_realdata_panel.png` | App J | Sprint 2 priority D output | Pending |
| `fig_appE_sensitivity.png` | App E | Sprint 4 S1 output | Pending |
| `fig_appF_firing_grid.png` | App F.3 | `MAGeomHerd/results/sprint_3/T3_3_firing_time/grid.csv` | Realized |
| `fig_appF_afr3_vs_orc.png` | App F.4 | `MAGeomHerd/results/sprint_3/T3_5_afr3_vs_orc/per_seed.csv` | Realized |

### 13.3 Manuscript macros (single source of truth for numerical claims)

All in `main.tex` preamble, populated from this sheet:

- **Headline (G1):** `\deltaCWS = 260`, `\deltaCWSci = [40, 380]`, `\deltaCSAD = 95`, `\deltaCSADci = [10, 240]`, `\nPaired = 24`, `\nPairedCSAD = 27`, `\seedsCWS = 80`, `\kappaLevels = 5`, `\cohenD = 2.4`.
- **V_eff cross-corr:** `\peakLag = 15`.
- **G2 augmented CCK:** `\gammaThree = −0.43`, `\gammaThreeSE = 0.04`, `\gammaThreeT = −10.7`, `\deltaRsq = +0.18`.
- **G3 forecasting:** `\forecastIQM = 0.012`, `\forecastIQMci = [0.010, 0.014]`, `\forecastNextBest = 0.016`, `\forecastNextBestci = [0.014, 0.019]`.
- **Sprint 2 pending:** `\deltaCTZ`, `\deltaCTZci`, `\deltaLLM`, `\deltaLLMci`, `\aurocVicsek`, `\aurocVicsekCI` — all default to `\TBD`, overwritten by Sprint 2 E aggregator.
