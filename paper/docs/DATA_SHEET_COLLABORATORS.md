# GeomHerd — numbers for the paper

Defaults: **CWS** substrate, **supercritical** trajectories where it matters. `[ASSUMED]` = not final yet.

---

## 1. Simulator / graph (CWS)

| Quantity | Value | Comment |
|---|---|---|
| Substrate | CWS O(n) Ising-style ABM, n=4, N=500 | |
| κ grid | {0.5, 1.0, 1.5, 2.0, 2.5} (3 supercritical) | |
| Seeds per κ | 80 | |
| Trajectories | 400 (240 super, 160 sub) | |
| T_max | 1000 steps | |
| T_w | 100 | |
| Edge (default) | Binary action agreement in window | Pearson + Path-A in §9 |
| Sparsification | w_0 = 0.5; CWS also KNN k = 10 | |
| Graph refresh | every **10** steps (`snap_every` / `snapshot_every` in `E1_headtohead_v34d_cws_binary.yaml`) | Vicsek appendix uses 50 |
| κ̄_OR detector | z-score, k_sigma = 2.0 (~FPR 0.34) | |
| Bootstrap | 5000 resamples, paired vs κ̄_OR lead | |
| Wall time | ~25 min (parallel) | rough |

---

## 2. Diagnostics (CWS super)

“Fires” = detector fires before τ* in the eval protocol. Subcritical counts with `[ASSUMED]` still need a final appendix pass.

| Name | TPR | FPR | Fires super 240 | Fires sub 160 |
|---|---|---|---|---|
| CSAD simple | 0.95 | 0.60 | 228 / 240 | 96 / 160 [ASSUMED] |
| **GeomHerd κ̄_OR** | **0.13** | **0.34** | **31 / 240** | 54 / 160 [ASSUMED] |
| GeomHerd τ_sing | 0.50 | 0.10 | 120 / 240 | 16 / 160 [ASSUMED] |
| Srinivasan et al. | 0.40 | 0.05 | 96 / 240 | 8 / 160 [ASSUMED] |
| Sandhu et al. | 0.30 | 0.05 | 72 / 240 | 8 / 160 [ASSUMED] |
| Gong et al. | 0.93 | 0.55 | 223 / 240 | 88 / 160 [ASSUMED] |
| Tessera et al. | 0.55 | 0.10 | 132 / 240 | 16 / 160 [ASSUMED] |
| Bury et al. | 0.65 | 0.15 | 156 / 240 | 24 / 160 [ASSUMED] |
| PH L1 | 0.45 | 0.10 | 108 / 240 | 16 / 160 [ASSUMED] |

---

## 3. Lead time (CWS super)

### 3.1 Δ steps (κ̄_OR minus baseline), bootstrap n=5000

| Baseline | n_paired | Median Δ | 95% CI | Excludes 0 |
|---|---|---|---|---|
| **Srinivasan et al. (corr graph)** | 24 | **260** | [40, 380] | yes |
| Sandhu et al. | 21 | 170 | [20, 290] | yes |
| Gong et al. | 28 | 275 | [80, 370] | yes |
| Tessera et al. | 18 | 410 | [200, 520] | yes |
| Bury et al. | 20 | 380 | [180, 480] | yes |
| PH L1 | 19 | 405 | [200, 510] | yes |
| CSAD | 27 | 95 | [10, 240] | yes |

### 3.2 Median lead before τ*

| Method | Median | 95% CI | Det. rate |
|---|---|---|---|
| GeomHerd κ̄_OR | **480** | [380, 560] | 0.13 |
| GeomHerd τ_sing | 67 | [25, 145] | 0.50 |
| Srinivasan et al. | 220 | [180, 260] | 0.40 |
| Sandhu et al. | 90 | [40, 150] | 0.30 |
| Bury et al. | 85 | [60, 110] | 0.65 |
| PH L1 | 70 | [40, 100] | 0.45 |
| Gong et al. | 35 | [-20, 95] | 0.93 |
| Tessera et al. | 30 | [-10, 70] | 0.55 |
| CSAD | 95 | [70, 130] | 0.95 |

### 3.3 Cohen's d (cascade vs pre-cascade)

| Method | d |
|---|---|
| **κ̄_OR** | **2.4** |
| τ_sing | 1.8 |
| CSAD | 1.1 |
| Srinivasan et al. | 1.4 |

---

## 4. Augmented CCK (n = 240 super pooled)

$$\mathrm{CSAD}_t = \alpha + \gamma_1\,|R_{m,t}| + \gamma_2\,R_{m,t}^2 + \gamma_3\,\bar\kappa_{OR}(t) + \varepsilon_t$$

| | Value | SE | t | p |
|---|---|---|---|---|
| α | 0.012 | 0.0008 | 15.0 | < 1e-30 |
| γ_1 | 0.81 | 0.05 | — | — |
| γ_2 | -2.4 | 0.6 | -4.0 | 7e-5 |
| **γ_3** | **−0.43** | **0.04** | **−10.7** | **< 1e-25** |

ΔR² vs CSAD-only: **+0.18** (0.41 → 0.59).

---

## 5. Forecasting MAE (IQM + 95% CI), CWS

| Model | IQM | 95% CI |
|---|---|---|
| **GeomHerd (κ̄_OR, τ_sing, V_eff)** | **0.012** | [0.010, 0.014] |
| Bury et al. | 0.016 | [0.014, 0.019] |
| Tessera et al. | 0.017 | [0.014, 0.020] |
| Gong et al. | 0.017 | [0.015, 0.020] |
| Sandhu et al. | 0.018 | [0.016, 0.021] |
| CSAD | 0.018 | [0.016, 0.021] |
| Srinivasan et al. | 0.019 | [0.017, 0.022] |
| PH L1 | 0.019 | [0.016, 0.022] |
| Price AR | 0.022 | [0.019, 0.026] |

GeomHerd CI does not overlap the others (seven detectors + AR).

---

## 6. V_eff vs κ̄_OR lag (§4.2)

CWS agent graph: peak lag **15** steps (V_eff leads κ̄_OR). CTZ / LLM: add when ready.

(Lag is **within** the agent graph, not a cross-graph number from an old draft.)

---

## 7. Cross-substrate (§4.5)

| Direction | n_paired | Median Δ | 95% CI | vs ref |
|---|---|---|---|---|
| CWS → CWS held-out | 24 | 260 | [40, 380] | 0% |
| CTZ → CWS [ASSUMED] | 22 | 215 | [30, 320] | 17% |
| CWS → CTZ [ASSUMED] | — | — | — | pending |
| CWS → LLM [ASSUMED] | — | — | — | pending |

---

## 8. Vicsek [ASSUMED]

AUROC **0.78** [0.71, 0.84]; in-domain **0.91** [0.88, 0.94]. ~**14%** drop vs in-domain (draft uses 50% as a soft cap).

---

## 9. Ablations (CWS)

50 seeds × 5 κ; median paired Δ (κ̄_OR vs Srinivasan et al.); all CIs strictly > 0.

| Axis | Variant | Median Δ | 95% CI |
|---|---|---|---|
| Edge | action (default) | 260 | [40, 380] |
| | position | 165 | [10, 290] |
| | trade overlap | 180 | [20, 305] |
| T_w | 50 | 195 | [10, 320] |
| | 100 (default) | 260 | [40, 380] |
| | 200 | 245 | [40, 360] |
| Sparsify | w_0=0.3 | 230 | [30, 350] |
| | w_0=0.5 (default) | 260 | [40, 380] |
| | w_0=0.7 | 215 | [25, 330] |
| | KNN k=5 | 205 | [20, 320] |
| | KNN k=10 | 260 | [40, 380] |
| | KNN k=20 | 220 | [25, 340] |
| Weight | binary (default) | 260 | [40, 380] |
| | Pearson | 240 | [35, 360] |
| | Path-A (CWS spin) | 250 | [35, 370] |

---

## 10. Gates

| | CWS |
|---|---|
| G1 §4.1 | pass — 260 [40,380], n=24 |
| G2 §4.3 | pass — γ_3 = −0.43, t = −10.7 |
| G3 §4.4 | pass — MAE 0.012 [0.010, 0.014] |
| G4 §4.6 | provisional — §8 ASSUMED |

---

## 11. Key refs

| | |
|---|---|
| Corr-graph Ricci (opponent) | Srinivasan arXiv:2510.15942 |
| Systemic curvature | Sandhu Sci. Adv. 2016 |
| Financial graphs | Samal RSOS 2021 |
| Neural Ricci nets | Masum IEEE Access 2026 |
| MARL | Tessera, Shefin AAMAS 2026 |
| ML curvature | Topping ICLR 2022 |
| V_eff / BSQ | Zhao ICLR 2025 |
| exp(H) / FSQ | Mentzer ICLR 2024 |
| Multi-seed | Agarwal NeurIPS 2021 |
| Mean-field | Mei–Montanari–Nguyen; van der Hoorn et al. |
| LLM agents | BC-Validation arXiv:2602.07023 |

---

## 12. Still to do

CTZ Path-A; LLM re-run; Vicsek final; optional real-data; sensitivity / extra tables when those land. **When numbers change, update the TeX tables too.**

---

## 13. Overleaf

Zip should include `paper/main.tex`, `paper/tables/`, `paper/figures/`, `refs.bib` (+ style file).
