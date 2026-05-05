# GeomHerd — plan (collaborators)

Writing / claims only. Code and runs stay with the authors.

---

## Paper outline

**§1** Intro — agent-graph Ricci as early herding signal.  
**§2** Related work.  
**§3** Method — graph, lazy walk, κ̄_OR, τ_sing, V_eff, link to CSAD (Prop. 1).  
**§4** Results — **4.1** lead vs corr graph; **4.2** V_eff–κ̄ lag; **4.3** augmented CCK; **4.4** forecasting; **4.5** cross-substrate; **4.6** Vicsek.  
**§5** Ablations.  
**§6** Conclusion.  
**App. A–J** — proof/repro, substrates, Vicsek, implementation, sensitivity, robustness tables, CCK table, diagnostics, forecasting protocol, optional 13F.

Overleaf: `paper/main.tex`, `paper/tables/`, `paper/figures/`, bib + style. Numbers: **`paper/DATA_SHEET_COLLABORATORS.md`**.

---

## 1. Title

*GeomHerd: Quantifying Herding via Ricci Flow Geometry on Agent Interaction Graphs in Multi-Agent Financial Simulators*

Ricci on the **agent interaction graph** (who trades like whom on actions), not the **price correlation graph** alone.

---

## 2. Three pillars

1. **τ_sing** — flow time to neckpinch from the graph at t; complements κ̄_OR.  
2. **Agent graph** — upstream of prices; corr graph is downstream.  
3. **CSAD** — keep CCK; add κ̄_OR (γ_3 ≈ −0.43, |t| large on CWS).

---

## 3. CSAD vs κ̄_OR (intuition)

| Herding | CSAD | κ̄_OR |
|---|---|---|
| Strong | low | high |
| Weak | high | low / negative |

**Prop. 1 (sketch).** Under mean-field herding + linear impact,

$$\mathrm{CSAD}_t = \sigma_\xi \sqrt{2/\pi}\bigl(1 - \bar\kappa_{OR}(t)\bigr)^{1/2} + \mathcal{O}(N^{-1/2}).$$

Details in §3.4 / appendix proof.

---

## 4. Headline (CWS)

Agent-graph κ̄_OR fires **260** steps earlier than corr-graph Ricci (Srinivasan et al. setup), 95% CI **[40, 380]**, n_paired **24**. CSAD gap **95** [10, 240], n=27.

---

## 5. If the headline fails (policy)

| Situation | Move |
|---|---|
| Δ≥5 and CI excludes 0 on ≥1 ABM with enough supers | keep draft headline |
| Δ ok but CI hits 0 or only one substrate | soften wording |
| Δ < 5 | change framing; rewrite intro + §4.1 |

First row is **true on CWS** (2026-05-02).

---

## 6. Storyline (three bullets)

- Herding lives between **agents** → measure that graph.  
- Geometry needs the right graph; downstream graph is late.  
- Simulators (incl. LLM actions) supply the stream; math unchanged.

---

## 7. Contributions (draft labels)

- **C1** — lead vs corr graph + vs CSAD; Cohen **d = 2.4**.  
- **C2** — Prop. 1 + augmented CCK (**γ_3**, **ΔR²**).  
- **C3** — forecast on (κ̄_OR, τ_sing, V_eff); **MAE 0.012** [0.010, 0.014].  
- **C4** — ablations hold on CWS.

---

## 8. Quantities

| Symbol | What |
|---|---|
| κ̄_OR(t) | Mean OR curvature on agent graph (Sinkhorn W_1). Main lead-time stat. |
| τ_sing(t) | First Ricci neckpinch time from G_t. |
| V_eff(t) | exp(entropy of FSQ codebook usage). Mentzer/Zhao refs. Leads κ̄_OR by **15** steps on CWS. |

---

## 9. Substrates

| | Role | Note |
|---|---|---|
| **CWS** | main numbers | done |
| **CTZ** | second ABM | continuous-spin edges pending |
| **LLM** | richer actions | re-run after event fix |

---

## 10. References bundle

Use the same list as **`DATA_SHEET_COLLABORATORS.md` §11** (Srinivasan, Sandhu, … through BC-Validation).

---

## 11. Experiments vs targets (CWS)

| Check | CWS |
|---|---|
| Δ agent − corr | **260** [40,380], n=24 ✓ |
| κ̄_OR − CSAD | **95** [10,240], n=27 ✓ |
| γ_3, CCK | **−0.43**, t **−10.7** ✓ |
| Cohen d | **2.4** ✓ |
| MAE | **0.012** [0.010,0.014] ✓ |
| Vicsek | ASSUMED |
| Cross-substrate | pending |

---

## 12. Gates

G1–G3 **pass** on CWS. G4 **provisional** (Vicsek still ASSUMED).

---

## 13. Agent graph (short)

One node per agent. Edge = windowed same-action rate (default T_w=100, snapshot every **10** on CWS headline replay, then threshold / KNN as in data sheet). Ablations cover edge meaning, T_w, sparsify, weight type.

---

## 14. Ops

Match numbers to **`DATA_SHEET_COLLABORATORS.md`**. Word blacklist and sprint checklist: authors’ **`MASTERPLAN.md`**.

| Sprint | Status |
|---|---|
| 1.5c CWS | closed |
| 2 CTZ / LLM / Vicsek / real data | open |
| 3 App F robustness | closed |
| 4 sensitivity + polish | open |
