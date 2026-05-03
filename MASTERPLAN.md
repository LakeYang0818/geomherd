# GeomHerd MASTERPLAN — v3 (2026-05-03)

> **Golden source.** This file is the source of truth for what the paper
> claims, what code produces what, and what runs are still pending.
> Anything in `main.tex`, `paper/refs.bib`, or commit messages that
> contradicts this file is wrong; this file wins.

---

## 1 · Headline pivot

> **GeomHerd is a forward-looking geometric framework for quantifying
> herding via discrete Ricci curvature on the AGENT INTERACTION GRAPH,
> with explicit sign decomposition into a HERDING channel (positive
> curvature) and a CONTAGION channel (negative curvature).**

The substrate pivot from price-correlation graph to agent graph is the
"why earlier than price-based detectors" claim. The sign decomposition
is the "what's actually new vs. Sandhu/Srinivasan/Wang" claim and the
load-bearing structural insight grounding our framework in the
community/bridge interpretation of Sia 2019 / Ni 2019.

| Claim | Producer | Status |
|---|---|---|
| Conditional lead +173.2 over Srinivasan, p=0.003, n=25 | `paired_bootstrap.json` (v34c CWS) | ✅ Real |
| Conditional lead +188.4 over Sandhu, p=0.0005, n=25 | `paired_bootstrap.json` (v34c CWS) | ✅ Real |
| Conditional lead +297.7 over Gong, p<0.001, n=22 | `paired_bootstrap.json` (v34c CWS) | ✅ Real |
| Conditional lead +40 over CSAD, p=0.42, n=28 | `paired_bootstrap.json` (v34c CWS) | ✅ Real (NS) |
| κ̄_OR^+ recall on supercriticals = 11.7% | `diagnostics_health.json` (v34c CWS) | ✅ Real |
| κ̄_OR^+ conditional median lead = 272 steps | `lead_times_summary.json` (v34c CWS) | ✅ Real |
| β_- contagion-channel detection on supercriticals | NEW: `MAGeomHerd/results/E1_v34d_*` | ⏳ Pending v34d |
| Mean-field bridge to CSAD (Prop 1) | Symbolic only | ✅ Stable |
| 7-axis evaluation panel (AUROC/AUPRC/Brier/ETTD/FAR/RES) | `MAGeomHerd/extended_metrics.py` aggregator | ⏳ Pending v34d |
| Augmented CCK γ_3 < 0 | `tools/extract_returns_for_sprint3.py` + Sprint 3 T2.4 | ⏳ Pending v34d |
| LSV trade-flow herding row | `common/baselines/lsv1992.py` (v2) wired into driver | ⏳ Pending v34d |
| Jiang 2023 PP curvature row | `common/baselines/jiang2023.py` (v3) wired into driver | ⏳ Pending v34d |
| Scheffer 2009 critical-slowing-down sanity check | `extended_metrics.critical_slowing_down` | ⏳ Pending v34d |

**Profile.** GeomHerd is a sparse, high-precision, conditional-lead-time-
positive complement to price-based detectors — not a substitute. We are
explicit about this trade-off throughout the paper and never claim it
beats CSAD/Sandhu on recall.

---

## 2 · The big pivot from v2 → v3 (sign decomposition + CUSUM)

### 2.1 Why we pivoted

The v2 paper had two fragility risks. Reading the deep-research literature
report exposed them:

1. **Downward direction had `med_lead = -207`.** The z-score detector at
   k=1.0 fired on subcriticals at a 0–20% rate and only fired
   *post-event* on supercriticals (negative lead). This is the canonical
   failure mode of a Shewhart-style detector against a Scheffer 2009
   critical-slowing-down regime: ARL on a slow drift is too long. The
   research recommended exactly the detector swap we now make.

2. **Single global κ̄_OR scalar conflated two distinct phenomena.**
   Sia 2019 and Ni 2019 establish that positively curved edges form
   communities and negatively curved edges form bridges between them.
   Jiang 2023 shows empirically (real markets, point-process Ricci
   curvature) that more-negative curvature → higher contagion risk.
   Treating κ̄_OR as one number erases this structure; sign decomposition
   surfaces it as two separately-monitored signals.

### 2.2 The pivot

| | v2 | v3 |
|---|---|---|
| Curvature signal | Single scalar κ̄_OR | Two channels: κ̄_OR^+ (herding) + β_-(t) (contagion bridges) |
| Detector | z-score, σ-rule | CUSUM (Page 1954) + Kendall-τ (slope), OR-combined for downward |
| ARL on noise (h=5σ, k=0.5σ) | n/a | ~930 — high-precision regime |
| Theoretical bridge | Mean-field → CSAD (Prop 1) | Same, plus Sia/Ni community/bridge geometry |
| Closest competitor | Sandhu / Srinivasan (price corr.) | + Jiang 2023 (PP-Ricci on agent action streams) |
| Paper structure | 5-section flat | 6-section THGNN/HTGNN template |

### 2.3 What's preserved from v1/v2

- The **substrate pivot** insight (price-correlation graph → agent interaction graph) is unchanged.
- The **POT-LP exact W₁** machinery is unchanged.
- The **conditional lead time** producer-backed numbers are unchanged.
- The **mean-field bridge to CSAD** (Proposition 1) is unchanged.
- **V_eff** survives as the lightweight NLP-side detector — collaborator's
  abstract suggestion folded in: "offering a lightweight NLP-side detector
  that is fully complementary to the geometric signal".
- **Singularity time τ_sing** survives as the third member of the
  geometric scalar triplet.

### 2.4 Reconciliation note (collaborator abstract)

The collaborator's revised abstract draft re-introduces "260 steps,
n=24, CI [40, 380]" — these were dropped claims (DATA_SHEET §2.3) without
producers. v3 preserves the **narrative arc** of the collaborator's
draft (motivation → mean-field bridge to CSAD → conditional lead → V_eff
with NLP framing) but uses the **producer-backed numbers** (+173.2 vs
Srinivasan, +188.4 vs Sandhu, +297.7 vs Gong, +40.0 vs CSAD). This
choice is flagged for collaborator review.

---

## 3 · Code module map

```
common/
  baselines/
    lsv1992.py            v2  ✅ unit-tested (null≈0, herded≈0.35)
    jiang2023.py          v3  ✅ NEW — closest competitor on contagion direction
                                    (point-process Ricci on agent action stream;
                                     fires at lead +90 on synthetic drift)
  diagnostics/
    cusum_slope_detector.py     v3  ✅ NEW — CUSUM (Page 1954) + Kendall-τ slope,
                                          OR-combined for downward direction;
                                          drop-in replacement for legacy z-score
    curvature_sign_decomposition.py  v3  ✅ NEW — splits κ_OR into per-snapshot
                                          (kappa_pos_mean, kappa_neg_mean,
                                           f_below_fixed) outputs feeding the
                                          two-channel detector
MAGeomHerd/
  precision_recall_aggregator.py    v2  ✅ lead-gating policy fixed
  extended_metrics.py               v3  ✅ NEW — full 7-axis evaluation:
                                          precision/recall/F1/FPR
                                          + AUROC + AUPRC (with bootstrap CI)
                                          + conditional lead median + ETTD
                                          + Brier (with Platt-scaling)
                                          + FAR/day
                                          + Scheffer 2009 critical-slowing-down
tools/                             pre-existing
  cali_kappa_bar.py                 v2  ✅ κ̄_OR (k_σ, direction) sweep + CSV summary
  extract_returns_for_sprint3.py    v2  ✅ unblocks Sprint 3 T2.4
  compute_veff_kappa_xcorr.py       v2  ✅ V_eff × κ̄_OR peak-lag bootstrap
  llm_scaling_protocol.py           v2  ✅ 4×4×3 sweep grid generator
  calibrate_cusum.py                v3  ⏳ to be added: sweep (k_σ, h_σ, τ_thresh)
                                          on held-out v34c slice
```

---

## 4 · Producer-backed numbers (LaTeX macro registry)

All numerical claims in `main.tex` resolve through `\newcommand`s defined
at the top of the file, each traceable to a specific JSON in
`MAGeomHerd/results/E1_v34c_cws_scale2_kappa1.0/`:

| Macro | Value | Producer JSON |
|---|---|---|
| `\diffSrin` | +173.2 | `paired_bootstrap.json` |
| `\diffSrinCI` | [+52, +288] | `paired_bootstrap.json` |
| `\nPairedSrin` | 25 | `paired_bootstrap.json` |
| `\pSrin` | 0.003 | `paired_bootstrap.json` |
| `\diffSandhu` | +188.4 | `paired_bootstrap.json` |
| `\diffSandhuCI` | [+79, +308] | `paired_bootstrap.json` |
| `\diffGong` | +297.7 | `paired_bootstrap.json` |
| `\diffCSAD` | +40.0 | `paired_bootstrap.json` (not significant) |
| `\fireKappaBarSuper` | 11.7% | `diagnostics_health.json` |
| `\leadKappaBar` | 272 | `lead_times_summary.json` |
| `\seedsCWS` | 80 | substrate config |
| `\nTrajectories` | 400 | substrate config |
| `\nSupercritical` | 240 | substrate config |
| `\nSubcritical` | 160 | substrate config |

Macros NOT yet backed by producers (rendered via `\provisional{}`) are:
β_- detection rate, β_- conditional lead, full ablation table cells,
augmented CCK γ_3, Scheffer-CSD lag-1-AC/var/skew co-fire rate, CUSUM
threshold sweep table, LSV row, Jiang 2023 row, scaling-grid cells.
All of these are filled in by the v34d EC2 run.

---

## 5 · Critical-path runs to camera-ready

1. ✅ **Apply v3 patches.** `paper/main.tex`, `paper/refs.bib`,
   four code modules — bundled as `geomherd_path_b_v3_2026-05-03.tar.gz`.
2. ⏳ **Wire detector swap into driver.** `MAGeomHerd/driver.py` registry
   gains `cusum_kappa_pos_up`, `cusum_plus_slope_beta_neg`,
   `jiang2023_pp_ricci`, `lsv1992_trade_flow`. Replaces legacy
   `kappa_bar_zscore_up`/`_down`.
3. ⏳ **EC2 v34d binary-edge run** (~6 hours on c5.4xlarge): produces
   Tables 1–3 (top-line), the full decomposed ablation, and the 7-axis
   evaluation panel.
4. ⏳ **EC2 calibration sweep** via `tools/calibrate_cusum.py` — produces
   App. B operating-point table.
5. ⏳ **EC2 Sprint 3 T2.4 rerun on real CWS** via
   `tools/extract_returns_for_sprint3.py` — produces augmented CCK γ_3.
6. ⏳ **LLM scaling-compact run** (~$960, Haiku cached, 9 cells × 5 seeds
   × 500 steps) — fills §5.7 grid.
7. ⏳ **Wire Scheffer 2009 sanity check** — call
   `extended_metrics.critical_slowing_down` on each pre-event window
   from v34d output. Produces App. C co-fire-rate table.

---

## 6 · Decision log

- 2026-05-01: v34c locked.
- 2026-05-03 morning: Path B pivot committed (v1) — sparse high-precision framing.
- 2026-05-03 afternoon: v2 with code support — LSV, V_eff x-corr, 7 modules.
- 2026-05-03 evening: v3 thorough rewrite — sign decomposition + CUSUM + THGNN
  6-section + 24 must-cite + 4 new code modules + collaborator abstract
  reconciled with producer-backed numbers.

---

## 7 · Workstream status

| Workstream | Owner | Status | Deliverable |
|---|---|---|---|
| Paper structure (THGNN 6-section) | Lake | ✅ done v3 | `paper/main.tex` |
| Reference list (24 must-cite) | Lake | ✅ done v3 | `paper/refs.bib` |
| Sign decomposition module | Lake | ✅ done v3 | `common/diagnostics/curvature_sign_decomposition.py` |
| CUSUM+slope detector | Lake | ✅ done v3 | `common/diagnostics/cusum_slope_detector.py` |
| 7-axis evaluation aggregator | Lake | ✅ done v3 | `MAGeomHerd/extended_metrics.py` |
| Jiang 2023 baseline | Lake | ✅ done v3 | `common/baselines/jiang2023.py` |
| LSV 1992 baseline | Lake | ✅ done v2 | `common/baselines/lsv1992.py` |
| Driver wiring (registry update) | Lake / EC2 | ⏳ next | `MAGeomHerd/driver.py` |
| EC2 v34d run | EC2 | ⏳ pending | `MAGeomHerd/results/E1_v34d_*` |
| Augmented CCK | Lake / EC2 | ⏳ pending | Sprint 3 T2.4 result + paper §5.6 |
| LLM-scaling compact run | Lake / Bedrock | ⏳ pending | §5.7 grid |
| 13F retrospective | Lake | 🟡 deferred | App. realdata (qualitative only) |
| Vicsek transfer | Lake | 🟡 deferred | App. vicsek |
| Real-market validation | Lake | 🔴 out of scope | future work |
