# GeomHerd MASTERPLAN — v3.2 (2026-05-04)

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
| β_- supercritical recall = 0.65 | `v34d_beta_minus/beta_minus_summary.json` | ✅ Real |
| β_- median lead = 318 steps, CI [272, 344] | `v34d_beta_minus/beta_minus_summary.json` | ✅ Real |
| β_- subcritical FAR | `v34d_beta_minus/beta_minus_summary.json` | ⚠️ n_sub=0 in current cache |
| β_- precision | `v34d_beta_minus/beta_minus_summary.json` | ⚠️ n_sub=0 — cannot estimate honestly |
| Augmented CCK γ_3 = -0.0072, CI [-0.00769, -0.00602] | `v34d_aug_cck/summary.json` | ✅ Real |
| Scheffer triplet slopes (AC1 / var / skew) | `v34d_scheffer/summary.json` | ✅ Real |
| Vicsek η-sweep AUROC | `sprint_2/v35_vicsek/summary.json` | ✅ Real (Sprint 2) |
| 13F retrospective qualitative consistency | `sprint_2/v35_realdata/summary.json` | ✅ Real (Sprint 2) |
| LLM-agent pilot signal survives | `sprint_2/v35_llm_agent/summary.json` | ✅ Real (Sprint 2 pilot) |
| LLM-agent N×P×|A| compact grid | `tools/llm_scaling_protocol.py` (Bedrock $960) | ⏳ Pending |
| CTZ head-to-head | `sprint_2/v35_ctz_path_a/` (sanity only) | ⚠️ Deferred to follow-on |
| Tessera 2026 head-to-head row (degenerate=True) | `E1_v34d_cws_binary` | ⚠️ Needs regularized AA-MI rerun |
| 7-axis evaluation panel | `E1_v34d_cws_binary/extended_metrics_panel.json` | ✅ Real |
| Decomposed ablation (Table 4) | `ablations/AXX_*` | 🟡 A01 done, A02-A10 queued |
| LSV trade-flow row | `common/baselines/lsv1992.py` | ⏳ Pending wire-in |
| Jiang 2023 PP curvature row | `common/baselines/jiang2023.py` | ⏳ Pending wire-in |
| κ̄⁺ vs κ̄ diagnostic (Priority 0) | `scripts/kappa_pos_mean_diagnostic.py` → `v34d_kappa_pos_mean_diag/diagnostic_summary.json` | ✅ Complete — adopt κ̄⁺ for upward CUSUM |
| v34d Table~1 paired + Table~2 headline (κ̄⁺) | `E1_v34d_cws_binary/paired_bootstrap.json` + `extended_metrics_panel.json` → `paper/auto/v34d_macros.tex` | ✅ Real (2026-05-04 E1 rerun) |
| v34d Table~2 headline row = κ̄⁺ (code + config) | `E1_headtohead_v34d_cws_binary.yaml` + `E1_lead_time_headtohead.py` + `agent_graph_trajectory` | ✅ Complete |
| Mean-field bridge to CSAD (Prop 1) | Symbolic only | ✅ Stable |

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

### 2.4 Reconciliation note (collaborator abstract → v3.1)

The collaborator abstract's "260 step lead, 95% CI [40, 380], n=24" reads as
a paired-bootstrap claim. The producer-backed numbers we ship are:
GeomHerd's marginal conditional median lead is 272 steps, CI [160, 364]
(`lead_times_summary.json`), which is comparable in spirit. The "n=24" is
from §2.3 of the dropped-claims register and is not a producer-backed
number. v3.1 abstract uses `n_paired = 22-25` for the three correlation-
graph paired comparisons and `n_paired = 28` for CSAD, which are the
correct producer values.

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

Macros rendered via `\provisional{}` in `main.tex` where applicable include:
full decomposed ablation table cells (until `run_ablations_A02_A10.sh`
finishes), calibration sweep table, and LLM scaling grid. v34d-backed rows
for augmented CCK, Scheffer, Table 2 trading-flow baselines, and the headline
7-axis panel are now producer-backed (see §1 claim table above).

---

## 5 · Critical-path runs to camera-ready

1. ✅ v3 patches applied: paper/main.tex, refs.bib, four code modules.
2. ✅ Detector swap wired: `MAGeomHerd/driver.py` registers
   `cusum_kappa_pos_up`, `cusum_plus_slope_beta_neg`, `jiang2023_pp_ricci`,
   `lsv1992_trade_flow`. (Verify via grep before running.)
3. ✅ EC2 v34d binary-edge run: `E1_v34d_cws_binary/` complete.
4. ✅ Augmented CCK rerun: `v34d_aug_cck/summary.json`.
5. ✅ Scheffer sanity: `v34d_scheffer/summary.json`.
6. ✅ β_- post-hoc on supercritical cache: `v34d_beta_minus/`.
7. ⏳ **β_- subcritical extension**: run
   `bash scripts/regenerate_v34d_subcritical.sh` then
   `python scripts/beta_minus_detector_v2.py ...`. ~1 hour total.
8. ✅ **κ̄⁺ vs κ̄ diagnostic (Priority 0)** — `kappa_pos_mean_diagnostic.py` complete; decision: headline upward CUSUM on κ̄⁺.
9. ✅ **E1 `E1_v34d_cws_binary` headline rerun (κ̄⁺)** — EC2 + `build_v34d_publication_tables.py`; pull via `cloud/laptop/5_pull_results.sh` (includes `E1_v34d_cws_binary/`). Optionally delete `v34d_traces_cache/*.npz` and rerun `regenerate_v34d_traces.py` for `kappa_pos_mean` shards.
10. ⏳ **Ablation sweep A02–A10**: run
   `bash scripts/run_ablations_A02_A10.sh`. ~6-10 hours overnight.
   Order is detector-swap first (A06–A09) so the v2→v3 framing's
   load-bearing claim is decided early.
11. ⏳ Calibration sweep via `tools/calibrate_cusum.py` — fills App. B.
    Implementation pending.
12. ⏳ LLM-agent compact grid — Bedrock $960. Defer until items 7–10 land.
13. ⚠️ CTZ head-to-head — deferred to follow-on note. §6.5 rewritten to
    reflect this.

---

## 6 · Decision log

- 2026-05-01: v34c locked.
- 2026-05-03 morning: Path B pivot committed (v1) — sparse high-precision framing.
- 2026-05-03 afternoon: v2 with code support — LSV, V_eff x-corr, 7 modules.
- 2026-05-04 (pm): E1 v34d κ̄⁺ headline EC2 rerun complete; `paper/auto/v34d_macros.tex` + Table~1 paired synced to `paired_bootstrap.json`; `build_v34d_publication_tables.py` emits $p$-value macros.
- 2026-05-04: Priority~0 κ̄⁺ diagnostic shipped; headline v34d uses `curvature_scalar: kappa_pos_mean`.

## 7 · Workstream status

| Workstream | v3.0 Status | v3.2 Status |
|---|---|---|
| Sign decomposition module | ✅ done v3 | ✅ used by β_-; ✅ headline κ̄⁺ via `curvature_scalar` |
| CUSUM+slope detector | ✅ done v3 | ✅ used by β_-; ⏳ A07_cusum ablation pending |
| 7-axis evaluation aggregator | ✅ done v3 | ✅ output in v34d/extended_metrics_panel.json |
| Driver wiring (registry update) | ⏳ next | ✅ headline scalar = κ̄⁺; ✅ E1 JSON + `v34d_macros` refreshed (2026-05-04) |
| EC2 v34d run | ⏳ pending | ✅ headline κ̄⁺ bundle complete |
| Augmented CCK | ⏳ pending | ✅ complete |
| β_- subcritical FAR | not in v3 plan | ⏳ Priority 1 — see scripts/ |
| Sprint 2 cross-substrate | 🟡 deferred | 🟢 Vicsek + 13F + LLM pilot done; CTZ deferred |
| Decomposed ablation | ⏳ pending | 🟡 A01 done; A02-A10 queued |
