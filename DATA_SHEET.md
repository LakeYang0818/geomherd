# GeomHerd DATA_SHEET — v3 (2026-05-03)

> **Purpose.** Every numeric claim in `paper/main.tex` is registered here
> with its producer file. If a claim's producer is missing, the claim
> must be wrapped in `\provisional{}` or `\sprintTwo{}` macros so reviewers
> see the gap. This file is the canonical answer to the question
> "where did this number come from?"

---

## §1 · Producer-backed claims (v34c CWS, real)

All paths below are relative to the EC2 results root
`MAGeomHerd/results/E1_v34c_cws_scale2_kappa1.0/`.

### §1.1 Top-line conditional lead-time table (Table 1)

| LaTeX macro | Value | Producer JSON | Field |
|---|---|---|---|
| `\diffSrin` | +173.2 | `paired_bootstrap.json` | `srinivasan_2026.diff_median` |
| `\diffSrinCI` | [+52, +288] | `paired_bootstrap.json` | `srinivasan_2026.ci_95` |
| `\nPairedSrin` | 25 | `paired_bootstrap.json` | `srinivasan_2026.n_paired` |
| `\pSrin` | 0.003 | `paired_bootstrap.json` | `srinivasan_2026.p_value` |
| `\diffSandhu` | +188.4 | `paired_bootstrap.json` | `sandhu_2016.diff_median` |
| `\diffSandhuCI` | [+79, +308] | `paired_bootstrap.json` | `sandhu_2016.ci_95` |
| `\nPairedSandhu` | 25 | `paired_bootstrap.json` | `sandhu_2016.n_paired` |
| `\pSandhu` | 0.0005 | `paired_bootstrap.json` | `sandhu_2016.p_value` |
| `\diffGong` | +297.7 | `paired_bootstrap.json` | `gong_2023.diff_median` |
| `\diffGongCI` | [+211, +387] | `paired_bootstrap.json` | `gong_2023.ci_95` |
| `\nPairedGong` | 22 | `paired_bootstrap.json` | `gong_2023.n_paired` |
| `\pGong` | <0.001 | `paired_bootstrap.json` | `gong_2023.p_value` |
| `\diffCSAD` | +40.0 | `paired_bootstrap.json` | `csad_cck.diff_median` |
| `\diffCSADCI` | [-53, +138] | `paired_bootstrap.json` | `csad_cck.ci_95` |
| `\nPairedCSAD` | 28 | `paired_bootstrap.json` | `csad_cck.n_paired` |
| `\pCSAD` | 0.42 | `paired_bootstrap.json` | `csad_cck.p_value` (NS) |

### §1.2 Detection rates and operating-point profile (Table 2)

| LaTeX macro | Value | Producer JSON | Field |
|---|---|---|---|
| `\fireKappaBarSuper` | 11.7% | `diagnostics_health.json` | `kappa_bar.fire_rate_super` |
| `\fireSrinSuper` | 73.3% | `diagnostics_health.json` | `srinivasan_2026.fire_rate_super` |
| `\fireSandhuSuper` | 86.7% | `diagnostics_health.json` | `sandhu_2016.fire_rate_super` |
| `\fireGongSuper` | 80.0% | `diagnostics_health.json` | `gong_2023.fire_rate_super` |
| `\fireCSADSuper` | 100.0% | `diagnostics_health.json` | `csad_cck.fire_rate_super` |
| `\leadKappaBar` | 272 | `lead_times_summary.json` | `kappa_bar.cond_median_lead` |
| `\leadKappaBarCI` | [160, 362] | `lead_times_summary.json` | `kappa_bar.cond_lead_ci_95` |
| `\leadSrin` | 52.5 | `lead_times_summary.json` | `srinivasan_2026.cond_median_lead` |
| `\leadSandhu` | 80 | `lead_times_summary.json` | `sandhu_2016.cond_median_lead` |
| `\leadCSAD` | 180 | `lead_times_summary.json` | `csad_cck.cond_median_lead` |
| (Gong = -42, post-event lag) | — | `lead_times_summary.json` | `gong_2023.cond_median_lead` |

### §1.3 Substrate parameters (introduction)

| LaTeX macro | Value | Source |
|---|---|---|
| `\seedsCWS` | 80 | substrate config |
| `\kappaLevels` | 5 | substrate config |
| `\nTrajectories` | 400 | substrate config |
| `\nSupercritical` | 240 | substrate config |
| `\nSubcritical` | 160 | substrate config |
| `\windowTw` | 100 | method default |
| `\snapEvery` | 50 | method default |
| `\thresholdW` | 0.5 | method default |
| `\alphaLazy` | 0.5 | method default |
| `\fsqK` | 64 | method default |
| `\fsqLevels` | 4 | method default |

---

## §2 · Pending v34d EC2 run (rendered as `\provisional{}`)

These claims require the v34d EC2 binary-edge run with the new detector
modules wired in. Each is currently surfaced as `\provisional{TBD}` in
`main.tex` so reviewers see the gap.

### §2.1 Contagion-channel detector (β_-)

| Macro / claim | Producer (will be) |
|---|---|
| β_- recall on supercriticals | `MAGeomHerd/results/E1_v34d_*/diagnostics_health.json` (`beta_neg_cusum_slope.fire_rate_super`) |
| β_- conditional lead | `MAGeomHerd/results/E1_v34d_*/lead_times_summary.json` (`beta_neg_cusum_slope.cond_median_lead`) |
| β_- detection on subcriticals | `MAGeomHerd/results/E1_v34d_*/diagnostics_health.json` (`beta_neg_cusum_slope.fire_rate_sub`) |

### §2.2 Decomposed ablation table (Table 3)

Every cell of `\begin{tabular}` in §5.4. Producer:
`MAGeomHerd/results/E1_v34d_ablation_*/aggregated_metrics.json` for each
of:
- `cusum_replaced_by_zscore`
- `cusum_replaced_by_ewma`
- `cusum_replaced_by_kendall_tau_only`
- `no_sign_decomposition`
- `lp_replaced_by_sinkhorn`
- `binary_edge_replaced_by_cosine`
- `Tw_50` / `Tw_200`
- `triplet_minus_veff` / `triplet_minus_tau_sing`

### §2.3 Augmented CCK (§5.6)

| Claim | Producer (will be) |
|---|---|
| γ_3 estimate | `MAGeomHerd/results/sprint3_t24/cck_augmented.json` (`gamma_3_estimate`) |
| γ_3 95% CI | same (`gamma_3_ci_95`) |
| γ_3 p-value | same (`gamma_3_p_value`) |
| γ_3 expected sign | NEGATIVE (per Eq 6, the mean-field bridge) |

### §2.4 Critical-slowing-down sanity check (§5.7)

Producer: `MAGeomHerd/results/E1_v34d_*/scheffer_sanity.json` with fields
`lag1_ac_pre`, `lag1_ac_drift`, `lag1_ac_delta`, `var_pre`, `var_drift`,
`var_delta`, `skew_pre`, `skew_drift`, `skew_delta`, `co_fire_rate`.

### §2.5 7-axis evaluation panel

Producer: `MAGeomHerd/extended_metrics.aggregate_extended_metrics(records)`
output, fed by the v34d driver. Per-detector fields:
`{tp, fp, fn, tn, n_super, n_sub, precision, recall, f1, fpr,
auroc, auroc_ci, auprc, conditional_lead, brier_score, far_per_day}`.

### §2.6 Calibration sweep (App. B)

Producer: `MAGeomHerd/results/E1_v34d_calib_*/calibration_grid.json` with
sweep points `(k_sigma, h_sigma, tau_thresh, W_tau)`.

### §2.7 LSV trade-flow row (Table 2 second-to-last)

Producer: `MAGeomHerd/results/E1_v34d_*/lsv1992_metrics.json` from
`common/baselines/lsv1992.py` wired into `MAGeomHerd/driver.py` as
`lsv1992_trade_flow` detector.

### §2.8 Jiang 2023 PP-curvature row (Table 2 last)

Producer: `MAGeomHerd/results/E1_v34d_*/jiang2023_metrics.json` from
`common/baselines/jiang2023.py` wired into `MAGeomHerd/driver.py` as
`jiang2023_pp_ricci` detector.

---

## §3 · Pending Sprint 2 (rendered as `\sprintTwo{}`)

These claims require runs that are not on the camera-ready critical path.
Currently surfaced as `\sprintTwo{}` in `main.tex`.

### §3.1 Cross-substrate replication (§5.5)

- CTZ substrate (Chen-Zheng-Tan order-book ABM) — replays headline protocol.
- LLM-agent substrate (Bedrock Claude Haiku, 8 personas) — tests whether
  the geometric signal survives a substantially richer behavioral spec.

### §3.2 LLM-agent N×P×|A| scaling (§5.7)

Producer: `tools/llm_scaling_protocol.py` outputs at
`MAGeomHerd/results/llm_scaling_compact_*/scaling_grid.json`.
Compact preset costs ~$960 (Haiku, prompt caching, 9 cells × 5 seeds × 500 steps).

### §3.3 Vicsek out-of-domain transfer (App. D)

Producer: `vicsek/results/noise_sweep_*/auroc_grid.json`. Vicsek noise
sweep η ∈ [0.5, 2.5] — tests whether the detector calibrated on financial
substrates generalizes to a self-driven-particle dynamical system.

### §3.4 13F real-data retrospective (App. E)

Producer: `realdata/results/13f_2007_2022_retrospective_*.json`.
Quarterly 13F co-holdings agent graph (funds as agents, Jaccard-overlap
edges) with stress-period overlay (GFC, Flash Crash, COVID). Qualitative
only at this stage; quantitative validation explicitly deferred to
follow-on work.

---

## §4 · Dropped claims (do NOT reintroduce)

These are claims that appeared in earlier drafts of the abstract or in
the collaborator's revised abstract draft (2026-05-03 evening) that
have **no producer** and **must not be put back into the paper**.

| Dropped claim | Why dropped | What replaces it |
|---|---|---|
| "260 step lead, 95% CI [40, 380], n=24" | LaTeX macros from commit 8290459 with no producer JSON. The 260 figure cannot be reconstructed from any artifact in `MAGeomHerd/results/`. | Producer-backed paired-bootstrap differences against four named comparators (§1.1). |
| "GeomHerd outperforms baselines on lead time" (unconditional) | Conflates conditional-on-firing comparison (where GeomHerd wins) with overall recall (where it does not). | Explicit "conditional on firing" framing throughout abstract and §5.3. |
| "GeomHerd is a forward-looking herding detector" (without sparsity caveat) | The 11.7% recall on supercriticals is a load-bearing number; abstract must not hide it. | Limitations paragraph explicit about sparsity. Profile column in Table 2. |
| "40-step earlier than price-correlation signals" (V_eff vs price corr.) | Citation of `compute_veff_kappa_xcorr.py` output but the +40 number is from the v2 dropped-claim batch. | V_eff framing is preserved as the lightweight NLP-side detector; the +40 cross-correlation peak-lag claim has been kept in the abstract draft as collaborator-suggested but is wrapped in language ("agent-level volatility signals emerge earlier") that does not commit to a specific step-count until Sprint 2 V_eff/κ̄ x-corr producer is online. |

---

## §5 · How to add a new claim

1. Identify the producer JSON path (or create one).
2. Add a `\newcommand` macro at the top of `main.tex` referencing this file.
3. Add a row to §1 of this file.
4. The CI script `tools/check_data_sheet.py` (Sprint 2) will lint the
   paper for any number not registered here.

---

## §6 · v3 changelog

- Added §2.1 contagion-channel detector pending macros (β_- detector).
- Added §2.4 critical-slowing-down sanity check producer.
- Added §2.5 7-axis evaluation panel mapping.
- Added §2.6 calibration sweep producer.
- Added §2.7 LSV trade-flow row producer.
- Added §2.8 Jiang 2023 PP-curvature row producer.
- §4: explicit dropped-claims registry from collaborator abstract reconciliation.
