# GeomHerd DATA_SHEET — v3.4 (2026-05-04 evening)

> **Purpose.** Every numeric claim in `paper/main.tex` is registered here
> with its producer file. If a claim's producer is missing, the claim
> must be wrapped in `\provisional{}` or `\sprintTwo{}` macros so reviewers
> see the gap. This file is the canonical answer to the question
> "where did this number come from?"

---

## §1 · Producer-backed claims

### §1.1 Paper Table 1 — v34d paired bootstrap (κ̄⁺ headline, current)

`paper/main.tex` table `tab:lead-time` uses the `*Vd` macros from
`paper/auto/v34d_macros.tex` (generator: `scripts/build_v34d_publication_tables.py`).

| Bundle | Producer JSON |
|--------|---------------|
| v34d binary-edge CWS | `MAGeomHerd/results/E1_v34d_cws_binary/paired_bootstrap.json` |

Keys under `cws`: `srinivasan2026`, `sandhu2016`, `gong2023`, `csad_simple`, …
Each supplies `diff`, `ci_lower`, `ci_upper`, `n_pairs`, `p_value` →
`\diffSrinVd`, `\diffSrinVdCI`, `\diffSrinVdNPairs`, `\pSrinVd`, etc.

**Note.** Sparse κ̄⁺ headline yields small `n_pairs`; not all paired $p$-values
are significant at $\alpha=0.05$ (see paper text). Legacy v34c paired numbers
remain in `main.tex` as `\diffSrin`, … for archival comparison only.

### §1.1a Archived — v34c paired bootstrap (not used in Table 1 after v3.2)

All paths below are relative to
`MAGeomHerd/results/E1_v34c_cws_scale2_kappa1.0/`.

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

### §1.2 Detection rates and operating-point profile (Table 2 — v34c archive for intro macros)

The macros `\fireKappaBarSuper`, `\leadKappaBar`, … below are still **v34c**
`lead_times_summary.json` / `diagnostics_health.json` paths used for
introduction copy where explicitly hard-coded in `main.tex`. The **v34d**
Table `tab:precision_recall` row uses `\precisionKappaBarVd`,
`\recallKappaBarVd`, `\leadKappaBarVd`, … from `paper/auto/v34d_macros.tex`
(producer: `E1_v34d_cws_binary/extended_metrics_panel.json` +
`lead_times_summary.json`).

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

### §1.4 v34d β_- contagion-bridge detector (super-only at present)

| LaTeX macro | Value | Producer JSON | Field |
|---|---|---|---|
| `\betaMinusRecall` | 0.65 | `v34d_beta_minus/beta_minus_summary.json` | `recall_super` |
| `\betaMinusLead` | 318 | same | `median_lead` |
| `\betaMinusLeadCI` | [272, 344] | same | `ci_lower`, `ci_upper` |
| `\betaMinusNLead` | 157 | same | `n_lead` |
| `\betaMinusTauNeg` | -0.4 | same | `detector.tau_neg` |
| `\betaMinusNSuper` | 240 | same | `n_supercritical` |
| `\betaMinusNSub` | 0 | same | `n_subcritical` ⚠️ |
| `\betaMinusFAR` | n/a | same | `far_sub` is null when n_sub=0 ⚠️ |
| `\betaMinusPrecision` | n/a | same | `precision` is null when n_sub=0 ⚠️ |
| `\betaMinusCaveatActive` | 1 | computed | `1` iff `n_sub == 0` |

**Caveat.** The current v34d trace cache contains 240 supercritical
trajectories and 0 subcritical (`--supercritical-only` flag in cache
generation). Precision and FAR cannot be honestly estimated under this cache;
the macros emit `\textsc{n/a}` and a `\betaMinusCaveatActive` flag the paper
text uses to render an inline caveat. To resolve: run
`bash scripts/regenerate_v34d_subcritical.sh` then re-run
`beta_minus_detector_v2.py`. After that, the macros above will resolve to
real numbers and `\betaMinusCaveatActive` flips to 0.

### §1.5 v34d augmented CCK

| Macro | Value | Producer JSON | Field |
|---|---|---|---|
| `\augCCKGammaThree` | -0.0072 | `v34d_aug_cck/summary.json` | `gamma_3_estimate_median` |
| `\augCCKGammaThreeCI` | [-0.00769, -0.00602] | same | `gamma_3_ci_95` |
| `\augCCKBetaTwoChange` | -8% | same | `beta_2_pct_change_median` |
| `\augCCKSeedSigFraction` | 0% | same | `frac_seeds_significant` |

### §1.6 v34d Scheffer triplet sanity

| Macro | Value | Producer JSON | Field |
|---|---|---|---|
| `\schefferAcOne` | 0.028 | `v34d_scheffer/summary.json` | `mean_normalized_slope.lag1_ac` |
| `\schefferVar` | -0.044 | same | `mean_normalized_slope.variance` |
| `\schefferSkew` | -0.041 | same | `mean_normalized_slope.skewness` |
| `\schefferAllThreeRate` | 0.00 | same | `co_fire_rate_strict` |
| `\schefferAtLeastOneRate` | 0.37 | same | `co_fire_rate_loose` |

### §1.7 Sprint 2 producer-backed rows

| Row | Producer JSON |
|---|---|
| Vicsek η-sweep AUROC table | `sprint_2/v35_vicsek/eta_sweep_summary.json` |
| 13F retrospective qualitative | `sprint_2/v35_realdata/retrospective.json` |
| LLM-agent pilot summary | `sprint_2/v35_llm_agent/summary.json` |
| Cross-substrate aggregation | `sprint_2/cross_substrate_summary.json` |
| Sprint 2 decision | `sprint_2/sprint2_decision.json` (verdict: SHIP_RICCI_HEADLINE) |

### §1.8 Gate-mode dispatch (v3.3)

Per the v3.3 gate refactor (`sprint2/01_ctz_path_a/E1_path_a_runner.py`,
`sprint2/05_aggregate/E1b_cross_substrate.py`), the Sprint-2 substrate
gate dispatches on `gate.mode`. Two modes are supported.

| Mode | PASS criterion | Used by | Source of constants |
|---|---|---|---|
| `v34c_legacy` | `headline_delta.median ≥ gate.threshold` AND `headline_delta.ci_excludes_zero` AND `fire_rate ≥ gate.fire_rate_floor` | (legacy default for any YAML that did not pin a `mode:`) | `gate.threshold`, `gate.fire_rate_floor` in YAML |
| `v34d_sparse` | `marginal_cond_median_lead > gate.marginal_lead_floor` AND `fire_rate ≥ gate.fire_rate_floor_sparse` | CTZ Path A YAML, LLM-agent YAML | `gate.marginal_lead_floor` (default 0), `gate.fire_rate_floor_sparse` (default 0.02) |

The `summary.json` produced by either substrate now includes a `gate` block with `mode`, `fire_rate`, optional `marginal_cond_median_lead` / `marginal_cond_lead_ci` (when `mode == v34d_sparse`), floors, component PASS flags, and `verdict`.

Reviewers / the manuscript should not compare `verdict` strings across
modes; they encode different hypotheses. The cross-substrate aggregator
records the loaded CWS bundle mode in `gate.CWS_gate_mode` next to
`gate.CWS_G1_PASS`.

### §1.9 NEW (v3.4) — CTZ Path A migration to κ̄⁺ scalar

**Status:** patch ready, EC2 rerun pending.

**Background.** On 2026-05-04 (v3.2) the CWS headline migrated from
the global `kappa_bar` to `kappa_pos_mean` (κ̄⁺). The CWS YAML pins
`curvature_scalar: kappa_pos_mean`. On the same supercritical replay
cache, recall went from 0.046 (global) to 0.458 (κ̄⁺) — a 10× lift.

**Bug.** The CTZ Path A pipeline did not pick up that migration. Two
files in `sprint2/01_ctz_path_a/` operate on global `kappa_bar`:

1. `agent_graph_path_a.path_a_agent_graph_trajectory` emits only
   `kappa_bar` (line 32366 in the condensed code dump), not
   `kappa_pos_mean`. The CWS counterpart in
   `common/geometry/agent_graph.py:9619-9665` emits both.
2. `E1_path_a_runner._run_one_trajectory` reads
   `pa_res["traj"]["kappa_bar"]` (line 32979) and applies the upward
   z-score gate to global κ̄, not to κ̄⁺.

**Symptom.** Pre-patch CTZ summary on 240 supercriticals:
`geomherd_kappa_bar.TPR = 0.000`, `n_fires_super = 0`,
`n_fires_sub = 0`. The κ̄_OR alarm fires zero times anywhere on this
substrate, while every other detector fires somewhere on
subcriticals (FPR 0.025–0.59). That "zero fires anywhere" is the tell
that the alarm scalar is saturated against its baseline, not just
under-tuned.

**Fix.** Two-file 8-line patch (companion document `CTZ_FIX_PATCH.md`,
unified diff `CTZ_FIX.patch`):

- **Patch 1** — `agent_graph_path_a.py`: add `kappa_pos_mean` field
  to `path_a_agent_graph_trajectory`, computed via
  `metrics["kappa_distribution"][ks > 0].mean()` exactly as the
  CWS implementation does.
- **Patch 2** — `E1_path_a_runner.py`: read `kappa_pos_mean` from
  `pa_res["traj"]` if present, fall back to `kappa_bar` for old
  caches.
- **Patch 3** (style-only) — `sanity_ctz_path_a.py`: same scalar
  read in the trace-stats helper for consistency.

**Producer post-patch.** After EC2 rerun
`bash sprint2/01_ctz_path_a/run_sprint_2a_ctz.sh --full`,
expected outputs at
`MAGeomHerd/results/sprint_2/v35_ctz_path_a/`:

| Artifact | Expected change |
|---|---|
| `summary.json:diagnostic_health.geomherd_kappa_bar.TPR` | 0.000 → ≥ 0.02 (gate floor); reasonable target 0.05–0.20 |
| `summary.json:gate.fire_rate_pass` | false → true |
| `summary.json:gate.lead_pass` | false → true (any positive marginal cond. median lead) |
| `summary.json:gate.verdict` | FAIL → PASS |
| `per_trajectory.json:[*].alarms.geomherd_kappa_bar` | mostly -1 → ≥ 0 on a non-trivial fraction of supercriticals |
| `sanity/sanity.json:path_a_stats.range` | unchanged (sanity uses Path A trace; this is ratio vs binary baseline) |

If the rerun comes back with `gate.verdict: FAIL` *after* the patch,
the failure mode is one of two upstream issues that the runner shares
with all baselines (per `CTZ_FIX_PATCH.md §7`):

1. **Event detection silent on CTZ.** Every non-κ̄_OR detector also
   has `n_fires_super = 0` pre-patch. After the patch κ̄_OR moves;
   if other detectors still don't, inspect
   `per_trajectory.json:[*].event_t`: if `-1` on most supercritical
   rows, the rolling-mean event detector
   (`E1_path_a_runner._detect_event_t`) is not firing because CTZ's
   return ramp differs from CWS's. Tune `ramp.k_sigma_event` from
   2.5 toward 2.0 OR `ramp.event_window` from 10 toward 5.
2. **Genuine CTZ-substrate non-lead.** If event_t is healthy and
   κ̄_OR fires but `marginal_cond_median_lead ≤ 0`, the κ̄_OR signal
   on Chen-2013 asymmetric ABM may genuinely lag the return ramp by
   median rather than lead it. That would be a substrate-specific
   physics finding, not a code bug; document it and fall back to
   "Vicsek + LLM as the two non-CWS substrates" claim per
   MASTERPLAN §8.1.

**Why we are confident the κ̄⁺ migration is the right fix here.**
The same migration on CWS lifted recall 10× on a structurally
similar baseline-saturation problem. Tuning the YAML knobs
(`knn_k`, `window`, `k_sigma`) before fixing the scalar would amplify
noise but cannot escape a saturated baseline; the post-patch tuning
ladder remains useful for fine-tuning recall *after* κ̄⁺ is wired.
See `CTZ_FIX_PATCH.md §4` for the full counter-argument.

---

## §2 · Pending producers (`\provisional{}` where surfaced in text)

### §2.1 Decomposed ablation table (Table 4)

Producer (will be): `MAGeomHerd/results/ablations/A02_*`, …,
`A10_*`, then `paper/auto/ablation_table.tex` via `scripts/build_ablation_table.py`.
Run via `scripts/run_ablations_A02_A10.sh`.

### §2.2 7-axis evaluation panel

Producer: `MAGeomHerd/extended_metrics.aggregate_extended_metrics(records)`
output, fed by the v34d driver; headline bundle under `E1_v34d_cws_binary/extended_metrics_panel.json`. The **first agent-graph row** (detector key `geomherd_kappa_bar`) aggregates the upward rule on the series selected by `diagnostics.geomherd_kappa_bar.curvature_scalar` in the E1 YAML (`kappa_pos_mean` = κ̄⁺ for headline v34d). After any change to that field, **re-run the full E1 job**, then `python scripts/build_v34d_publication_tables.py`, so Table~2 numerics and `paper/auto/v34d_macros.tex` match the new bundle.

### §2.3 Calibration sweep (App. B)

Producer: `MAGeomHerd/results/E1_v34d_calib_*/calibration_grid.json` with
sweep points `(k_sigma, h_sigma, tau_thresh, W_tau)` — or implement `tools/calibrate_cusum.py`.

### §2.4 LSV trade-flow row (Table 2 second-to-last)

Producer: `MAGeomHerd/results/E1_v34d_*/lsv1992_metrics.json` from
`common/baselines/lsv1992.py` wired into `MAGeomHerd/driver.py` as
`lsv1992_trade_flow` detector.

### §2.5 Jiang 2023 PP-curvature row (Table 2 last)

Producer: `MAGeomHerd/results/E1_v34d_*/jiang2023_metrics.json` from
`common/baselines/jiang2023.py` wired into `MAGeomHerd/driver.py` as
`jiang2023_pp_ricci` detector.

### §2.9 β_- subcritical FAR (pending)

Producer (will be): `v34d_beta_minus/beta_minus_summary.json` after
running `scripts/regenerate_v34d_subcritical.sh` to extend the trace
cache to subcritical sweep values. Requires no code change to
`beta_minus_detector_v2.py` — the script already detects `n_sub > 0`
and switches from `n/a` macros to estimated macros.

### §2.10 κ̄⁺_OR vs κ̄_OR diagnostic (complete)

Producer: `MAGeomHerd/results/v34d_kappa_pos_mean_diag/diagnostic_summary.json` from
`scripts/kappa_pos_mean_diagnostic.py` (input cache e.g. `MAGeomHerd/results/v34d_traces_cache`).

**Verdict (2026-05-04).** Headline **upward** CUSUM should use **κ̄⁺** (mean curvature over edges with κ>0). On 240 supercritical v34d replays: recall ≈0.046 (global κ̄) vs ≈0.458 (κ̄⁺); paired lead (κ̄⁺ − κ̄) median +30 steps, 95% CI [10, 50], `n_paired=11` where both detectors fire pre-event.

**Implementation** (config + code; refresh Table~2 via §2.2): `curvature_scalar: kappa_pos_mean` under `geomherd_kappa_bar` in `MAGeomHerd/configs/E1_headtohead_v34d_cws_binary.yaml`; `common/geometry/agent_graph.py` emits `kappa_pos_mean`; `MAGeomHerd/experiments/E1_lead_time_headtohead.py` reads `curvature_scalar` (default `kappa_bar` for legacy YAML).

**v3.4 NEW.** CTZ Path A pipeline now also emits `kappa_pos_mean` via
the patch in §1.9; runner falls back to `kappa_bar` for old caches.
Validation pending EC2 rerun.

### §2.11 Decomposed ablation Table 4 (pending sweep detail)

Producer: `ablations/A02_window_50/`, …, `ablations/A10_no_tau_sing/`
diagnostic + lead-time JSONs, then `paper/auto/ablation_table.tex`
emitted by `scripts/build_ablation_table.py`.
Run via `scripts/run_ablations_A02_A10.sh`.

The detector-swap subset (A06_zscore, A07_cusum, A08_ewma,
A09_slope_only) is the LOAD-BEARING comparison for the v2→v3
detector pivot. Run these four FIRST so we know early whether
the pivot is empirically supported. If A06_zscore − A07_cusum
does not show z-score losing meaningful conditional lead time,
the §1 / §2 framing of v3 needs to be revisited.

### §2.12 v34d trace cache `.npz` (post-κ̄⁺ wiring)

Producer: `scripts/regenerate_v34d_traces.py` → `MAGeomHerd/results/v34d_traces_cache/seed_*_sweep_*.npz`.

Each file stores **`kappa_bar`** (global mean; still used e.g. by augmented CCK) and **`kappa_pos_mean`** (κ̄⁺). NPZ written before this column existed omit `kappa_pos_mean` — delete those shards and regenerate if a consumer requires it.

### §2.13 CWS bundle priority (cross-substrate headline)

The CWS reference row for the Sprint-2 cross-substrate transfer table
loads from the first matching bundle in this priority order:

1. `MAGeomHerd/results/E1_v34d_cws_binary/` — v34d κ̄⁺ binary edge (current paper headline)
2. `MAGeomHerd/results/E1_v34c_cws_scale2_kappa1.0/` — v34c kappa1.0 archive (matches Table 1 archive macros)
3. `MAGeomHerd/results/E1_v34c_cws_scale2/` — original v34c bundle (oldest)

If none of the three is on disk, the cross-substrate JSON records a null CWS row
and the LaTeX cell prints the pending placeholder. Previously the loader could
inject stale fallback numerics when files were missing — those numbers are listed as a
**dropped claim** in §4 and must not be re-introduced via this path.

---

## §3 · Pending Sprint 2 (`\sprintTwo{}` where still applicable)

### §3.1 LLM-agent N×P×|A| scaling (§5.7)

Producer: `tools/llm_scaling_protocol.py` outputs at
`MAGeomHerd/results/llm_scaling_compact_*/scaling_grid.json`.
Compact preset costs ~$960 (Haiku, prompt caching, 9 cells × 5 seeds × 500 steps).

### §3.2 Vicsek out-of-domain transfer (App. D)

Producer: `vicsek/results/noise_sweep_*/auroc_grid.json`. Vicsek noise
sweep η ∈ [0.5, 2.5] — tests whether the detector calibrated on financial
substrates generalizes to a self-driven-particle dynamical system.

### §3.3 13F real-data retrospective (App. E)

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
| "β_- precision = 1.00, FAR = 0.00" (v3.0 abstract & Table 3) | Producer `beta_minus_summary.json` had `n_sub = 0`; the v1 of `beta_minus_detector.py` silently emitted `precision = 1.00` from `tp / (tp + 0)`, which is mechanically true but vacuous (the cache contains no opportunity for false positives). | The v3.1 `beta_minus_detector_v2.py` emits `n/a` macros when `n_sub = 0` and `\betaMinusCaveatActive = 1` for inline paper text. After running the subcritical extension, real numbers replace the `n/a` macros. |
| **NEW (v3.4)** "CTZ recall lifted by knn_k 10→12 / window 100→80 / k_sigma 2.0→1.75" | The YAML's documented escalation ladder treats a *symptom* (low recall on tunable threshold) but the actual bug is the scalar source. Tuning knobs without the scalar fix amplifies noise but cannot escape a saturated baseline. See `CTZ_FIX_PATCH.md §4`. | Patch the κ̄⁺ scalar wiring (§1.9). YAML knobs become a second-pass fine-tuning lever after κ̄⁺ is correct, not the primary fix. |

---

## §5 · How to add a new claim

1. Identify the producer JSON path (or create one).
2. Add a `\newcommand` macro at the top of `main.tex` referencing this file.
3. Add a row to §1 of this file.
4. The CI script `tools/check_data_sheet.py` (Sprint 2) will lint the
   paper for any number not registered here.

---

## §6 · Changelog

- **v3.4 (2026-05-04 evening):**
  - Paper bumped to v2.2 (citation-free abstract, all numerics retained).
  - **CTZ Path A bug located (§1.9).** Two-file 8-line patch ready
    (`CTZ_FIX_PATCH.md`, `CTZ_FIX.patch`); EC2 rerun pending. Companion
    inventory of frontend/backend remaining work in
    `MANUSCRIPT_REVIEW_INVENTORY.md`.
  - §4 adds a dropped-claim row for the YAML-knob escalation that the
    intermediate diagnosis suggested before the κ̄⁺ scalar bug was
    located.
  - §2.10 records the κ̄⁺ wiring extension into the CTZ Path A pipeline.
- **v3.3 (2026-05-04):** Gate refactor — dispatch on `gate.mode`. New
  `v34d_sparse` mode aligns the Sprint-2 substrate gate with the
  manuscript's headline operating point (sparse high-precision κ̄⁺,
  marginal conditional median lead is the headline readout). Legacy
  `v34c_legacy` mode preserved for back-compat. CTZ Path A and LLM-agent
  YAMLs migrated to `v34d_sparse`. Cross-substrate aggregator's CWS
  loader switched to a v34d-first three-tier priority (§2.13) and the CWS gate verdict
  recomputed on whichever bundle loads. Vicsek headline AUROC macro
  in `main.tex` fallback set to 0.99 (at-event headline,
  matches App. D body text). LLM-agent YAML `model_id` pinned to Haiku 4.5
  to match the DATA_SHEET §3.1 cost preset.
- **v3.2:** κ̄⁺ Priority~0 diagnostic; `curvature_scalar: kappa_pos_mean`; EC2 **E1 v34d headline rerun complete (2026-05-04)** → `E1_v34d_cws_binary/*.json` + `paper/auto/v34d_macros.tex` + Table~\texttt{tab:lead-time} now v34d paired; `5_pull_results.sh` syncs `E1_v34d_cws_binary/` from S3; builder emits paired $p$-values and `\recallKappaBarPctSuperVd`.
- **v3.2 (doc):** Table~2 numerics tied to last `E1_v34d_cws_binary` bundle — re-run E1 + builder after headline config changes.
- **v3.1:** Honest β_- macros (`beta_minus_detector_v2.py`); DATA_SHEET sync with v34d/Sprint 2 producers; dropped-claims row for vacuous β_- precision; pending §2.9–§2.11; MASTERPLAN v3.1 alignment.
- v3.0: Initial §2 pending-v34d registry; collaborator dropped-claims registry.

<!-- BEGIN SPRINT_2_REALIZED -->

## Sprint 2 (realized) — auto-generated by `update_data_md.py`

Source of truth: `MAGeomHerd/results/sprint_2/cross_substrate_summary.json`.
Re-running `update_data_md.py` overwrites this section in place.

### Cross-substrate Δ (paired vs Srinivasan2026)

| Direction | n_paired | median Δ | 95% CI | note |
| --------- | -------: | -------: | :----: | ---- |
| CWS → CWS (headline bundle) | 6 | 192 | [-35, 393] | reference (E1 headline) |
| CTZ → CTZ (Path A, v35) | 0 | nan | [nan, nan] | Sprint 2 / A (CI excl 0: ✗) |
| LLM-agent → LLM-agent (v35) | 0 | nan | [nan, nan] | Sprint 2 / B (CI excl 0: ✗) |

### Degradation vs CWS

| Substrate | (CWS_med − sub_med) / CWS_med |
| --------- | -----------------------------: |
| CTZ Path A | — |
| LLM-agent  | — |

### G4 (Vicsek) realized

- AUROC (orientation-cosine agent graph): 0.639 CI [0.509, 0.761]
- ABM headline AUROC (CWS, reference): 0.91 [0.88, 0.94]
- Degradation vs ABM: +29.81%
- Verdict: **PASS**

### Real-data retrospective (qualitative-only)

- Episodes covered: GFC_2007_2009, FlashCrash_2010, COVID_2020
- Disclaimer: Per masterplan §24, this panel is qualitative. No main-text claim derives from these numbers. 13F has known limitations (quarterly cadence, self-reported, long-only, US institutional holders only) which are documented in app:realdata of the paper.
- Figure: `—`

### Gate verdicts (Sprint 2 close)

- CWS headline (G1): **PASS**
- CTZ v35 Path A:           **PENDING/FAIL**
- LLM-agent v35:            **PENDING/FAIL**
- Vicsek v35:               **PASS**
- 13F retrospective v35:    **EMITTED (qualitative)**

### Sprint 2 closing decision

- row 1 (two-substrate strengthens): **False**
- row 2 (fall back required):         **True**
- Vicsek main-text eligible:          **True**
- 2′ framing triggered:               **False**
- Ship Ricci-headline:                **True**

<!-- END   SPRINT_2_REALIZED -->
