# GeomHerd — Remaining Model-Training Work

**Date:** 2026-05-02
**Scope:** Compute / model-training tasks remaining to reach NeurIPS 2026 camera-ready.
**Status of upstream work:** Sprint 1.5c **closed** (CWS headline `Δ = 260 [40, 380]`, n_paired = 24). Sprint 3 **closed** (all five tasks under `MAGeomHerd/results/sprint_3/T*/` have `summary.json` files).

Two compute layers remain: **Sprint 2** (5 priorities) and **Sprint 4** (4 tasks). Sprint 2 must close before Sprint 4 starts.

---

## Sprint 2 — long-running compute, kick off now

**Entry point:** `bash sprint2/run_sprint2_all.sh`
**Total wall-clock:** ~90 min with A‖B‖C‖D parallel, E sequenced last.

| ID | Task | Type | Section / artefact it unblocks | Why necessary | Wall-clock | LLM tokens |
|---|---|---|---|---|---|---|
| **2A** | CTZ Path A — continuous spins | ABM simulation + κ̄_OR diagnostic re-run, 80 seeds × 5 κ levels | §4.4 row 2; the 2nd-ABM corroboration that strengthens §4.1 framing from "one ABM" to "two ABMs"; macros `\deltaCTZ`, `\deltaCTZci` in `main.tex` | Closes the §4.1 "≥ 2 ABMs" commitment per §4 decision rule. If skipped, §4.1 phrasing has to be weakened to "co-localized lead time on CWS only". | ~35 min | 0 |
| **2B** | LLM-agent event-detection fix + cache replay | LLM-agent ABM (replays cached responses; runs `patch_llm_tau_star.py` then `E1_path_a_runner.py`) | §4.4 row 3; macros `\deltaLLM`, `\deltaLLMci`; substrate-richness claim in (C3) | Sprint 1's LLM-agent run had `event_t = skip_initial = 100` on every trajectory (bug). Fix is written; needs to be wired and re-run. The 496-prompt cache makes this near-zero $. | ~25 min | **~$0** (cache hits on all 496 prompts; cold replay would cost ~$10–15 / ~1M tokens) |
| **2C** | Vicsek out-of-domain | Vicsek flocking ABM, η-noise sweep, AUROC vs ABM headline | App C (`fig6_vicsek.png`), G4 decision gate, macros `\aurocVicsek`, `\aurocVicsekCI` | Currently `[ASSUMED]` (AUROC 0.78). G4 is **provisional pass** until this lands. If it fails, the Vicsek paragraph drops out of §4.4 main text and lives in App C only. | ~20 min | 0 |
| **2D** | 13F retrospective | Real-data ingest (SEC EDGAR 13F) + fund co-holding agent graph + κ̄_OR on real data | App G qualitative panel (`fig7_realdata_panel.png`) | Doc explicitly bans main-text claims from this — purely a qualitative appendix figure for credibility. Already coded; needs warm cache or 45 min cold ingest. | ~10 min warm / ~45 min cold | 0 |
| **2E** | Aggregate + sync | Runs `sprint2/05_aggregate/update_data_md.py` and `update_main_tex_macros.py` | All `[ASSUMED]` rows in `data.md`; all `\sprintTwo{}` and `\TBD` macros in `main.tex`; §4.4 cross-substrate transfer table | Strips placeholders from manuscript — without 2E, the paper still has gray "PENDING" boxes in §4.4 and TBDs in macros even after 2A–D produce numbers. | ~2 min | 0 |

**Dependencies:** A, B, C, D are mutually independent. E waits for A+B+C+D summaries to land.

---

## Sprint 4 — post-aggregation, after Sprint 2 closes

**Entry point:** `bash sprint4/run_sprint4_all.sh`
**Total wall-clock:** ~3 h end-to-end (long-pole = S1).

| ID | Task | Type | Section / artefact it unblocks | Why necessary | Wall-clock | LLM tokens |
|---|---|---|---|---|---|---|
| **4S1** | App E sensitivity sweeps | Compute — 4 dims × 3 levels × 20 seeds × 3 substrates ≈ 720 runs over (N ∈ {200, 500, 1000}, T_w ∈ {80, 120, 160}, CWS σ ∈ {0.05, 0.1, 0.2}, θ_LLM ∈ {0.3, 0.5, 0.7}) | App E (`fig_appE_sensitivity.png`); reviewer-defense robustness claim | NeurIPS reviewers will ask "is the 260-step Δ a property of the κ value or a property of population size / window length / noise?". Without this, App E is empty. **Long-pole task of the entire roadmap.** | **~3 h** (or ~1.5 h if descoped to 2 of 4 sweep dims) | **Non-trivial.** The θ_LLM dimension changes Bedrock temperature → cache misses on every prompt at the new temps. Estimate: 20 seeds × 3 new θ_LLM × ~150 prompts/seed ≈ 9k fresh calls ≈ **0.5–1.5M tokens, ~$8–25** depending on context length. The other three sweep dimensions (N, T_w, σ) are CWS-only ⇒ 0 LLM tokens. |
| **4S2** | §4.3 cross-substrate forecasting | Re-run E3 forecasting head (AdaLN-Zero + frozen Kronos tokenizer) on CTZ and LLM substrates | §4.3 generality; expands Table 2 from "CWS-only" to "all three substrates" | Currently the G3 forecasting result is realized only on CWS. With 2A and 2B done, re-pointing the runner is mechanical but compute-bound on CWS-equivalent re-runs of 7 baselines × 2 new substrates. | ~45 min | Some — LLM substrate part of S2 will hit cache for prompt-level calls (covered by 2B's cache extension); ABM substrates are 0 |
| **4S3** | App H geometry diagnostics | Per-substrate diagnostic-health table: κ̄_OR variance contribution, V_eff PSD-ness, mass-flux conservation residual | App H | Cross-substrate sanity table that reviewers will scan before believing §4.4. Mechanical once 2A+2B land. | ~30 min | 0 |
| **4S4** | Camera-ready polish | (a) Strip remaining `[ASSUMED]` markers from `data.md`; (b) drop `\sprintTwo{}` / `\TBD` macros from `main.tex`; (c) generate Docker tag + config-hash + env-dump (reproducibility kit); (d) final figure pass | All §4.4 prose; reproducibility statement; submission packaging | The paper does not become camera-ready until (a)–(d) are done. S4 is the merge / hand-off step. | ~20 min | 0 |

**Dependencies:** S2 and S3 can run in parallel (both need 2A+2B). S1 is independent of S2/S3 but has the longest wall-clock. S4 waits for all three.

---

## Combined budget summary

| Sprint | Wall-clock | LLM tokens | Critical-path blocker |
|---|---|---|---|
| Sprint 2 (A‖B‖C‖D → E) | ~90 min | ~0 (cache covers it) | Until done: §4.4 has gray pending blocks; G1 is "1 ABM only"; G4 is provisional |
| Sprint 4 (S1‖S2‖S3 → S4) | ~3 h | ~0.5–1.5M (S1 θ_LLM dimension only) | Until done: App E and App H are stubs; reproducibility kit not generated |
| **Total to camera-ready** | **~4.5 h** wall-clock if pipelined per `kickstart/kickstart.sh` | ~$8–25 of Bedrock spend | — |

---

## What is **not** model-training work (called out for clarity)

These appear in `doc.md §18` sprint plan but are documentation / proof / packaging tasks, not compute:

- **T1.x** — NeurIPS document class wiring, intro draft, abstract draft, banned-word audit (writing).
- **T3.1** — Proposition 1 tightening / full proof in App A (math).
- **T3.4** — Reproducibility-statement prose (writing — note: the *artefact* generation is part of 4S4 above).
- **T4.x** — Repo rename, rebuttal Q&A, blog draft (post-submission).

---

## Stretch / nice-to-have (not blockers)

- **G2 augmented regression on CTZ.** Realized γ_3 = −0.43, t = −10.7 on CWS already passes the t > 10σ gate; re-evaluating on CTZ is implicitly covered by 2A's per-trajectory outputs and adds robustness, but is not gated.
- **Cold-cache LLM rebuild.** If the 496-entry cache is ever invalidated, 2B becomes a ~$10–15 cost item rather than ~$0. Worth backing up `MAGeomHerd/cache/llm_responses/` before any branch surgery.

---

## Operational kickstart (from `Model_Training_Sprints_Guidance.md §6`)

```bash
# from repo root:

# 1. Sprint 2 in background
nohup bash sprint2/run_sprint2_all.sh > /tmp/sprint2.log 2>&1 &
echo "sprint 2 pid: $!" >> /tmp/kickstart.pids

# 2. (Sprint 3 is already closed — skip the parallel-3 block from the original kickstart.)

# 3. When you see "Sprint 2 complete (E aggregator success)" in /tmp/sprint2.log:
nohup bash sprint4/run_sprint4_all.sh > /tmp/sprint4.log 2>&1 &
```

Or, single-command equivalent that polls Sprint 2 and chains Sprint 4 automatically:

```bash
bash kickstart/kickstart.sh
```

Each sprint runner is idempotent — re-running a priority that already produced its `summary.json` is a no-op.
