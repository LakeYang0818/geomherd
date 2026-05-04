# GeomHerd v3.1 — closeout matrix and finalization runbook

> Comprehensive list of every remaining item, status, producer, and time estimate.
> Items are grouped by what *blocks* what. Run preflight script (see end) to
> get a current snapshot of what's done vs TBD on your tree.

---

## TL;DR — what "done" looks like

The paper is done when ALL of the following are true:

1. `paper/main.tex` has no `\textit{TBD}`, `\provisional{}`, `\sprintTwo{}`, `[ASSUMED]`, or `\textsc{n/a}` markers — except inside explicitly-deferred-to-followup callouts in the appendix.
2. Every `\newcommand` macro reference in `main.tex` resolves to a value emitted by an `auto/*.tex` macros file.
3. Every `auto/*.tex` macros file is reproducible by a single command from a producer JSON on disk.
4. `MASTERPLAN.md` and `DATA_SHEET.md` agree with the contents of `MAGeomHerd/results/`.
5. `scripts/preflight_check.py` returns exit code 0.

If you can't produce a chain from a paper claim back to a JSON without a manual step, that claim is not yet shippable.

---

## The closeout matrix

Legend:
- ✅ = on disk, producer-backed
- ⏳ = pending (compute or code change needed)
- 📝 = manuscript text edit (no compute)
- ⚠️ = caveat / honest deferral (will not run in this paper)

### Tier 1 — load-bearing for the headline claim

| # | Item | Status | Producer | Time | Blocks |
|---|---|---|---|---|---|
| T1.1 | κ̄⁺_OR vs κ̄_OR Priority 0 diagnostic | ⏳ | `scripts/kappa_pos_mean_diagnostic.py` (delivered T-3 turns) | 30-90 min | Decides Table 3 row 1 + abstract |
| T1.2 | β⁻ subcritical extension | ⏳ | `scripts/regenerate_v34d_subcritical.sh` + `beta_minus_detector_v2.py` (T-3 turns) | 30-50 min + 30 sec | Honest β⁻ FAR/precision in Table 3 + abstract |
| T1.3 | Decomposed ablation Table 4 (A02-A10) | ⏳ | `scripts/run_ablations_A02_A10.sh` then `build_ablation_table.py` | 6-10 hr overnight | Table 4 + §7 v2→v3 detector pivot defense |
| T1.4 | Sprint 2 errors fixed | ⏳ | `scripts/apply_sprint2_fixes.py` (T-1 turn) | 10 sec apply + 25 min re-run | Vicsek aggregator, 13F ingest, cross-substrate aggregator |
| T1.5 | Vicsek rescore from `at_event` | ⏳ | `scripts/vicsek_rescore.py` (T-2 turns) | 30 sec | App. D + Table 5 row 1 |

### Tier 2 — defensible-weakness paragraphs (no compute)

| # | Item | Status | Producer | Time | Blocks |
|---|---|---|---|---|---|
| T2.1 | §6.2 paragraph: AUROC=0.41 is structural, not a failure | 📝 | Patch 3 of `manuscript_patches.md` (T-3 turns) | 5 min | Anticipates reviewer Q1 |
| T2.2 | §6.6 sentence: 0% individual seed sig is structural | 📝 | Patch 6 of `manuscript_patches.md` | 5 min | Anticipates reviewer Q2 |
| T2.3 | §3 paragraph: event-at-peak vs event-at-onset | 📝 | Patch 7 of `manuscript_patches.md` | 5 min | Anticipates reviewer Q3 |
| T2.4 | App. C cosine inversion | 📝 | Patch 5 of `manuscript_patches.md` | 5 min | Reviewer reads "headline invariant" → empirically wrong |
| T2.5 | §6.5 CTZ honest deferral | 📝 | Patch 4 of `manuscript_patches.md` | 10 min | Reviewer reads "PENDING SPRINT 2" → must change |
| T2.6 | Conclusion β⁻ honesty paragraph | 📝 | Patch 8 of `manuscript_patches.md` | 5 min | Vacuous precision=1.00 → honest |
| T2.7 | Abstract β⁻ caveat | 📝 | Patch 1 of `manuscript_patches.md` | 5 min | Vacuous numbers in abstract |

### Tier 3 — appendix prose backed by existing data

| # | Item | Status | Producer | Time | Blocks |
|---|---|---|---|---|---|
| T3.1 | App. D Vicsek text | 📝 | Part 1 of `app_D_vicsek_patches.md` (T-2 turns) | 10 min | App. D fully populated |
| T3.2 | App. E 13F retrospective text | ⏳ + 📝 | Sprint 2 D fix → write App. E from `v35_realdata/retrospective.json` | 15 min | App. E populated |
| T3.3 | App. B operating-point sweep | ⏳ | `scripts/calibrate_cusum.py` (delivered THIS turn) | 30 min compute + 15 min text | App. B populated |
| T3.4 | Fig 4 β⁻ trace plot | ⏳ | needs new plot script | 30 min | Visual evidence of β⁻ mechanism |

### Tier 4 — deferred to follow-on (honest in this paper)

| # | Item | Status | Producer | Time | Blocks |
|---|---|---|---|---|---|
| T4.1 | CTZ Path A full head-to-head | ⚠️ deferred | `sprint2/01_ctz_path_a/` — sanity passed | 4-6 hr if completed | §6.5 reads as deferral, not blocker |
| T4.2 | LLM-agent N×P×|A| compact grid | ⚠️ deferred | $960 Bedrock — out of scope this paper | 1 day compute | §6.5 LLM-agent paragraph stays at "pilot" level |
| T4.3 | Tessera 2026 regularized AA-MI | ⚠️ footnote | code change to `aa_mi_snapshot` (Miller-Madow correction) | 2 hr to implement + 1 hr re-run | Table 3 Tessera row footnote stays as "degenerate=True under unregularized estimator" |
| T4.4 | β⁻ held-out OOS replay (fresh seeds) | ⚠️ optional | re-run `regenerate_v34d_traces.py` with seed offset | 2 hr | App. F.2 reads as in-sample only |

### Tier 5 — bookkeeping (do last, verify everything else first)

| # | Item | Status | Producer | Time | Blocks |
|---|---|---|---|---|---|
| T5.1 | MASTERPLAN.md sync to disk | 📝 | `paper_patches/docs_sync_patches.md` Section A (T-3 turns) | 15 min | Internal consistency |
| T5.2 | DATA_SHEET.md sync to disk | 📝 | `paper_patches/docs_sync_patches.md` Section B | 15 min | Internal consistency |
| T5.3 | Strip `\provisional{}` and `\sprintTwo{}` wrappers | 📝 | grep + manual review | 30 min | Final pass |
| T5.4 | Regenerate all `paper/auto/*.tex` macros | ⏳ | run all macro emitters once at end | 2 min | Final consistency |
| T5.5 | PDF rebuild and full read-through | 📝 | `latexmk -pdf paper/main.tex` + manual proof | 90 min | Camera-ready |

---

## Critical-path timeline

This is the minimum time-to-done assuming you parallelize where possible. Most steps are independent except where noted.

### Hour 0-1 — apply patches and start long runs

```bash
# Apply Sprint 2 fixes locally
cd /Users/lakeyang/Desktop/lake_projects/geom-herd-traders-1
python scripts/apply_sprint2_fixes.py

# Verify everything (this script tells you what's still TBD)
python scripts/preflight_check.py

# Re-sync to EC2 and re-launch Sprint 2 (background)
bash cloud/laptop/2_sync_to_cloud.sh
bash cloud/laptop/3_launch.sh

# Start Priority 0 (κ̄⁺_OR diagnostic) on laptop in parallel — this is critical
python scripts/kappa_pos_mean_diagnostic.py \
    --cache-root MAGeomHerd/results/v34d_traces_cache \
    --out-dir   MAGeomHerd/results/v34d_kappa_pos_mean_diag &

# Start β⁻ subcritical extension in parallel (different cache files, doesn't conflict)
bash scripts/regenerate_v34d_subcritical.sh &

# Wait for Priority 0 to finish (~30-90 min)
wait
```

### Hour 1-2 — decide based on Priority 0 result

Three cases:

**Case A** (κ̄⁺_OR strictly better, paired Δ CI > 0):
- Switch headline detector. Re-run E1_v34d_cws_binary with `cusum_kappa_pos_up` as primary detector (~3-4 hours on EC2).
- Update Table 3 row 1 from new run's `extended_metrics_panel.json`.

**Case B** (κ̄⁺_OR ≈ κ̄_OR):
- Keep κ̄_OR as headline. Re-write §4.2 to soften the sign-decomposition claim ("the global mean works as well as the positive subset; we keep the global mean for simplicity").

**Case C** (κ̄⁺_OR worse):
- Re-center the abstract on β⁻. The paper's main contribution becomes the contagion-bridge detector; κ̄_OR becomes a complementary signal. Significant manuscript rewrite (~half day).

### Hour 1-10 — overnight ablation sweep

In parallel with the above:
```bash
# Run on EC2 — uses fixed module path (E5 patch)
bash scripts/run_ablations_A02_A10.sh
```

Order: A06_zscore → A07_cusum → A08_ewma → A09_slope_only → A02-A05 + A10. The first four are load-bearing for the v3 detector pivot; if A06_zscore vs A07_cusum doesn't show z-score losing meaningful lead, abort and revisit §7.

### Hour 1-2 (parallel) — App. B calibration sweep

```bash
# scripts/calibrate_cusum.py uses cached v34d traces, doesn't need new sims
python scripts/calibrate_cusum.py \
    --cache-root MAGeomHerd/results/v34d_traces_cache \
    --out-dir   MAGeomHerd/results/v34d_calibration_sweep \
    --tex-out   paper/auto/calibration_sweep.tex
```

### Hour 2-3 — Vicsek + 13F downstream

Once Sprint 2 re-run completes:
```bash
# Vicsek rescore — already proven to give AUROC=0.99
python scripts/vicsek_rescore.py \
    --per-traj-json MAGeomHerd/results/sprint_2/v35_vicsek/per_trajectory.json \
    --out-dir       MAGeomHerd/results/sprint_2/v35_vicsek_rescore

# Cross-substrate aggregator (E4 patch unblocked this)
python -m sprint2.05_aggregate.E1b_cross_substrate \
    --out-dir MAGeomHerd/results/sprint_2

# Append Sprint 2 macros to main.tex
cat MAGeomHerd/results/sprint_2/main_tex_macros_patch.tex >> paper/main.tex
# (or apply via the existing update_main_tex_macros.py script)
```

### Hour 3-4 — manuscript edits (no compute)

Apply all 8 patches from `manuscript_patches.md` (T-3 turns) — abstract, Table 3 footnote, App. C, §6.5, §6.2, §6.6, §3, conclusion. ~30 minutes total.

Apply App. D rewrite from `app_D_vicsek_patches.md` (T-2 turns).

### Hour overnight (~hour 10+) — ablations complete

```bash
# Once ablation sweep finishes
python scripts/build_ablation_table.py \
    --headline-dir   MAGeomHerd/results/E1_v34d_cws_binary \
    --ablations-root MAGeomHerd/results/ablations \
    --manifest       MAGeomHerd/configs/ablations/_manifest.json \
    --out-file       paper/auto/ablation_table.tex

# Verify Table 4 has no \textit{TBD}
grep -c "TBD" paper/auto/ablation_table.tex
# expected: 0
```

### Hour 11-12 — final pass

```bash
# Run preflight again — should be all green now
python scripts/preflight_check.py

# Sync MASTERPLAN.md and DATA_SHEET.md per docs_sync_patches.md
# (manual edits, ~30 min)

# Strip remaining provisional/sprintTwo wrappers
grep -rn "provisional{\|sprintTwo{\|\\[ASSUMED\\]" paper/

# Build PDF
cd paper && latexmk -pdf main.tex

# Read-through pass
```

**Total wall-clock: ~12 hours, mostly overnight ablation. Manual work: ~3-4 hours.**

---

## What gets cut

Items in Tier 4 stay deferred. Each has a one-sentence honest paragraph in the appropriate appendix:

- **CTZ**: "The Chen-Zheng-Tan order-book substrate has been instantiated and a sanity check confirms the agent-graph pipeline runs end-to-end on it; the full head-to-head against price-correlation baselines is deferred to a follow-on benchmarking note." (Patch 4, manuscript_patches.md)

- **LLM-agent compact grid**: "A pilot replay confirms that the agent-graph signal survives the move from numerical to LLM-driven action streams; the N × P × |A| compact grid is deferred to a follow-on note as it requires a budgeted Bedrock run." (App. G or footnote in §6.5)

- **Tessera regularized**: keep the existing footnote — "Tessera 2026 reports degenerate=True under the unregularized AA-MI estimator on this substrate; a regularized variant (Miller-Madow correction) is implemented in `common/baselines/tessera2026_regularized.py` and reported as a robustness check in App. F.3." If you don't have time to implement, drop the Tessera row from Table 3 and move it to "comparison with concurrent work" in Related Work.

- **β⁻ held-out OOS**: keep §F.2 as in-sample only with a sentence noting that "out-of-sample evaluation on a fresh replay generated with unseen seeds is left to follow-on work".

These four deferrals are honest about what wasn't done. They do not weaken the paper — they make it more credible.

---

## Definition of done — checklist

- [ ] `python scripts/preflight_check.py` returns exit 0
- [ ] `grep -c TBD paper/auto/*.tex` returns 0 for every file
- [ ] `grep "provisional{\\|sprintTwo{\\|\\[ASSUMED\\]" paper/main.tex` returns nothing
- [ ] `paper/main.tex` builds with `latexmk -pdf` without warnings about undefined macros
- [ ] Abstract numbers all match producer JSONs
- [ ] Table 3 has β⁻ row resolving to honest values (not vacuous 1.00 / 0.00)
- [ ] Table 4 has no TBD cells (or cells noted as "deferred" with explanation)
- [ ] Table 5 cross-substrate has Vicsek = 0.99 (rescored), not 0.64
- [ ] App. D Vicsek text matches new AUROC
- [ ] App. C cosine ablation framing inverted (cosine breaks signal → validates binary)
- [ ] §6.5 has no "PENDING SPRINT 2"
- [ ] §6.2 has the AUROC=0.41 footnote/paragraph
- [ ] §3 has the event-at-peak remark
- [ ] §6.6 has the 0% individual seed sig disclaimer
- [ ] MASTERPLAN.md no longer has rows pending things that are on disk
- [ ] DATA_SHEET.md producer-backed table is current

---

## Why this list, in this order

The matrix prioritizes by *load-bearing-ness*: an item is Tier 1 if its absence makes the paper's headline claim untenable. The κ̄⁺_OR diagnostic is Tier 1 even though it's a single 30-minute run, because if Case A holds, every Table 3 number changes. Sprint 2 fixes are Tier 1 because the cross-substrate row of §6.5 can't be filled honestly without them. The ablation sweep is Tier 1 because §7's "we expect z-score to lose 50-80% of the lead time" is a pre-registered prediction whose answer determines whether the v3 framing holds.

Tier 2 items are reviewer-defense paragraphs: they don't change the numbers, but they protect the numbers from predictable critiques. AUROC=0.41 looks like a failure to anyone scanning Table 3 quickly; without the structural-explanation footnote, a reviewer sees that and thinks "GeomHerd doesn't work." The five-minute paragraph is the highest leverage edit per minute in the whole list.

Tier 3 fills the appendices with prose backed by existing data; these can't be done before the data is in but they don't bottleneck the rest.

Tier 4 explicitly defers things that *would* be nice but aren't blocking. The discipline here is: it's better to have a paper with three honest deferrals than a paper with three placeholder TBDs.

Tier 5 is the consistency/sync pass at the end. Don't do MASTERPLAN sync until the data has stabilized — otherwise you'll just re-edit it.
