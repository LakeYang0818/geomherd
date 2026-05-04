# GeomHerd v3.1 patch bundle

> **Repository note (2026).** The root `scripts/build_ablation_table.py` takes
> `--headline-dir`, `--ablations-root`, `--manifest`, and `--out-file` (not
> `--ablation-root` / `--out-tex`). The sweep script
> `scripts/run_ablations_A02_A10.sh` calls it with those arguments when
> `MAGeomHerd/results/E1_v34d_cws_binary/extended_metrics_panel.json` and
> `MAGeomHerd/configs/ablations/_manifest.json` exist.

---

> Apply the artifacts in this directory in the order below. The intent is to
> resolve four pending items in a coordinated way: (1) honest β_- evaluation
> with subcritical FAR, (2) the κ̄_OR vs κ̄⁺_OR detector mistake, (3) the A02-
> A10 ablation sweep that fills Table 4, (4) the §6.5 CTZ honest-deferral
> rewrite plus App. C cosine-framing inversion. Manuscript and DATA_SHEET edits
> are bundled with the runs that produce them.

## Files in this bundle

```
scripts/
  beta_minus_detector_v2.py          # honest β_-: emits n/a when n_sub=0
                                       and per-sweep stratified breakdown
  kappa_pos_mean_diagnostic.py       # Priority 0: does κ̄⁺_OR beat κ̄_OR?
  regenerate_v34d_subcritical.sh     # extends trace cache to subcriticals
  run_ablations_A02_A10.sh           # ablation sweep with detector-swap first

paper_patches/
  manuscript_patches.md              # 8 explicit OLD/NEW patches to main.tex
  docs_sync_patches.md               # MASTERPLAN.md and DATA_SHEET.md sync
```

## Recommended execution order (and why)

The order minimizes wasted compute: each step's outcome conditions whether
the next step is needed in its current form.

### Day 1, morning — diagnostic (~1-2 hours total)

```bash
# Step 1: extend the trace cache to subcriticals (~30-50 minutes)
bash scripts/regenerate_v34d_subcritical.sh

# Step 2: re-run β_- with the extended cache to get honest precision / FAR
python scripts/beta_minus_detector_v2.py \
    --cache-root MAGeomHerd/results/v34d_traces_cache \
    --out-dir   MAGeomHerd/results/v34d_beta_minus \
    --tex-out   paper/auto/beta_minus_macros.tex

# Step 3: Priority 0 — does sign-decomposed κ̄⁺_OR beat global κ̄_OR? (~30-90 min)
python scripts/kappa_pos_mean_diagnostic.py \
    --cache-root MAGeomHerd/results/v34d_traces_cache \
    --out-dir   MAGeomHerd/results/v34d_kappa_pos_mean_diag
```

### Day 1, afternoon — decision points

After Step 3 completes, look at the printout. Three cases:

**Case A: κ̄⁺_OR is strictly better (paired-diff CI excludes 0 above zero).**
This is the expected outcome based on §4.2 of the paper. Action: register
`cusum_kappa_pos_up` as the headline herding detector in
`MAGeomHerd/driver.py`, re-run `E1_v34d_cws_binary` with the new headline,
and regenerate Table 3 macros. The conditional lead and recall numbers in
Table 3 row 1 will update; abstract numbers may need updating too.

**Case B: κ̄_OR (global) and κ̄⁺_OR are roughly equivalent.** Keep κ̄_OR as
headline; reframe §4.2 to say "we monitor the global mean; the sign-
decomposed positive subset is an alternative formulation that gives
similar performance, while the negative subset (β_-) addresses the
contagion direction" — softer but defensible.

**Case C: κ̄⁺_OR is worse.** Investigate why before any paper change. Most
likely cause: the positive subset is too small in size to give a stable
mean (high variance dominates the upward trend). If so, top-decile mean
(also computed by the diagnostic) is the right alternative. If neither
works, the paper §4.2 framing of the upward detector needs to soften.

### Day 1, evening — ablation sweep launch

```bash
# Step 4: launch A02-A10 sweep (overnight). Detector-swap A06-A09 first.
bash scripts/run_ablations_A02_A10.sh
```

The four cells most critical to the v3 framing complete first:
- A06_zscore  → if z-score still has positive lead, the v3 detector pivot rationale weakens
- A07_cusum   → confirms the headline detector behavior under the explicit CUSUM module
- A08_ewma    → middle-ground reference between z-score and CUSUM
- A09_slope_only → isolates the contribution of the trend test in the OR rule

### Day 2, morning — apply paper edits

Apply patches 1-8 from `paper_patches/manuscript_patches.md` to
`paper/main.tex`. Verify the macros file `paper/auto/beta_minus_macros.tex`
now has real numbers (not `\textsc{n/a}`) for precision and FAR. Check that
`\betaMinusCaveatActive` is `0`.

If Case A from Day 1 afternoon: regenerate Table 3 from the κ̄⁺_OR re-run
results; update `\leadKappaBar` and `\fireKappaBarSuper` macros in
`paper/main.tex`.

### Day 2, afternoon — sync MD docs and clean up

Apply the patches in `paper_patches/docs_sync_patches.md` to MASTERPLAN.md
and DATA_SHEET.md. Strip `\provisional{}` and `\sprintTwo{}` wrappers
from any claim that now resolves to a producer JSON.

### Day 2 evening — review ablation outputs and assemble Table 4

Manual aggregate (match `scripts/build_ablation_table.py`):

```bash
python scripts/build_ablation_table.py \
    --headline-dir MAGeomHerd/results/E1_v34d_cws_binary \
    --ablations-root MAGeomHerd/results/ablations \
    --manifest MAGeomHerd/configs/ablations/_manifest.json \
    --out-file paper/auto/ablation_table.tex
```

Or rely on the end of `bash scripts/run_ablations_A02_A10.sh` when the sweep
succeeds without failures.

If A06_zscore - A07_cusum does not show z-score losing meaningful lead
time, the v3 framing needs revision. This is the single most informative
row in Table 4 for the v3 narrative.

## What this bundle does not do (deferred)

- **Held-out OOS replay cache for β_-** — separate seeds, same configs.
  Useful for camera-ready strength but not blocking. ~half-day of compute.
- **CTZ head-to-head completion** — Patch 4 of `manuscript_patches.md`
  rewrites §6.5 to honestly defer this. If you want to actually finish
  CTZ before camera-ready instead, the missing piece is the head-to-head
  config — `MAGeomHerd/configs/E1_headtohead.yaml` re-pointed at the
  CTZ substrate config block.
- **LLM-agent N×P×|A| compact grid** ($960 Bedrock) — Patch 4 already
  defers this to a follow-on; revisit only if time and budget allow.
- **Tessera 2026 regularized AA-MI** — the existing footnote in Table 3
  promises this; if you don't get to it before camera-ready, drop the
  Tessera row to a robustness appendix instead of leaving "n/a" in the
  head-to-head row group.
- **Calibration sweep table for App. B** under CUSUM — `tools/calibrate_cusum.py`
  doesn't exist yet; v34c had a z-score k-sigma sweep but no CUSUM
  threshold sweep. Either implement, or downscope App. B to "operating-
  point selection on v34c" with the existing material.

## Largest remaining risk

If the κ̄⁺_OR diagnostic (Step 3 above) returns Case C — sign-decomposed
detector is *worse* than the global mean — the paper's §4.2 framing of
"positive curvature → herding cascade" as the upward detector loses its
empirical basis. We would still have β_- working on the contagion side,
which is a defensible paper on its own, but the abstract and §1 framing
would need to pivot to lead with β_- as the primary contribution and treat
κ̄_OR as a complementary signal. Best to know early.
