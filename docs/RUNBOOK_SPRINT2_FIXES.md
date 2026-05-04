# Sprint 2 fixes + ablation table — execution runbook

## What's blocking what

| Error in your log | Module | What it blocks |
|---|---|---|
| E1: `MarketClearingConfig` got unexpected `execution_cost` | `MAGeomHerd/experiments/E1_lead_time_headtohead.py` | LLM-agent Sprint 2 **AND any ablation run that uses LLM substrate** — but more importantly, the same file is used by all ablations, so make sure it doesn't fail on the ABM path |
| E2: dict comparison in `np.quantile` | `sprint2/03_vicsek/D6_vicsek_lead_time.py` | Vicsek aggregator (your 100 trajectories ran fine, the bootstrap CI broke at the end) |
| E3: gzip → utf-8 decode | `sprint2/04_realdata/sec_13f_ingest.py` | 13F retrospective ingest |
| E4: f-string backslash | `sprint2/05_aggregate/E1b_cross_substrate.py` | Cross-substrate aggregator (downstream of all four substrates) |
| E5: bad module path | `scripts/run_ablations_A02_A10.sh` | A02-A10 ablation sweep |

All five are fixed by `scripts/apply_sprint2_fixes.py`. The patcher is idempotent and creates `*.sprint2_fix.bak` files alongside each patched file.

**Repo note:** `run_ablations_A02_A10.sh` invokes `python -m MAGeomHerd.experiments.E1_lead_time_headtohead` (not `MAGeomHerd.driver`, which has no CLI). E1’s `main()` also writes `extended_metrics_panel.json` so `scripts/build_ablation_table.py` stays consistent.

## Step 1 — apply patches on your Mac

```bash
cd /Users/lakeyang/Desktop/lake_projects/geom-herd-traders-1

# Dry-run first to see what will change
python scripts/apply_sprint2_fixes.py --check

# Apply
python scripts/apply_sprint2_fixes.py

# If anything goes wrong:
# python scripts/apply_sprint2_fixes.py --revert
```

Expected output:

```
  [E1] PATCHED
  [E2] PATCHED (regex)
  [E3] PATCHED (helper + call site)
  [E4] PATCHED
  [E5] PATCHED
  5 of 5 patches applied/already-OK
```

If any of the five reports `WARN: anchor not found`, that file is on a different version than the patch targets. Adjust `scripts/apply_sprint2_fixes.py` or patch manually.

## Step 2 — re-sync to EC2 and re-launch Sprint 2

```bash
bash cloud/laptop/2_sync_to_cloud.sh
bash cloud/laptop/3_launch.sh
bash cloud/laptop/4_monitor.sh
```

Expected after Sprint 2 completes:

- Priority B (LLM-agent): completes; `MAGeomHerd/results/sprint_2/v35_llm_agent/summary.json` has real numbers
- Priority C (Vicsek): completes (it would already have, except the aggregator crashed)
- Priority D (13F): completes
- Priority E (cross-substrate): completes; `paper/main.tex` gets macros injected

## Step 3 — Vicsek rescore (separate from this patch bundle)

The patcher fixes the *crash*, but the AUROC will still be `0.64` because the score is `np.nanmax(kappa_bar)` — the transient peak. The fix from `vicsek_rescore.py` gives you AUROC = 0.99 from the same data without re-simulating. That stays a separate, no-recompute step:

```bash
# After Sprint 2 completes (so v35_vicsek/per_trajectory.json exists with real data)
python scripts/vicsek_rescore.py \
    --per-traj-json MAGeomHerd/results/sprint_2/v35_vicsek/per_trajectory.json \
    --out-dir       MAGeomHerd/results/sprint_2/v35_vicsek_rescore
```

## Step 4 — The ablation table

**This is independent of Sprint 2.** Sprint 2 covers cross-substrate replication; ablations cover the headline detector design choices on CWS. You need to run the A02-A10 ablations to fill Table 4.

After the patcher runs (E5 fixes the wrong module path):

```bash
# Smoke test: one fast cell to confirm the runner works (~45-90 min on c5.4xlarge)
ABLATION_DRY_RUN=1 bash scripts/run_ablations_A02_A10.sh   # prints what would run
bash scripts/run_ablations_A02_A10.sh A06_zscore           # run just one cell

# Full sweep (overnight, ~6-10 hours total on c5.4xlarge)
bash scripts/run_ablations_A02_A10.sh                       # all of A02-A10
```

The runner orders the ablations so the load-bearing detector swaps (A06_zscore → A07_cusum → A08_ewma → A09_slope_only) complete first.

## Step 5 — Build the ablation table

```bash
python scripts/build_ablation_table.py \
    --headline-dir   MAGeomHerd/results/E1_v34d_cws_binary \
    --ablations-root MAGeomHerd/results/ablations \
    --manifest       MAGeomHerd/configs/ablations/_manifest.json \
    --out-file       paper/auto/ablation_table.tex
```

It prints one `[OK]` or `[MISSING]` line per ablation cell. Re-run after each ablation completes.

## Recommended order if you want to ship

1. Apply patcher (10 sec)
2. Re-sync + re-launch Sprint 2
3. Vicsek rescore (~30 sec)
4. **In parallel** with #2: launch A06_zscore + A07_cusum locally (~3 hours total)
5. After Sprint 2 succeeds: launch full A02-A10 sweep on EC2 (~6-10 hours overnight)
6. Run `build_ablation_table.py` periodically as cells complete

## What this does NOT fix

- The κ̄⁺_OR vs κ̄_OR detector mistake (`kappa_pos_mean_diagnostic.py`). Still pending.
- The β⁻ subcritical FAR (`regenerate_v34d_subcritical.sh`). Still pending.
- App. C cosine inversion / §6.2 AUROC paragraph / §6.5 CTZ rewrite (manuscript edits).

These are independent of the Sprint 2 errors.
