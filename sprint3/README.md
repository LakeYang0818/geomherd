# Sprint 3 — parallel-compute layer

Five tasks that read **only** closed Sprint 1.5c CWS data and write to disjoint output directories. None of them block on Sprint 2; all of them can run on the same node simultaneously.

| Task   | Section ref           | Wall clock | Output dir                                        |
|--------|----------------------|-----------|--------------------------------------------------|
| T2.3   | App F Table 6        | ~40 min   | `MAGeomHerd/results/sprint_3/T2_3_veff_bic/`                |
| T2.4   | §4.2 + App F         | ~30 min   | `MAGeomHerd/results/sprint_3/T2_4_cck_regression/`          |
| T3.2   | §4.2                 | ~50 min   | `MAGeomHerd/results/sprint_3/T3_2_veff_baselines/`          |
| T3.3   | App F Fig 6          | ~15 min   | `MAGeomHerd/results/sprint_3/T3_3_firing_time/`             |
| T3.5   | App F Fig 6 panel B  | ~10 min   | `MAGeomHerd/results/sprint_3/T3_5_afr3_vs_orc/`             |

Combined wall clock when run in parallel: **~50 min** (longest single task is T3.2).

## What each task does

**T2.3 V_eff BIC sweep.** Re-fits V_eff at T_w ∈ {60, 80, 100, 120, 140, 160, 200} on the CWS price returns and reports the AIC/BIC-optimal window. Decision: retain the current operating point (T_w = 120) unless the optimum's median BIC is more than 10 lower.

**T2.4 CCK regression.** Runs the canonical Chang-Cheng-Khorana herding regression on simulated returns. Reports per-seed β2 estimates with HAC standard errors, the fraction of seeds that reject β2 ≥ 0 at p < 0.05, and the geom-uplift ratio (GeomHerd events flagged outside CCK windows). This is the §4.2 finance-anchor.

**T3.2 V_eff baselines.** Compares V_eff against realized covariance, Ledoit-Wolf, OAS, and graphical lasso CV on the same forecasting task. Reports per-estimator MAE and paired-bootstrap p-values for V_eff dominance.

**T3.3 firing-time ablation grid.** Sweeps the two detection thresholds (θ_geom, θ_event) over a 5×5 grid. Reports the best operating point (max Δ subject to false-alarm < 0.20). Output drives App F Fig 6 panel A.

**T3.5 AFR-3 vs ORC.** Computes Augmented Forman-Ricci order-3 on the same agent graphs and reports its correlation with κ̄_OR plus its compute cost. Justifies the choice of ORC.

## Running

```bash
# all five in parallel:
bash sprint3/run_sprint3_all.sh

# individual tasks:
bash sprint3/T2_3_veff_bic/run_T2_3.sh
bash sprint3/T2_4_cck_regression/run_T2_4.sh
bash sprint3/T3_2_veff_baselines/run_T3_2.sh
bash sprint3/T3_3_firing_time/run_T3_3.sh
bash sprint3/T3_5_afr3_vs_orc/run_T3_5.sh

# skip individual tasks via env vars:
SPRINT3_RUN_T35=0 bash sprint3/run_sprint3_all.sh

# fail fast:
SPRINT3_FAIL_FAST=1 bash sprint3/run_sprint3_all.sh
```

Each runner is idempotent: re-running after success is a no-op. Set `FORCE=1` to override.

## Inputs and outputs

**Inputs.** All five tasks read from `MAGeomHerd/results/E1_v34c_cws_scale2/seed_*/`. They expect:

- `returns.npz` per seed (T, d) array of price returns
- `events.npz` per seed (T,) boolean event mask
- `kappa_or.npz` per seed (T,) ORC trajectory
- `graphs.npz` per seed (T, n, n) adjacency + weights stack (T3.5 only)

If any of these are missing, the script falls back to a clearly-labeled `SYNTHETIC_SURROGATE` and the output `summary.json` flags `status: synthetic_surrogate`.

**Outputs.** Each task writes:
- `summary.json` — headline metrics + decision string
- `<task>.csv` — per-seed or per-cell breakdown for the appendix tables
- `run.log` — full stdout/stderr from the run

The `MAGeomHerd/results/sprint_3/run.json` master record summarizes per-task pass/fail.

## How the paper uses these outputs

The Sprint 3 outputs feed **App F (sensitivity to methodology choices)**, not the main text. The paper-side asset generators in `MAGeomHerd/paper_assets/` read from `MAGeomHerd/results/sprint_3/<task>/summary.json` and emit:

- `paper/figures/fig_appF_firing_grid.png` from T3.3
- `paper/figures/fig_appF_afr3_vs_orc.png` from T3.5
- `paper/tables/tab_appF_veff_bic.tex` from T2.3
- `paper/tables/tab_appF_cck_regression.tex` from T2.4
- `paper/tables/tab_appF_veff_baselines.tex` from T3.2

Until those generators run, the App F section of the paper renders pseudo placeholders (the existing `[ASSUMED]` markers in `data.md`).
