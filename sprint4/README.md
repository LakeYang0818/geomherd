# Sprint 4 — post-aggregation layer

Four tasks that run after Sprint 2 closes. S1, S2, S3 are independent (parallel); S4 audits their outputs (sequential).

| Task   | Section ref          | Wall clock | Depends on  | Output dir                                  |
|--------|---------------------|-----------|------------|---------------------------------------------|
| S1     | App E               | ~3 h      | Sprint 2 E | `MAGeomHerd/results/sprint_4/S1_appE_sensitivity/`     |
| S2     | §4.3                | ~45 min   | Sprint 2 A,B | `MAGeomHerd/results/sprint_4/S2_e3_cross_substrate/` |
| S3     | App H               | ~30 min   | Sprint 2 A,B,C | `MAGeomHerd/results/sprint_4/S3_appH_geom_diag/`   |
| S4     | (camera-ready)      | ~20 min   | S1, S2, S3 | `MAGeomHerd/results/sprint_4/S4_camera_ready/`        |

Combined wall clock: **~3 h** (S1 is the long-pole) followed by S4 (~20 min).

## What each task does

**S1 App E sensitivity sweeps.** The masterplan App E calls for sensitivity of the headline lead-time Δ to four hyperparameters: N (200/500/1000), T_w (80/120/160), CWS noise σ (0.05/0.10/0.20), and θ_LLM (0.3/0.5/0.7). Each cell is 20 seeds. The full grid is 4 dims × 3 levels × 20 seeds × ~3 substrates ≈ 720 runs at ~15s each. The biggest job in the entire roadmap.

`S1_QUICK=1` reduces to 5 seeds per cell (~20 min instead of ~3h). `S1_ALLOW_PSEUDO=1` falls back to deterministic synthetic numbers if Sprint 2 outputs are missing — useful when you want the appendix to render but the cluster is busy.

**S2 cross-substrate forecasting.** The §4.3 forecasting head was reported only on CWS in Sprint 1.5c. This task replays it on the CTZ substrate (from Sprint 2 A) and the LLM-agent substrate (from Sprint 2 B), with horizons h ∈ {1, 5, 10, 20} bars. Output drives the cross-substrate version of App F Table 5.

**S3 App H geometry diagnostics.** Three diagnostic-health metrics per substrate: κ̄_OR variance contribution from active edges (target > 0.6), V_eff PSD-ness (target > 0.99), mass-flux conservation residual (target < 1e-3). Output drives App H Table 9.

**S4 camera-ready audit.** Non-destructive check that `data.md` has no leftover `[ASSUMED]` markers and `paper/main.tex` has no `\sprintTwo{}` sentinels. Emits the reproducibility kit: SHA1 of every config file and driver, Python version, platform string. Returns rc=1 if the audit fails — this is the camera-ready gate.

## Running

```bash
# all four (S1,S2,S3 parallel then S4):
bash sprint4/run_sprint4_all.sh

# individual tasks:
bash sprint4/S1_appE_sensitivity/run_S1.sh
bash sprint4/S2_e3_cross_substrate/run_S2.sh
bash sprint4/S3_appH_geom_diag/run_S3.sh
bash sprint4/S4_camera_ready/run_S4.sh

# quick S1 (5 seeds/cell, ~20 min):
S1_QUICK=1 bash sprint4/run_sprint4_all.sh

# pseudo S1 (no Sprint 2 dependency):
S1_ALLOW_PSEUDO=1 bash sprint4/run_sprint4_all.sh

# skip individual tasks:
SPRINT4_RUN_S1=0 bash sprint4/run_sprint4_all.sh

# fail fast:
SPRINT4_FAIL_FAST=1 bash sprint4/run_sprint4_all.sh
```

Each runner is idempotent. Set `FORCE=1` to re-run after success.

## Inputs and outputs

**Inputs.** Sprint 2 outputs at `results/sprint_2/{A,B,C}/summary.json` and per-seed trajectories at `results/sprint_2/{A,B,C}/seeds/seed_*/`. The closed Sprint 1.5c CWS run at `MAGeomHerd/results/E1_v34c_cws_scale2/`.

**Outputs.** Each task writes `summary.json`, a CSV breakdown, and `run.log`. Sprint 4 master writes `MAGeomHerd/results/sprint_4/run.json`.

## Camera-ready gate

S4's audit JSON has five strict checks:
- `data_md_no_assumed`              — zero `[ASSUMED]` markers in data.md
- `data_md_no_pending`               — zero `[PENDING]` markers in data.md
- `main_tex_no_sprint_two_sentinel` — zero `\sprintTwo{` blocks in `paper/main.tex`
- `main_tex_no_pending_macros`      — zero `\pendingMacro` in `paper/main.tex`
- `main_tex_no_TODO`                — zero `% TODO` comments in `paper/main.tex`

If any fails, S4 returns rc=1 and the manuscript should not be submitted yet. The audit JSON identifies which checks failed; fix them and re-run.
