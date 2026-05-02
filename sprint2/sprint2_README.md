# Sprint 2 — execution plan

> Closes the four loose ends from Sprint 1.5 §24 of the masterplan.
> All five priorities below have working code in this directory.

## Status overview

| Priority | What | Closes | Day | Code |
| -------- | ---- | ------ | --- | ---- |
| **A** | CTZ Path A continuous-spin edges | §4.1 second-ABM commitment | Day 1 | `01_ctz_path_a/` |
| **B** | LLM-agent event-detection fix + cache replay | LLM-agent substrate-richness check | Day 1–2 | `02_llm_agent_fix/` |
| **C** | Vicsek out-of-domain lead-time | §4.4 / `app:vicsek` | Day 2 | `03_vicsek/` |
| **D** | 13F real-data retrospective | `app:realdata` qualitative panel | Day 3 | `04_realdata/` |
| **E** | Cross-substrate aggregation | §4.4 transfer table | Day 3 | `05_aggregate/` |

All numbers currently marked `[ASSUMED]` or `\sprintTwo{...}` in the manuscript
will be replaced with realized values produced by the runners below.

## Decision gates inherited from Sprint 1.5

| Gate | Inherited verdict | Re-evaluated by | Sprint 2 outcome target |
| ---- | ----------------- | --------------- | ----------------------- |
| G1 (Δ ≥ 5 steps, CI excludes 0) | PASS on CWS | Priority A on CTZ; Priority B on LLM-agent | Strengthen to two-substrate defense |
| G2 (γ₃ < 0, t > 10σ) | PASS | Priority A on CTZ Path A | Confirm consistency on CTZ |
| G3 (forecast IQM CI non-overlap) | PASS on CWS | n/a (Sprint 3) | — |
| G4 (Vicsek AUROC excludes 0) | PROVISIONAL | Priority C | Promote to PASS or demote |

If **any** of A/B/C falls short on its substrate, the action is documented
in `05_aggregate/sprint2_decision.json` and the manuscript falls back to
row 2 of the §4 decision rule (the doc.md fallback path).

## Execution order

```bash
# Sprint 2 ordered runner — runs all five priorities in dependency order
bash run_sprint2_all.sh
```

Or invoke priority-by-priority:

```bash
bash 01_ctz_path_a/run_sprint_2a_ctz.sh
bash 02_llm_agent_fix/run_sprint_2b_llm_replay.sh
bash 03_vicsek/run_sprint_2c_vicsek.sh
bash 04_realdata/run_sprint_2d_realdata.sh
bash 05_aggregate/run_sprint_2e_aggregate.sh
```

Each runner writes a `summary.json` into the priority's directory and a
copy into `MAGeomHerd/results/sprint_2/<priority>/` for archival.

## Wall-clock budget

| Priority | CPU | GPU | Wall-clock |
| -------- | --- | --- | ---------- |
| A (CTZ Path A) | 8 cores | — | ~25 min |
| B (LLM-agent replay, cache) | 4 cores | — | ~5 min |
| B (LLM-agent fresh prompts, optional) | 4 cores | — | ~30 min |
| C (Vicsek 5×20 seeds) | 8 cores | — | ~40 min |
| D (13F ingest + retrospective) | 1 core | — | ~15 min (cached) / ~2 h (cold) |
| E (aggregate + JSON writes) | 1 core | — | <1 min |
| **Total** | | | **~90 min** end-to-end |

## Pre-flight check

```bash
python -c "import networkx, numpy, scipy, yaml, pandas; print('deps OK')"
ls MAGeomHerd/results/E1_v34c_cws_scale2/per_trajectory.csv  # CWS reference
ls MAGeomHerd/cache/llm_responses | wc -l                     # ≥ 496 cached entries
```