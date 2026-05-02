# Sprint 2 — closing report

*Single file describing what Sprint 2 did, why each piece exists, what each
output is consumed by, and how the manuscript synchronizes to the realized
numbers. Reviewers and collaborators read this; CI does not.*

Sprint 1.5c closed the headline gate (G1) on CWS at `n_paired = 24`,
`median Δ = 260` simulator steps, `95% CI [40, 380]`, CI excludes 0.
Sprint 2 reduces every `[ASSUMED]` / `\sprintTwo{...}` marker that still
remains in `data.md` and `paper/main.tex` — without inventing numbers,
without weakening the headline, and without disturbing the §3 / §4
prose.

---

## Scope

Five priorities (A–E). Wall-clock budget ≈ 90 min:


| Priority | Substrate / experiment         | What gate it touches             | Wall-clock             |
| -------- | ------------------------------ | -------------------------------- | ---------------------- |
| A        | CTZ Path A (continuous-spin)   | §4.1 row 1 (≥2 ABMs)             | ~30 min                |
| B        | LLM-agent event-detection fix  | §4.1 row 1 (substrate richness)  | ~10 min (cache replay) |
| C        | Vicsek out-of-domain lead-time | G4 (paper-eligibility)           | ~25 min                |
| D        | 13F real-data retrospective    | `app:realdata` qualitative panel | ~15 min                |
| E        | Aggregation + manuscript sync  | wire all of the above            | ~10 min                |


`run_sprint2_all.sh` invokes A → B → C → D → E in that order.
Priorities A–D are independent and can also be invoked individually.
Priority E is idempotent and may be re-run after any individual A–D
re-run.

---

## Priority A — CTZ Path A continuous-spin edges

**Why it exists.** Default agent-graph wiring (`action_corr` / `binary`)
saturates on CTZ at `p_herd > 0.55` because the binary edge weight floors
at ≈0.96, killing the Ollivier–Ricci signal before τ*. CTZ has no
analytic τ* like CWS but it is a fully independent multi-asset herding
ABM (Chen et al. 2013 / 2015), so closing §4.1 row 1's "≥2 ABMs"
requirement requires getting it to fire.

**What Path A does.** Replaces the binary correlation kernel with
`(s_i · s_j + 1) / 2` of the multi-asset action vector at step `t`. This
preserves Ricci semantics (non-negative weights), restores variance in
the supercritical regime, and uses the same Ollivier–Ricci / Sinkhorn
pipeline as CWS (no new estimator).

**Files.**


| File                                              | Role                                                  |
| ------------------------------------------------- | ----------------------------------------------------- |
| `01_ctz_path_a/agent_graph_path_a.py`             | kernel + graph builder + CTZ history wrapper          |
| `01_ctz_path_a/sanity_ctz_path_a.py`              | single-trajectory diagnostic (per-step `κ̄_OR` curve) |
| `01_ctz_path_a/E1_headtohead_v35_ctz_path_a.yaml` | E1 config: 80 seeds × 5 sweep, all baselines          |
| `01_ctz_path_a/E1_path_a_runner.py`               | E1 driver that wraps Chen models + substitutes Path A |
| `01_ctz_path_a/run_sprint_2a_ctz.sh`              | bash entry point                                      |


**Decision target.** CTZ supercritical `κ̄_OR` fires (CI excludes 0)
≥25% of the time, and paired Δ vs Srinivasan2026 has lower CI > 0.

**Output.**
Single-trajectory sanity artefacts under `MAGeomHerd/results/sprint_2/v35_ctz_path_a/sanity/`
(`sanity.json`, κ̄ traces, edge-weight histogram). Full E1 outputs:
`MAGeomHerd/results/sprint_2/v35_ctz_path_a/summary.json`.

**Failure mode.** If CTZ Path A still does not fire, the manuscript
falls back to row 2 of the §4 decision rule: weaken §4.1 from
"strengthens" to "co-localized lead time" on the second substrate.
Headline (G1 on CWS) is unchanged either way.

---

## Priority B — LLM-agent event-detection fix

**Why it exists.** v33b annotated the LLM-agent substrate using an
action-majority event detector that pinned `event_t` to
`skip_initial`, making every paired Δ trivially zero on the LLM
substrate. The 496-entry LLM response cache is intact, so the fix is
free at the API level — only the post-processing changes.

**What the fix does.** Swaps in the order-parameter `k_sigma` detector
(`k_sigma = 2.5` cumulative-deviation crossing on the centered action
mean), validated as the best of three candidates in
`sprint2/fix_llm_event_detection.py`. The cache is replayed without
new API calls.

**Files.**


| File                                                | Role                                                               |
| --------------------------------------------------- | ------------------------------------------------------------------ |
| `02_llm_agent_fix/llm_event_definition.py`          | production event detector (lift from `fix_llm_event_detection.py`) |
| `02_llm_agent_fix/patch_llm_tau_star.py`            | applies the detector swap to `common/abm/llm_tau_star.py`          |
| `02_llm_agent_fix/E1_headtohead_v35_llm_agent.yaml` | E1 config: 30 seeds × 5 sweep, cache_dir wired in                  |
| `02_llm_agent_fix/run_sprint_2b_llm_replay.sh`      | bash entry point (cache replay only, no API calls)                 |


**Decision target.** LLM-agent paired Δ vs Srinivasan2026 yields a
non-trivial median (CI excluding 0 is bonus, not required —
substrate-richness check, not the headline).

**Output.**
`MAGeomHerd/results/sprint_2/v35_llm_agent/summary.json`.

**Failure mode.** If LLM-agent Δ remains trivially zero after the fix,
the LLM substrate is moved to App. B as substrate-portability evidence
only. §4 retains its CWS-headline framing without modification.

---

## Priority C — Vicsek out-of-domain lead-time

**Why it exists.** G4 is the paper-eligibility gate that establishes
GeomHerd is not a finance-only tool. Vicsek collective motion is the
canonical non-finance substrate where an order-parameter transition is
analytically tractable. Sprint 1.5c assumed AUROC = 0.78 [0.71, 0.84];
Sprint 2 retires the assumption.

**What this priority does.** Sweeps Vicsek noise η over [0.5, 2.5] with
20 seeds/level, builds the agent graph from orientation cosine, runs
the same Ollivier–Ricci pipeline used on CWS/CTZ, and computes AUROC vs
the order-parameter `V_a > 0.5` first crossing.

**Files.**


| File                                | Role                                          |
| ----------------------------------- | --------------------------------------------- |
| `03_vicsek/D6_vicsek_lead_time.py`  | full experiment driver                        |
| `03_vicsek/vicsek_lead_time.yaml`   | config (N, T, η grid, seeds, agent-graph cfg) |
| `03_vicsek/run_sprint_2c_vicsek.sh` | bash entry point                              |


**Decision target.** AUROC CI excludes 0.5 (random), and degradation
vs ABM headline 0.91 [0.88, 0.94] is < 50%.

**Output.**
`MAGeomHerd/results/sprint_2/v35_vicsek/summary.json`.

**Failure mode.** If Vicsek AUROC CI overlaps random, the §4.4 / §C
Vicsek block is downgraded to a "mechanism transferability check"
without the AUROC headline number, and we add an explicit limitation
sentence acknowledging the framework is currently calibrated for
financial substrates.

---

## Priority D — 13F real-data retrospective

**Why it exists.** Reviewers read "agent interaction graph" and ask
"does it work on real institutional data?" — even though we do not
claim it as evidence. This priority produces the *qualitative* panel
(§G / `app:realdata`) that pre-empts that question without inviting the
"we have no τ* on real data" objection.

**What this priority does.** Ingests SEC EDGAR 13F-HR XML quarterly
1998Q1–2025Q4 for the top-200 institutional investors, builds a
quarterly fund-co-holding agent graph (rolling 4-quarter window),
overlays `κ̄_OR` on the fund graph against a Sandhu–Forman
S&P-500 stock-correlation baseline for three episodes:

- 2007Q3 – 2009Q1   (Global Financial Crisis)
- 2010Q1 – 2010Q3   (Flash Crash)
- 2020Q1 – 2020Q2   (COVID)

**Files.**


| File                                       | Role                                   |
| ------------------------------------------ | -------------------------------------- |
| `04_realdata/sec_13f_ingest.py`            | EDGAR fetcher + sparse holdings tensor |
| `04_realdata/fund_graph.py`                | quarterly fund graph builder           |
| `04_realdata/G1_realdata_retrospective.py` | overlay figure + JSON emitter          |
| `04_realdata/run_sprint_2d_realdata.sh`    | bash entry point                       |


**Output.** Qualitative figure (PNG) + per-episode JSON.

**Strict scope.** No main-text claim derives from this — masterplan
§24 forbids it. The figure lives in App. G only, with an explicit
"qualitative-only, no τ* on real data" disclaimer.

---

## Priority E — Aggregation + manuscript sync

**Why it exists.** Once A–D have written `summary.json` files into
`MAGeomHerd/results/sprint_2/<priority>/`, the realized numbers must
flow into `data.md` (the number sheet) and `paper/main.tex` (the
macro block at top of the file). Doing this by hand is the place where
the numbers go stale.

**What this priority does.**

1. `E1b_cross_substrate.py` reads all four `summary.json` files plus
`MAGeomHerd/results/E1_v34c_cws_scale2/` (Sprint 1.5c CWS), pools
them into:
  - `cross_substrate_summary.json` (canonical)
  - `sprint2_decision.json`        (gate verdicts)
  - `cross_substrate_table.tex`    (drop-in §4.4 table)
  - `data_md_patch.md`             (markdown patch fragment)
  - `main_tex_macros_patch.tex`    (LaTeX `\renewcommand` fragment)
2. `update_data_md.py` rewrites `data.md` in place, idempotently:
  - In-place rewrite of the "AUROC (Vicsek)" row when the regex
  finds it.
  - Append (or replace) a bounded
  `<!-- BEGIN SPRINT_2_REALIZED --> ... <!-- END SPRINT_2_REALIZED -->`
  block with the freshest aggregator output.
3. `update_main_tex_macros.py` rewrites the `paper/main.tex` macro
block in place, idempotently:
  - `\renewcommand` of `\VicsekAUROC`* triple by name match.
  - Append (or replace) a bounded
  `% BEGIN SPRINT_2_REALIZED_MACROS ... % END SPRINT_2_REALIZED_MACROS`
  block defining `\CTZDelta*`, `\LLMDelta*`, `*Npaired`.

**Files.**


| File                                      | Role                          |
| ----------------------------------------- | ----------------------------- |
| `05_aggregate/E1b_cross_substrate.py`     | aggregator                    |
| `05_aggregate/update_data_md.py`          | data.md updater (idempotent)  |
| `05_aggregate/update_main_tex_macros.py`  | main.tex updater (idempotent) |
| `05_aggregate/run_sprint_2e_aggregate.sh` | orchestrates 1 → 2 → 3        |


**Output.**
`MAGeomHerd/results/sprint_2/cross_substrate_summary.json` plus the
in-place patches to `data.md` and `paper/main.tex`.

**Idempotency.** All three steps may be re-run any number of times.
Running them after a fresher Sprint 2 priority run cleanly overwrites
the prior `<!-- BEGIN ... -->` / `% BEGIN ...` blocks; existing prose
and existing untouched macros are never mutated.

---

## How to run

Defaults assume working directory is the repo root.

```bash
# everything (A → B → C → D → E)
bash sprint2/run_sprint2_all.sh

# individual priorities
bash sprint2/01_ctz_path_a/run_sprint_2a_ctz.sh
bash sprint2/02_llm_agent_fix/run_sprint_2b_llm_replay.sh
bash sprint2/03_vicsek/run_sprint_2c_vicsek.sh
bash sprint2/04_realdata/run_sprint_2d_realdata.sh   # SPRINT2_OFFLINE=1 to skip EDGAR

# manuscript sync only (after re-running any priority)
bash sprint2/05_aggregate/run_sprint_2e_aggregate.sh
```

All scripts honor:

- `REPO_ROOT` — repo root (default: caller's PWD)
- `PYTHON`    — Python interpreter (default: `python3`)
- `DATA_MD`   — path to `data.md`     (default: `${REPO_ROOT}/data.md`)
- `MAIN_TEX`  — path to `paper/main.tex` (default: `${REPO_ROOT}/paper/main.tex`)

---

## Decision-rule wiring

The manuscript's §4 decision rule has three rows. Sprint 2 produces the
inputs to each:


| Row | Trigger                                               | Sprint 2 input                               |
| --- | ----------------------------------------------------- | -------------------------------------------- |
| 1   | both ABMs Δ ≥ 5, CI excludes 0                        | CWS (1.5c) ✓ + CTZ Path A (Priority A)       |
| 2   | one ABM short → "co-localized lead time" framing      | Priority A failure mode                      |
| 2′  | both ABMs short → drop §4.1 to App. B; rewrite §1, §6 | Priority A + Priority B both fail (unlikely) |


The headline gate G1 on CWS is already PASS (`n=24`, `median 260`,
`CI [40, 380]`). Worst case for Sprint 2 is row 2 — the headline ships
either way.

---

## Banned-word audit

Sprint 2 outputs have been written under the masterplan §16 banned-word
list:

- no "alpha", "Sharpe", "P&L", "trading edge", "strategy", "portfolio"
- no "live trading", "general MARL diagnostic"
- "criticality" / "phase transition" → "regime transition"

The aggregator emits no prose; the priority shell scripts and the
update scripts inherit this constraint mechanically.