# Code fixes after the AAAI-27 submission audit

Schema `rb1`. Every fix below closes a defect that put a wrong or unsupported
number into the submitted paper, or that would let one back in. Each is locked by
a test in `tests/unit/test_rebuttal_fixes.py` (plain asserts, runs under
`scripts/selftest.py` without pytest).

Where a submitted number depended on the old behaviour, the old code is kept
under an honest name so the number can be reproduced and explained. Nothing here
is a new result for the AAAI response, which forbids them.

## Before you rerun anything

1. Freeze the July results. Copy `results/` to `results_submission_2026-07/`, then
   `touch` a `FROZEN` file in every experiment folder of both trees that backs a
   submitted number. `write_run_record` refuses to write into a FROZEN folder.
2. Put your real `config.yaml` into every `experiments/E*/`. Runs now refuse to
   start without one (see F2), and `scripts/make_supplement.py` refuses to pack.
3. Write the pre-registration (designs, signals, operating points, predictions)
   before the rebuild, not after.

## Fixes

| # | Defect in the submission | Fix | Files | Test |
|---|---|---|---|---|
| F1 | β₋ AUROC reported as `max(a, 1-a)` (0.267 printed as 0.898 and called "bridge depth") | No sign flips; AUROC emitted as scored, direction emitted as `\betaMinusDirection` | `scripts/emit_paper_macros.py` | `test_macro_emitter_never_flips_an_auroc` |
| F1 | Unreportable leads printed (213 steps, length bias) | Lead macros are `n/a` when `lead_reportable` is false; `--allow-unreportable` for diagnosis only | same | `test_unreportable_lead_is_not_emitted` |
| F1 | Stale macros (361 pairs printed after the filtered 108 existed) | `auto/SOURCES.json` fingerprints every result file read; `scripts/check_macros_fresh.py` fails the build if any changed | `scripts/emit_paper_macros.py`, `scripts/check_macros_fresh.py` | `test_stale_macros_are_detected` |
| F1 | w₀, κ grid, seeds, baseline window hand-typed or stale | `design_macros.tex`: `\thresholdW \graphWindow \snapEvery \baselineW \seedsCWS \kappaGrid \nAgents \nAssets \nTrajectories \nSupercritical \nSubcritical \nEvents \seedsAblation`, all read from `config_used.yaml` and summaries | `scripts/emit_paper_macros.py` | smoke |
| F2 | Missing `config.yaml` silently fell back to defaults (w₀ = 0.5, W = 20) | Refused unless `--allow-default-config` | `geomherd/experiments/common.py` | `test_missing_config_is_refused` |
| F2 | September reruns overwrote the July results | Every run writes `config_used.yaml` and `run_meta.json` (git rev, dirty flag, geometry hash, argv); FROZEN folders are never written | `common.py`, `runner.py` | `test_frozen_results_are_not_overwritten` |
| F3 | Ablation caption said 80 seeds; code used `n_seeds // 4` | Seed count recorded on every row and in the summary; `--ablation-seeds` sets it explicitly | `geomherd/experiments/suite.py` | smoke |
| F3 | γ̂₃ "400 supercritical seeds" was 240 + 160 on another sweep | E07 summary records super/sub counts, sweep values, supercritical-only γ̂₃, share p < 0.05 | `suite.py` | smoke |
| F4 | Cosine ablation used raw integer action codes | `cosine` is now the one-hot cosine; on CWS it EQUALS the binary agreement kernel, so the submitted "cosine removes the signal" was an encoding artefact. Old version: `cosine_raw` (ablation A06b) | `geomherd/geometry/agent_graph.py` | `test_onehot_cosine_equals_agreement_without_null_action` |
| F5 | V_eff z-scored over the whole run (look-ahead) and computed on returns while described as action vocabulary | `veff_returns_causal` (expanding normalisation) and `veff_actions` (exp-entropy of the pooled action histogram). `veff` keeps the submitted definition | `geomherd/signals/veff.py`, `pipelines/trajectory.py` | `test_causal_veff_does_not_see_the_future`, `test_action_veff_and_collision_on_uniform_actions` |
| F6 | "Identity shuffle" negative control was a time permutation | E21 runs two labelled nulls: `temporal` (as submitted) and `pairing` (each agent's series circularly shifted BEFORE the graph is rebuilt) | `suite.py` | `test_pairing_shuffle_keeps_marginals_and_breaks_synchrony` |
| F7 | Baselines not what their names say | `sandhu`: Ollivier on correlation distance. `srinivasan`: Ricci flow with surgery, largest-block share. `lap_csad`: Laplacian-energy-like measure. `jiang` relabelled as a co-exceedance proxy. Submitted versions kept as `samal_forman`, `orc_corr_mean`, `alg_connectivity` | `geomherd/baselines/*`, `evaluation/orientation.py` | `test_lap_csad_is_the_laplacian_energy_like_measure`, `test_legacy_baselines_keep_their_submitted_definitions` |
| F8 | Discrimination took the peak over the whole run, post-event included | `score_pre` / `auroc_pre_event`: snapshots before the event only; runs without an event get a deterministic, time-matched pseudo-cut drawn from the event pool | `evaluation/panel.py`, `evaluation/metrics.py`, `experiments/lead_time.py` | `test_pre_event_score_ignores_post_event_snapshots`, `test_pseudo_cut_...` |
| F9 | d = w is not a metric (D1) | `OllivierRicciCurvature(metric=...)`: `similarity` (legacy, default, bit-identical), `hop`, `inverse`, `custom`; non-legacy metrics use the geodesic denominator. Every run emits `*_hop` scalars | `geometry/ollivier_ricci.py`, `pipelines/config.py` (`curvature.consistent_metric`) | `test_legacy_metric_is_unchanged`, `test_metric_consistent_curvature_uses_the_geodesic` |
| F10 | No control for "any readout of the order parameter leads" | Oracle signals `order_param`, `order_param_win`; `add_oracle_signals` derives them from old caches with no rebuild | `pipelines/trajectory.py` | `test_oracle_signal_is_causal` |
| F11 | Free graph family too narrow for the sufficiency test | Graph-free action-marginal controls `act_collision`, `act_entropy`, `act_top_share`, `act_switch_rate` | `geomherd/signals/action_marginal.py` | `test_action_veff_and_collision_on_uniform_actions` |
| F12 | Price graph had 4 nodes | E22 reruns the recall-point evaluation at more assets; w₀ is rescaled by a label-free rule anchored to reproduce 0.25 at the headline design | `suite.py` (`calibrate_threshold`, `assets_scaling`), `experiments/E22_assets_scaling/` | smoke |
| F13 | E04 read `--n-values`, which was never defined | Flag added | `common.py` | smoke |
| F14 | Supplement shipped without configs, runners, tests, README | `scripts/make_supplement.py` packs them, refuses if a runnable experiment lacks a config, scans for identifying strings | `scripts/make_supplement.py` | manual |

## Migration

* `SIGNAL_SCHEMA_VERSION` is `rb1`; new caches are keyed separately and old ones
  stay readable. The legacy `kappa_*`, `beta_minus`, `density`, `veff` names keep
  their definitions, so before/after tables compare like with like.
* The second curvature pass (`*_hop`) roughly doubles geometry time. Set
  `curvature.consistent_metric: none` to skip it.
* `lap_csad` changed direction (LEL rises with densification) and definition;
  `alg_connectivity` keeps the submitted direction.

## Paper side (not code)

* Replace hand-typed design values with the macros in `auto/design_macros.tex`;
  use `\seedsAblation` in the ablation caption and `\gammaThreeNSuper` /
  `\gammaThreeNSub` in §3.3.
* Add `python scripts/check_macros_fresh.py --auto auto --results results || exit 1`
  to `build.sh` before `pdflatex`.
* Relabel the comparators (Samal-style Forman, ORC mean) in any table built
  from the submitted run.

## Verification done

* 17 new tests pass; pre-existing runway-guard (8/8) and end-to-end (4/4) tests pass.
* Legacy curvature is bit-identical to the pre-fix code on a fixed graph.
* Sign lock holds on a reduced-size run (the full-size test needs POT for speed).
* E02, E06 (12 variants), E21 and E22 run end to end on a tiny config and emit
  every new column. Those numbers are wiring checks, not results.

## rb1 rebuild tooling (second batch)

| File | Purpose |
|---|---|
| `prereg/rb1.json`, `prereg/rb1.md` | The pre-registration: designs, held-out evaluation rules, families, eleven hypotheses with predictions and the reading attached to each outcome, and what is not permitted |
| `scripts/rebuild_rb1.py` | `--lock` writes a one-time hash lock on a clean committed tree; a run refuses unless the lock matches and is committed, the tree is clean, the July results are FROZEN, and every config matches its declared design field by field. Stages are logged and resumable; the finished root is FROZEN |
| `geomherd_ext/rb1_gate.py` | Held-out matched-FAR frontier (thresholds from even seeds, scored on odd), the order-parameter oracle row, sufficiency of every curvature channel against the free graph family, the action-marginal family and both (WO-8e rule, time-matched mask, snapshot index as control), the D1 comparison and the beta-minus mechanism fit |
| `scripts/adjudicate_rb1.py` | Reads the result files against the locked rules and writes `verdict.json` / `verdict.md`, copying the pre-declared reading for each outcome |
| `tests/unit/test_rb1_prereg.py` | Consistency of the JSON, design diff, lock behaviour, frozen check, calibration-only thresholds, and every adjudication kind |

Also fixed: `run_meta.json` now records the cache directory hash (the value the
gates take as `--hash`); it previously recorded the payload hash without the
cache version and would not have matched.

## Clean repository (third batch)

* `geomherd/verify/checks.py` restored (the package imported a module that was not in the tree).
* Vicsek sweep guard fixed: it replaced valid eta grids and kept CWS kappa values.
* E21 pairing null is balanced across sweep levels and runs in parallel (`--workers`);
  the shuffle RNG is derived from (sweep value, seed), so results do not depend on the worker count.
* `scripts/write_configs.py` generates every `experiments/E*/config.yaml` from the
  pre-registration; `config_submission.yaml` holds the submission design for the before/after table.
* `MIGRATE.sh` copies data and the frozen July results from the old repository, removes the
  duplicated nested copy, recovers deleted configs into `configs_legacy/`, and commits.
* New README, pyproject (packages both `geomherd` and `geomherd_ext`), requirements, Makefile, .gitignore.
* Verified end to end: a tiny locked pre-registration ran every stage through to `verdict.md`
  and froze the results root; a second run was refused.

## Fixes after the first install attempt

* `MIGRATE.sh` removed each target before copying, so running it with the old repo
  path equal to its own folder deleted `data/`. It now never deletes or overwrites,
  and `bash MIGRATE.sh .` is a supported in-place mode. Recover the lost folder with
  `git restore data`.
* `pyproject.toml` version is PEP 440 (`3.0.0`); `3.0.0rb1` stopped `pip install -e .`.
* `scripts/selftest.py` uses pytest when installed; its fallback treats `pytest.skip`
  as a skip (it raises a BaseException subclass) and expands parametrize.
* Three audit smoke cases still asserted the pre-WO-6 orientation of `kappa_neg_mean`;
  they now follow the mechanism re-declaration (53/53 pass).

## Model fixes after the logic audit (see docs/LOGIC_AUDIT.md)

* `CwsParams`: `imitation_rate`/`imitation_weight` (direct copying of a neighbour),
  `block_kappa`, `seed_block`/`seed_asset`/`seed_strength`/`seed_time`; outputs
  `block_order`, `agent_block`, `coupling`. All off by default; the mean-field model is
  bit-identical (fingerprint test) and the rb1 cache key is unchanged.
* `SubstrateOutput.event_time(kind=...)` and `substrate.event_kind`: `global`,
  `first_block`, `spread`.
* `scripts/logic_probe.py`: identifiability contrast, edge-level sign reading and
  planted-network recovery, with no event labels.
* `tests/unit/test_cws_modular.py`.

## rb2 (see prereg/rb2.md)

* `prereg/rb2.json`, `prereg/rb2_design.json`, `scripts/rebuild_rb2.py`; adjudication kinds
  `design_confirm`, `r2_gap`, `residual_corr`, `enrichment`.
* `scripts/design_scan.py --confirm` re-scores a chosen design on fresh seeds (winner's curse).
* Config `substrate.extra` may override any `CwsParams` field (n_fund included); the default
  path builds exactly the old parameters (tested).
* Privileged community oracle signals `block_order_max`, `block_order_second`; schema `rb2`
  (rb1 signals unchanged; rb1 cache keys move, rb1 results are frozen and stand).
* E23_contagion_spread: the rb2 tranche scored on the `spread` event.
* Platform-independent tests: the mean-field identity test compares against a frozen copy
  of the pre-rb2 simulator on the same machine instead of a stored hash.
* `rb1_gate` no longer crashes on thin tranches: it reports why a family could not be scored.

## Positive-control check after rb2

* `scripts/forecast_check.py`: is herding reaching a second community forecastable at all, at a
  fixed decision time after the first community aligns, on a population whose structure is visible?
  Pass rule fixed in the script: primary oracle (needs true membership) AUROC >= 0.70 with lower
  bound >= 0.60, recovery >= 0.70 on the same runs and window, positive share 0.25-0.75, >= 30 runs.
  It is the precondition rb2 lacked: a test whose positive control fails says nothing about the
  signal under test.
