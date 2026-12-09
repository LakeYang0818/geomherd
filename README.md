# GeomHerd

<<<<<<< HEAD
Code and frozen results for *Curvature Precedes Price: GeomHerd for Forward-Looking
Herding Detection on Agent-Interaction Graphs* (AAAI-27). Extended version with the
technical appendix: [arXiv:2605.11645](https://arxiv.org/abs/2605.11645).

GeomHerd builds a graph from what agents *do* (windowed action agreement), computes an
Ollivier-style signed edge statistic on it, and monitors the all-edge mean with a
one-sided CUSUM. The repository regenerates every number, table and figure in the
paper from frozen result files; the simulations behind those files can be rerun
from the configs.
=======
Geometric early warning on agent-action graphs, and the audit layer that tests it.

The instrument builds an interaction graph from what agents *do* rather than from
how prices co-move, computes Ollivier–Ricci curvature on it, caches the geometry
once, and evaluates detectors as cheap functionals of that cache. The audit layer
(`geomherd_ext/`) asks whether the curvature channels survive conditioning on the
free statistics of the same graph and on the action stream itself.

> **No results in this file.** Numbers come from a locked, pre-registered run
> (`prereg/rb1.json`) and are read from `results_rb1/verdict.md` and the macros it
> emits. The July 2026 results that back the AAAI-27 submission are kept read-only
> in `results_submission_2026-07/`; quote nothing from there as a current result.
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f

## Install

```bash
python -m venv .venv && source .venv/bin/activate
<<<<<<< HEAD
pip install -e ".[fast,figures,dev]"   # fast = POT (exact transport); scipy fallback otherwise
python scripts/selftest.py             # all tests; uses pytest when installed
```

## Rebuild the paper's numbers (seconds, no simulation)

```bash
make paper-assets
```

which runs, in order:

| Step | Script | Writes |
|---|---|---|
| analyses on the frozen panels | `scripts/camera_ready_analyses.py` | `results_camera_ready/` |
| timing against lower alignment thresholds (re-simulates the 400 runs, about a minute) | `scripts/lower_threshold_timing.py` | `results_camera_ready/lower_threshold_timing.json` |
| every macro and table body | `scripts/emit_camera_ready.py` | `paper/auto/` |
| Figure 2 | `scripts/make_money_figure.py` | `figures/fig2_money.pdf` |
| Figure 1 | `scripts/make_fig_trace.py` | `figures/fig1_trace.pdf` |
| freshness check | `scripts/check_macros_fresh.py` | fails if any source changed after emission |

`paper/auto/SOURCES.json` fingerprints every file a macro was read from.

## Where the numbers come from

| Paper element | Frozen source |
|---|---|
| Design, headline AUROCs, detector slate, matched-FAR recall, density control, timing | `results_rb1/before_after/E02_lead_time_cws_recall` (submission design, corrected code; `run_meta.json` records commit and geometry hash) |
| Same-event lead quoted in the rebuttal (n = 108) | `results_submission_2026-07/E12_agent_vs_price_lag` (its own design: kappa grid 0.6-1.8, stride 20) |
| Augmented CCK sign test | `results_submission_2026-07/E07_augmented_cck` |
| Ablation tranche | `results_submission_2026-07/E06_ablations` (20 seeds per level) |
| Per-snapshot sufficiency test | `results_rb1/rb1_gate` (fixed in advance in `prereg/rb1.json`) |
| Lead at matched FAR, metric and chance variants | `results_camera_ready/` (recomputed, see below) |
| Operating-point sweep (appendix) | `results_submission_2026-07/E05_calibration_sweep` (submitted code version) |

`results_submission_2026-07/` is the state of `results/` after the September 2026
reruns, frozen; E01, E02, E06 and E09 there are not the July runs behind the
submitted PDF (see `docs/CHANGES_AFTER_REVIEW.md`, F2). The `before_after` run was
launched from an uncommitted working tree; its `run_meta.json` records the base commit.

## Numbers recomputed from re-simulated runs

The lead at a matched false-alarm budget and the metric and chance variants of
Table 3 need curvature series that the frozen results do not store.
`scripts/camera_ready_geometry.py` re-simulates the runs from config and seeds,
recomputes the series up to the event (or pseudo-cut), checks the pre-event scores
against the frozen before/after panel, and writes
`results_camera_ready/matched_far_lead.csv` and `results_camera_ready/metric_variants.csv`
(per-run arrays and the checks in `results_camera_ready/geometry/`). No cache is needed;
it takes about an hour on two cores.

```bash
make cr-geometry WORKERS=2
make paper-assets
```

## Fresh-seed replication

`scripts/replicate_new_seeds.py` re-simulates the headline design on seeds the paper
never used (80-159 per coupling level) and scores pre-event AUROC, recall at the frozen
matched-FAR thresholds and the same-event lead over the price side with the same
evaluation code. It first checks that it reproduces five frozen runs exactly, and
writes `PLAN.json` before the first run.

```bash
python scripts/replicate_new_seeds.py --check
python scripts/replicate_new_seeds.py          # all cores, resumable
```

## Rerunning a simulation from scratch

```bash
python experiments/E02_lead_time_cws_recall/run.py \
    --config experiments/E02_lead_time_cws_recall/config_submission.yaml \
    --results results_new --cache cache/traces --workers 8
```

Every run writes `config_used.yaml` and `run_meta.json`, refuses to start without a
config, and refuses to write into a folder marked `FROZEN`.
=======
pip install -e ".[fast,dev]"        # fast = POT exact transport; dev = pytest, ruff
python scripts/selftest.py          # runs every test, pytest not required
```

## Moving from the old repository

```bash
bash MIGRATE.sh /path/to/old/geom-herd-traders-1    # add --with-cache to copy cache/
```

Copies `data/`, `figures/` and the frozen July results, deduplicates the nested
copy of the latter, recovers the configs the old repo deleted into
`configs_legacy/` (reference only), and makes the first commit.

## The rb1 run

```bash
python scripts/rebuild_rb1.py --lock           # once: hashes prereg/rb1.json
git add prereg/rb1.lock && git commit -m "lock rb1 pre-registration"
python scripts/rebuild_rb1.py --dry-run        # every guard, no compute
python scripts/rebuild_rb1.py --workers 8      # resumable; ends by freezing results_rb1/
```

It refuses to start unless the lock matches and is committed, the tree is clean,
the July results are frozen, and every config matches its declared design. Then it
runs the experiments, the `rb1_gate`, the macro emitter and its freshness check,
and `scripts/adjudicate_rb1.py`, which writes `results_rb1/verdict.md` with the
reading the pre-registration attached to each outcome.

Configs are generated from the pre-registration, never edited by hand:
`python scripts/write_configs.py --force`.
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f

## Layout

| Path | Contents |
|---|---|
<<<<<<< HEAD
| `geomherd/` | substrates (CWS, Vicsek), agent graph, curvature, detectors, evaluation, statistics, baselines, cache, experiment runner |
| `geomherd_ext/` | audit layer: held-out matched-FAR frontier, sufficiency tests, runway guards |
| `experiments/E*/` | `run.py` stub and configs per experiment |
| `prereg/` | the rb1 pre-registration behind `results_rb1/` |
| `scripts/` | analyses, emitter, figures, cache builder, rb1 rebuild, supplement packer |
| `tests/` | unit, integration, audit and data-integrity tests |
| `docs/CHANGES_AFTER_REVIEW.md` | every code fix made after the reviews, and why |

## Conventions worth knowing

* The legacy curvature uses the edge weight as its distance (d = w), which is not a
  metric; every run also emits the shortest-path (hop) variant as `*_hop`.
* Discrimination is scored on a continuous statistic. "Whole run" includes the
  post-event period; "pre-event" uses only snapshots before the event, with a
  time-matched pseudo-cut for runs without one.
* No AUROC is flipped; directions come from `geomherd/evaluation/orientation.py`.

## Citation

```bibtex
@inproceedings{yang2027geomherd,
  title     = {Curvature Precedes Price: {GeomHerd} for Forward-Looking Herding Detection
               on Agent-Interaction Graphs},
  author    = {Yang, Lake and Su, Junwei and Zeng, Jingfeng and Lu, Wenhao and
               Qian, Xingzhi and Zhang, Weitong and Wu, Chuan and Jin, Dunhong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Extended version: arXiv:2605.11645}
}
```
=======
| `geomherd/` | substrates (CWS, Vicsek), agent graph, curvature, sign decomposition, Ricci flow, signals, detectors, evaluation, statistics, baselines, cache |
| `geomherd_ext/` | the audit layer: matched-FAR frontier, runway, mechanism orientation, exchangeability gates WO-3 to WO-8e, `rb1_gate` |
| `experiments/E*/` | one `run.py` stub and one `config.yaml` per experiment; the registry maps ids to functions |
| `prereg/` | `rb1.json` (source of truth), `rb1.md` (explanation), `rb1.lock` once locked |
| `scripts/` | rebuild orchestrator, adjudicator, macro emitter and freshness check, supplement packer, config writer |
| `tests/` | unit, integration, audit and data-integrity tests |
| `tools/` | price and synthetic-data fetchers for the on-chain track |
| `docs/` | `REBUTTAL_FIXES.md` (what changed after the audit and why), current state, roadmap |

## Invariants

1. One geometry pass, many detectors; adding or redefining a signal bumps
   `SIGNAL_SCHEMA_VERSION` so the cache re-keys.
2. The legacy curvature uses similarity as distance (d = w), which is not a
   metric. Every run also emits the metric-consistent `*_hop` curvature; claims
   should rest on that one.
3. Discrimination is scored on a continuous statistic, and early-warning claims
   on the pre-event score (`auroc_pre_event`), never on the whole run.
4. Every operating point is set on held-out runs and compared at a matched
   false-alarm rate; a conditional lead is never reported without the censored lead.
5. Directions come from `evaluation/orientation.py`. No AUROC is flipped.
6. Every run writes `config_used.yaml` and `run_meta.json`; a run refuses to start
   without a config, and refuses to write into a folder marked FROZEN.
7. Every emitted number has a provenance sidecar; `scripts/check_macros_fresh.py`
   stops a build whose macros are older than their results.
8. A threshold sweep is a sensitivity curve to publish, never a point to choose.

## Data hazard

`tools/make_synthetic_depeg.py` writes the exact schema a real pull produces, with
a known lead baked in, and drops `SYNTHETIC_PROVENANCE.json` beside its output.
Run `scripts/realdata_provenance.py` before anything is called a historical result.
>>>>>>> ca20d4074abbafe4fd4010634045ee6c3c4fdd5f
