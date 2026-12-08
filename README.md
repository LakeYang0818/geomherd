# GeomHerd

Code and frozen results for *Curvature Precedes Price: GeomHerd for Upstream Herding
Detection on Agent-Interaction Graphs* (AAAI-27).

GeomHerd builds a graph from what agents *do* (windowed action agreement), computes an
Ollivier-style signed edge statistic on it, and monitors the all-edge mean with a
one-sided CUSUM. The repository regenerates every number, table and figure in the
paper from frozen result files; the simulations behind those files can be rerun
from the configs.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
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
| every macro and table body | `scripts/emit_camera_ready.py` | `paper/auto/` |
| Figure 2 | `scripts/make_money_figure.py` | `figures/fig2_money.{pdf,png}` |
| Figure 1 | `scripts/make_fig_trace.py` | `figures/fig1_trace.{pdf,png}` |
| freshness check | `scripts/check_macros_fresh.py` | fails if any source changed after emission |

`paper/auto/SOURCES.json` fingerprints every file a macro was read from.

## Where the numbers come from

| Paper element | Frozen source |
|---|---|
| Design, headline AUROCs, detector slate, matched-FAR recall, density control, timing | `results_rb1/before_after/E02_lead_time_cws_recall` (submission design, corrected code; `run_meta.json` records commit and geometry hash) |
| Same-event lead quoted in the rebuttal (n = 108) | `results_submission_2026-07/E12_agent_vs_price_lag` (its own design: kappa grid 0.6-1.8, stride 20) |
| Augmented CCK sign test | `results_submission_2026-07/E07_augmented_cck` |
| Ablation tranche | `results_submission_2026-07/E06_ablations` (20 seeds per level) |
| Per-snapshot sufficiency test | `results_rb1/rb1_gate` (pre-registered in `prereg/rb1.json`) |

`results_submission_2026-07/` is the state of `results/` after the September 2026
reruns, frozen; E01, E02, E06 and E09 there are not the July runs behind the
submitted PDF (see `docs/CHANGES_AFTER_REVIEW.md`, F2). The `before_after` run was
launched from an uncommitted working tree; its `run_meta.json` records the base commit.

## Runs that need the geometry cache

These recompute geometry or re-threshold traces; run them where `cache/traces` lives
(POT strongly recommended). `make paper-assets` picks the outputs up automatically;
until then the paper prints a bold FIXME at each affected number.

```bash
make cr-runs WORKERS=8
```

| Run | Config | Output |
|---|---|---|
| metric 1 - w | `experiments/E02_lead_time_cws_recall/config_cr_one_minus_w.yaml` | `results_camera_ready_runs/one_minus_w/` |
| metric -log w | `.../config_cr_neg_log_w.yaml` | `results_camera_ready_runs/neg_log_w/` |
| chance-adjusted edges | `.../config_cr_chance_adjusted.yaml` | `results_camera_ready_runs/chance_adjusted/` |
| operating-point sweep | `experiments/E05_calibration_sweep/config_cr_submission.yaml` | `results_camera_ready_runs/calibration/` |
| lead at matched FAR | `scripts/matched_far_lead.py --hash 42b06532a0bfd139` | `results_camera_ready/frontier_submission_design.csv` |

## Rerunning a simulation from scratch

```bash
python experiments/E02_lead_time_cws_recall/run.py \
    --config experiments/E02_lead_time_cws_recall/config_submission.yaml \
    --results results_new --cache cache/traces --workers 8
```

Every run writes `config_used.yaml` and `run_meta.json`, refuses to start without a
config, and refuses to write into a folder marked `FROZEN`.

## Layout

| Path | Contents |
|---|---|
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
