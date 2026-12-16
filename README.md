# GeomHerd

Code and frozen results for *Curvature Precedes Price: GeomHerd for Forward-Looking
Herding Detection on Agent-Interaction Graphs* (AAAI-27). Extended version with the
technical appendix: [arXiv:2605.11645](https://arxiv.org/abs/2605.11645).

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
| timing against lower alignment thresholds (re-simulates the 400 runs, about a minute) | `scripts/lower_threshold_timing.py` | `results_camera_ready/lower_threshold_timing.json` |
| same-event lead over each comparator (Table 2) | `scripts/paired_by_comparator.py` | `results_camera_ready/paired_by_comparator.csv` |
| every macro and table body | `scripts/emit_camera_ready.py` | `paper/auto/` (macros), `paper/tables/` (tables) |
| Figure 2 | `scripts/make_money_figure.py` | `figures/fig2_money.pdf` |
| Figure 1 | `scripts/make_fig_trace.py` | `figures/fig1_trace.pdf` |
| Figure 3 and appendix Figures 4-5 | `scripts/make_restored_figures.py summarise`, `figures` | `results_camera_ready/veff_xcorr.csv`, `vicsek_protocol.csv`, `restored_summary.json`; `figures/fig3_restored.pdf`, `figA_snapshots.pdf`, `figA_trace.pdf` |
| freshness check | `scripts/check_macros_fresh.py` | fails if any source changed after emission |

`paper/auto/SOURCES.json` fingerprints every file a macro was read from.

## Where the numbers come from

| Paper element | Frozen source |
|---|---|
| Design, headline AUROCs, detector slate, matched-FAR recall, density control, timing | `results_rb1/before_after/E02_lead_time_cws_recall` (submission design, corrected code; `run_meta.json` records commit and geometry hash) |
| Same-event lead quoted in the rebuttal (n = 108) | `results_submission_2026-07/E12_agent_vs_price_lag` (its own design: kappa grid 0.6-1.8, stride 20) |
| Same-event lead over each comparator (Table 2) | `results_camera_ready/paired_by_comparator.csv`, from the before/after panel |
| Augmented CCK sign test | `results_submission_2026-07/E07_augmented_cck` |
| Ablation tranche | `results_submission_2026-07/E06_ablations` (20 seeds per level) |
| Per-snapshot sufficiency test | `results_rb1/rb1_gate` (fixed in advance in `prereg/rb1.json`) |
| Lead at matched FAR, metric and chance variants | `results_camera_ready/` (recomputed, see below) |
| Operating-point sweep (appendix) | `results_submission_2026-07/E05_calibration_sweep` (submitted code version) |
| Figure 3: V_eff against the curvature score on CWS; Vicsek with the submitted protocol | `results_camera_ready/restored/` (per-run series), recomputed by `make restored` (about 30 min on 2 cores); Vicsek config `experiments/E13_vicsek_transfer/config_submitted_protocol.yaml` |
| Contagion channel on beta-minus (appendix) | `results_submission_2026-07/E09_beta_minus_contagion` (September rerun) |

`results_submission_2026-07/` is the state of `results/` after the September 2026
reruns, frozen; E01, E02, E06 and E09 there are not the July runs behind the
submitted PDF (see `docs/CHANGES_AFTER_REVIEW.md`, F2). The `before_after` run was
launched from an uncommitted working tree; its `run_meta.json` records the base commit.

## Numbers recomputed from re-simulated runs

The lead at a matched false-alarm budget and the metric and chance variants of
Section 3.2 need curvature series that the frozen results do not store.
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

## Follow-up study: coupling networks with communities

Not part of the AAAI paper. Under the paper's mean-field coupling every agreement-graph
statistic is a monotone function of graph density, so curvature cannot add to density
there. `scripts/community_study.py` gives the agents a coupling network with four
communities and scores, with the paper's evaluation code, whether curvature adds to
density before the global herding event. It checks itself against five frozen runs,
picks its arms with a pilot that scores no detector, writes `PLAN.json` before the
first scored run, and stores every run in `results_community/runs/`. The findings,
including the negative ones, are in `results_community/REPORT.md`.

```bash
make community WORKERS=2           # pilot, check and 600 runs: about 2-3 h on two cores
make community-summary             # re-score from the saved runs, seconds
```

## Follow-up study 2: does bridge curvature warn before a local herd spreads?

Also not part of the AAAI paper. With four communities, one community usually herds
first. `scripts/spread_study.py` scores, from that local herd onward, whether the edges
joining the herded community to the rest of the population (their curvature and their
density) tell if the herd will spread to a second community. It checks itself against
three saved community-study runs, fixes its event threshold and arms with a pilot that
scores no detector, writes `PLAN.json` before the first scored run, and stores every
run in `results_spread/runs/`. Findings: `results_spread/REPORT.md`.

```bash
make spread WORKERS=2              # check, pilot and ~400 runs: about 1 h on two cores
make spread-summary                # re-score from the saved runs
```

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
