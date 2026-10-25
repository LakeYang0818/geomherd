# GeomHerd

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

## Install

```bash
python -m venv .venv && source .venv/bin/activate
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

## Layout

| Path | Contents |
|---|---|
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
