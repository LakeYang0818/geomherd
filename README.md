# GeomHerd

**A measurement instrument for emergent coordination in multi-agent systems.**

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![status](https://img.shields.io/badge/status-research%20artifact-informational)
![license](https://img.shields.io/badge/license-TBD-lightgrey)

GeomHerd reads a simulation's **action stream**, builds a time-varying
agent-interaction graph (agents linked when they act alike), and measures the
**Ollivier–Ricci curvature** of that graph. Positive curvature marks a
tightening herd; negative curvature marks the bridges along which a shock
propagates. Those curvature signals feed sequential detectors that emit a
timestamped alarm.

The claim under test: this alarm fires **before** price-based detectors,
because the agent graph is causally upstream of prices.

<p align="center">
  <img src="docs/fig_money.png" alt="GeomHerd headline results: the curvature score separates regimes at AUROC 0.92 while price baselines sit at chance; on the same event the agent-graph alarm fires a median 80 steps before the price alarm." width="88%">
</p>

## Results at a glance

Headline numbers on the Cividino–Sornette continuous-spin (CWS) agent-based
market. Every figure is emitted with a provenance sidecar and re-checked by the
claim ledger (`scripts/run_gate.py`) — nothing here is hand-typed.

| Claim | Result |
|---|---|
| **Regime discrimination** (continuous curvature score, supercritical vs subcritical) | **AUROC 0.921** &nbsp;[0.894, 0.946] — every price-correlation-graph baseline sits at chance |
| **Lead before order-parameter onset** (recall operating point) | median **+213 steps** [179, 247] |
| **Upstream proof** (same event, both alarms fire) | agent-graph alarm first on **68%** of **361** paired trajectories, median **+80 steps** [60, 120], sign-flip _p_ < 10⁻⁴ |
| **Matched-false-alarm lead** vs the two closest geometric price-graph detectors | **+140 steps each**, Holm-significant across the baseline family |
| **Contagion channel** (β₋, negative-curvature bridges) | selective early warning, median **+453 steps** before onset; sign-corrected AUROC **0.898** |
| **Out-of-domain transfer** (Vicsek flocking) | curvature sign structure moves monotonically across the order–disorder transition, where the price-graph baselines cannot be built at all |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # library + core deps (numpy, scipy, matplotlib, PyYAML)
pip install -e ".[fast]"    # + POT: exact 1-Wasserstein via LP, ~20-50x faster
pip install -e ".[all]"     # + POT + pytest
```

`POT` is a **hard dependency for realistic runtimes**. Without it the exact
SciPy transport fallback keeps every number correct but runs roughly 20–50×
slower. Confirm what loaded:

```bash
python -c "from geomherd.geometry import has_pot; print('POT:', has_pot())"
```

No build step and no packaging needed to *reproduce* — a plain
`pip install -r requirements.txt` also works; `pip install -e .` just makes
`import geomherd` available from anywhere.

## The one thing to understand

Geometry is computed **once** per (sweep value, seed) and cached. Every
experiment, every operating point and every table is a cheap functional of that
cache. The cache key hashes the substrate, the graph kernel and the curvature
settings, but deliberately **not** the detector settings — so re-running a
detector sweep costs seconds, not hours.

```
substrate -> actions -> agent graph -> curvature -> CACHE -> detectors -> tables
                                                      ^
                                        the only expensive step
```

## Quick start

```bash
python scripts/selftest.py                              # ~40s, no pytest needed
python experiments/E01_lead_time_cws/run.py --smoke     # ~3 min, wiring check
python scripts/build_cache.py --workers 8               # the expensive step
python experiments/E01_lead_time_cws/run.py --workers 8 # seconds, off the cache
python scripts/run_gate.py                              # claim ledger, non-zero exit on failure
```

Prefer a one-liner? `./run.sh` runs the whole ordered pipeline; `QUICK=1
./run.sh` does just the smoke pass. `make help` lists the same steps as targets.

## Reproduce the paper

```bash
# 0. environment
python -m venv .venv && source .venv/bin/activate && pip install -e ".[fast]"

# 1. sanity: tests + a tiny end-to-end run
make selftest          # or: python scripts/selftest.py
make smoke             # or: QUICK=1 ./run.sh

# 2. the expensive step, once (resumable — interrupt and re-run to continue)
make cache             # or: python scripts/build_cache.py --workers 8

# 3. headline experiments off the cache, then the gate
./run.sh               # selftest -> cache -> E01/E12/E02/E21 -> run_gate

# 4. rebuild the headline figure from the fresh results
make figures           # or: python scripts/make_money_figure.py
```

`scripts/run_gate.py` prints the claim-by-claim scoreboard and **exits non-zero
if any necessary claim regresses**, so it doubles as a reproduction check. See
`docs/RUNBOOK.md` for the full ordered sequence with wall-clock estimates.

## Repository layout

| Path | What lives there |
|---|---|
| `geomherd/geometry/` | transport, Ollivier–Ricci, agent graph, sign decomposition, Ricci flow |
| `geomherd/substrates/` | CWS multi-asset market, Vicsek flocking |
| `geomherd/detectors/` | CUSUM, Kendall-τ, z-score, EWMA, Scheffer CSD |
| `geomherd/baselines/` | eight comparators behind a declarative registry |
| `geomherd/statistics/` | bootstrap, exact permutation, Holm, AUROC, HAC and cluster-robust SE |
| `geomherd/cache/` | the content-hashed trace cache |
| `geomherd/evaluation/` | lead, recall, FAR, ARL0, score-AUROC, paired tests |
| `geomherd/experiments/` | experiment implementations |
| `experiments/E*/` | one directory per experiment: config, runner, README |
| `scripts/` | `build_cache.py`, `make_money_figure.py`, `run_gate.py`, `selftest.py`, … |
| `docs/` | runbook, decisions, results log |

## Requirements

- **Python** ≥ 3.9, on Linux / macOS / Windows.
- Core: `numpy`, `scipy`, `matplotlib`, `PyYAML` (installed automatically).
- Recommended: `POT` for fast exact transport (`.[fast]` extra).
- Runs on CPU; parallelism is process-level (`--workers`), one NumPy thread per
  trajectory for deterministic replay.

## How results are validated

Claims live in a ledger, not in prose. `scripts/run_gate.py` loads the ledger,
reads each experiment's `summary.json`, grades every claim against its target
(with bootstrap / permutation CIs where relevant), writes a `scoreboard.jsonl`,
and **exits non-zero if a necessary claim fails**. Re-running the gate after a
change is how you tell whether the paper still holds.

## Invariants

1. One geometry pass, many detectors.
2. `d(i,j) = w(i,j)` — similarity **is** distance. Reversing it inverts the signal.
3. AUROC on a continuous score, never on a binarised alarm.
4. Exact sign-flip permutation p-values, Holm-corrected across the baseline family.
5. Every emitted macro carries a provenance sidecar. No hard-coded results.
6. Deterministic replay from a master seed; one NumPy thread per trajectory.

## Citing

This code accompanies the paper *GeomHerd: Forward-Looking Herding
Quantification via Ricci-Flow Geometry on Agent-Interaction Graphs* (under
review). A BibTeX entry will be added on publication.

## License

**TODO:** choose a license (e.g. MIT or Apache-2.0), add a `LICENSE` file at the
repo root, and set the `license` field in `pyproject.toml`. Until a license is
added, all rights are reserved by the authors.
