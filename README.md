# GeomHerd

A measurement instrument for emergent coordination in multi-agent systems.

GeomHerd reads a simulation's **action stream**, builds a time-varying
agent-interaction graph (agents linked when they act alike), and measures the
**Ollivier-Ricci curvature** of that graph. Positive curvature marks a
tightening herd; negative curvature marks the bridges along which a shock
propagates. Those curvature signals feed sequential detectors that emit a
timestamped alarm.

The claim under test is that this alarm fires **before** price-based detectors,
because the agent graph is causally upstream of prices.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

`POT` is a **hard dependency for realistic runtimes**. Without it the exact
SciPy transport fallback keeps every number correct but runs roughly 20-50x
slower. Confirm it loaded:

```bash
python -c "from geomherd.geometry import has_pot; print('POT:', has_pot())"
```

## The one thing to understand

Geometry is computed **once** per (sweep value, seed) and cached. Every
experiment, every operating point and every table is a cheap functional of that
cache. The cache key hashes the substrate, the graph kernel and the curvature
settings, but deliberately **not** the detector settings -- so re-running a
detector sweep costs seconds, not hours.

```
substrate -> actions -> agent graph -> curvature -> CACHE -> detectors -> tables
                                                      ^
                                        the only expensive step
```

## Quick start

```bash
python scripts/selftest.py                                   # ~40s, no pytest needed
python experiments/E01_lead_time_cws/run.py --smoke           # ~3 min, wiring check
python scripts/build_cache.py --workers 8                     # the expensive step
python experiments/E01_lead_time_cws/run.py --workers 8       # seconds, off the cache
python scripts/run_gate.py                                    # claim ledger, exits non-zero on failure
```

See `docs/RUNBOOK.md` for the full ordered sequence with wall-clock estimates.

## Layout

| Path | What lives there |
|---|---|
| `geomherd/geometry/` | transport, Ollivier-Ricci, agent graph, sign decomposition, Ricci flow |
| `geomherd/substrates/` | CWS multi-asset market, Vicsek flocking |
| `geomherd/detectors/` | CUSUM, Kendall-tau, z-score, EWMA, Scheffer CSD |
| `geomherd/baselines/` | eight comparators behind a declarative registry |
| `geomherd/statistics/` | bootstrap, exact permutation, Holm, AUROC, HAC and cluster-robust SE |
| `geomherd/cache/` | the content-hashed trace cache |
| `geomherd/evaluation/` | lead, recall, FAR, ARL0, score-AUROC, paired tests |
| `geomherd/experiments/` | experiment implementations |
| `experiments/E*/` | one directory per experiment: config, runner, README |
| `docs/` | runbook, decisions, results log |

## Invariants

1. One geometry pass, many detectors.
2. `d(i,j) = w(i,j)` -- similarity **is** distance. Reversing it inverts the signal.
3. AUROC on a continuous score, never on a binarised alarm.
4. Exact sign-flip permutation p-values, Holm-corrected across the baseline family.
5. Every emitted macro carries a provenance sidecar. No hard-coded results.
6. Deterministic replay from a master seed; one numpy thread per trajectory.
