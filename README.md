# GeomHerd

Geometric early warning on agent-action graphs, and the audit layer that tested it.

The instrument builds an interaction graph from what agents *do* rather than from
how prices co-move, computes Ollivier-Ricci curvature on it, caches the geometry
once, and evaluates detectors as cheap functionals of that cache. The audit layer
asks whether the curvature channels survive conditioning on the free statistics of
the same graph.

> **Results are not reproduced in this file.** The repository README previously
> carried headline numbers that later audits withdrew, and defect D5 records it as
> unsafe to ship for exactly that reason. Numbers belong in
> `GEOMHERD_CURRENT_STATE.md`, which is provenance-tagged, or regenerated from the
> claim ledger via `scripts/emit_paper_macros.py`. Nothing is hand-typed.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures]"
```

Extras: `figures` (matplotlib), `transport` (POT, for exact Ollivier transport —
there is a scipy fallback without it), `dev` (pytest, ruff).

## Check the wiring

```bash
make test-audit           # 53 known-answer audit cases, no cache, no network
make test-fast            # unit and integration, skipping substrate simulations
make lint
```

`make test-audit` is the fastest honest signal that the tree is sound. Each case
returns an evidence string rather than a bare pass; read those with `-rA`.

## Run the pipeline

```bash
python scripts/selftest.py                                # ~40s
python experiments/E01_lead_time_cws/run.py --smoke       # ~3 min, wiring check
python scripts/build_cache.py --workers 8                 # the expensive step, resumable
python experiments/E01_lead_time_cws/run.py --workers 8   # seconds, off the cache
python scripts/run_gate.py                                # claim ledger, non-zero exit on failure
```

The audit layer is read-only over the cache and simulates nothing:

```bash
python -m geomherd_ext.wo8_gate  --cache cache/traces --hash ea157f31545d3223 \
    --baseline-steps 150 --n-perm 200 --out results/wo8
python -m geomherd_ext.wo8d_gate --cache cache/traces --hash ea157f31545d3223 \
    --baseline-steps 150 --out results/wo8d
python scripts/substrate_probe.py --sweep-topology
python scripts/realdata_provenance.py --actions ... --prices ...
```

**Pin `--hash`.** Unpinned runs now select on schema richness before trace count
(`geomherd_ext.adapter.select_tranche`), which stops a stale tranche winning a tie,
but a pinned hash is what makes a result quotable. See `docs/CHANGES.md`.

## Layout

See `docs/ARCHITECTURE.md`. In short: `geomherd/` is the core library,
`geomherd_ext/` is the audit layer that reads its cache, `experiments/E*/` is one
directory per experiment, and `tests/` covers unit, integration, data integrity and
the audit suites.

## Documents

| file | contents |
|---|---|
| `GEOMHERD_CURRENT_STATE.md` | what was built, what it measured, every number with a provenance tag |
| `GEOMHERD_PROPOSAL_ROADMAP.md` | the programme, the module stack, the use cases |
| `docs/ARCHITECTURE.md` | repository layout and the invariants it encodes |
| `docs/CHANGES.md` | what the restructure changed, and how it was verified |

## Invariants that must not be relitigated

1. One geometry pass, many detectors.
2. Similarity **is** distance in the curvature denominator. Reversing it inverts
   the signal. This is also defect D1: curvature magnitudes are upper bounds until
   restated under a metric-consistent convention.
3. Discrimination is scored on a continuous statistic, never on a binarised alarm.
4. Exact sign-flip permutation tests, corrected across the comparator family.
5. Every emitted number carries a provenance sidecar.
6. Deterministic replay from a master seed, one numerical thread per trajectory.
7. The mechanism orientation is justified by the calm-pool coefficient, never by
   discrimination, and every gate in a comparison runs with the same setting.
8. A threshold sweep is a sensitivity curve to publish, never a point to choose.

## Data hazard

`tools/make_synthetic_depeg.py` writes the exact schema a real pull produces, with
a known lead baked in. It now writes `SYNTHETIC_PROVENANCE.json` beside its output
and prints a banner. Run `scripts/realdata_provenance.py` before anything that will
be called a historical result, every time.
