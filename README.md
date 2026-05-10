# GeomHerd

[Python 3.10+](https://www.python.org/)  
[License: MIT](LICENSE)  
[Package](pyproject.toml)

---

```
                         ┌──────────────────────────────────────────────────────────────┐
                         │                      GeomHerd                                │
                         │                                                              │
   YAML configs          │   ┌──────────┐   ┌─────────────┐   ┌──────────┐   ┌────────┐ │
   + local data          │   │  ABM /   │   │  Agent graph│   │ Curvature│   │  E1 /  │ │
   ──────────────────────►│  │ LLM sim  ├──►│  +orderparam├──►│ + pinch  ├──►│  E3 /  │ │
                         │   │ (step)   │   │  +stylized  │   │  metrics │   │ sprints│ │
                         │   └──────────┘   └─────────────┘   └──────────┘   └────────┘ │
                         │        ▼                 ▼                ▼             ▼    │
                         │   trajectories      NetworkX /        κ, τ_sing    summaries,│
                         │   (gitignored)      diagnostics       detectors     bundles  │
                         └──────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
                                    paper/  +  GeomHerd/paper_assets/
```

## Quick start

### 1. Environment

From the **repository root** (imports assume `GeomHerd` on `PYTHONPATH`):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt    # core stack (numpy, torch, networkx, …)
pip install -e .                   # editable `geom-herd` package
```

Optional extras

```bash
pip install ".[ml]"     # JAX, GraphRicciCurvature, SB3, wandb, … (large)
pip install ".[docs]"   # README → PDF helpers (markdown, pymupdf)
```

### 2. Environment variables (LLM / cloud)

Copy `[.env.example](.env.example)` to `.env` and fill keys as needed. For cheap local runs, `GEOMHERD_LLM_MODE=mock` avoids live LLM calls.

### 3. Smoke the headline experiment

```bash
python -m GeomHerd.experiments.e1.E1_lead_time_headtohead --quick
```

With an explicit config:

```bash
python -m GeomHerd.experiments.e1.E1_lead_time_headtohead \
  --config GeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml \
  --quick --n-seeds-per-value 5
```

CLI flags and output layout are documented in the module docstring:

`[GeomHerd/experiments/e1/E1_lead_time_headtohead.py](GeomHerd/experiments/e1/E1_lead_time_headtohead.py)`.

### 4. Full local pipeline (tests → E1 → sprints)

```bash
bash run_local.sh
```

Environment knobs (see script header): `SKIP_TESTS`, `RUN_E1`, `RUN_SPRINT2`, `RUN_SPRINT3`, `RUN_SPRINT4`, `FOREGROUND`, `PYTHON`.

EC2 variant:

```bash
bash run_ec2.sh
```

## Repository layout


| Path                                               | Role                                                                                                                                    |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `[GeomHerd/common/](GeomHerd/common/)`             | Geometry (Ollivier–Ricci), ABM helpers, baselines, forecasting utilities, statistics                                                    |
| `[GeomHerd/experiments/](GeomHerd/experiments/)`   | **Drivers**: E1/E3, sprint 2–4 runners, calibration, diagnostics, ablations, scaling                                                    |
| `[GeomHerd/paper_assets/](GeomHerd/paper_assets/)` | Figures, tables, macros, audits, preflight — **paper-facing** outputs                                                                   |
| `[GeomHerd/configs/](GeomHerd/configs/)`           | YAML experiment configs (`llm_agent.yaml`, E1 variants, Vicsek, …)                                                                      |
| `[GeomHerd/tests/](GeomHerd/tests/)`               | `pytest` suite (~40 tests)                                                                                                              |
| `[GeomHerd/data/](GeomHerd/data/)`                 | **Skeleton only** (`.gitkeep`); populate locally or via your ingest pipeline                                                            |
| `[GeomHerd/results/](GeomHerd/results/)`           | Per-run artefacts (**gitignored**)                                                                                                      |
| `[GeomHerd/golden/](GeomHerd/golden/)`             | Optional human **τ** labels for LLM cascade onset (`llm_cascades.json`; reserved for `combined_tau_star`, not wired into E1 by default) |
| `[cloud/](cloud/)`                                 | EC2 launch / sync / teardown helpers                                                                                                    |
| `[paper/](paper/)`                                 | LaTeX manuscript                                                                                                                        |


Sprint-oriented notes:

- `[GeomHerd/experiments/sprint2/sprint2_README.md](GeomHerd/experiments/sprint2/sprint2_README.md)`
- `[GeomHerd/experiments/sprint3/README.md](GeomHerd/experiments/sprint3/README.md)`
- `[GeomHerd/experiments/sprint4/README.md](GeomHerd/experiments/sprint4/README.md)`

## Tests

```bash
pytest GeomHerd/tests -q --strict-markers
```

Optional coverage:

```bash
pytest GeomHerd/tests -q --cov=GeomHerd --cov-report=term-missing
```

Some tests exercise heavier numerics (e.g. ORC performance); ensure the same `requirements.txt` stack is installed before reporting failures.

## Paper & citation

- If you use this code in academic work, cite the accompanying paper when available and include this repository URL.

## License

[MIT](LICENSE) — see `[pyproject.toml](pyproject.toml)` for package metadata and optional dependency groups.