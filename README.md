# GeomHerd

Research code for **geometric quantification of herding** in multi-agent market simulations: discrete curvature on **agent graphs**, stylized-fact baselines, and head-to-head lead-time experiments (see `MAGeomHerd/experiments/`).

- **License:** MIT ([`pyproject.toml`](pyproject.toml))
- **Python:** 3.10+

## Repository layout

| Path | Role |
|------|------|
| [`common/`](common/) | Shared geometry (e.g. Ollivier–Ricci), diagnostics, ABM helpers, baselines, forecasting utilities |
| [`MAGeomHerd/`](MAGeomHerd/) | Experiment drivers, YAML configs, tests, paper asset scripts |
| [`scripts/`](scripts/) | Table builders, calibration helpers, sweeps, paper macro utilities |
| [`MAGeomHerd/data/`](MAGeomHerd/data/) | **Directory skeleton only** (`.gitkeep`). Raw datasets and caches are **not** shipped; populate locally under the same paths if your workflow needs them |

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

Heavy ML / Ricci / JAX stacks are optional extras (see [`pyproject.toml`](pyproject.toml)):

```bash
pip install ".[ml]"    # large dependency set
pip install ".[docs]" # README → PDF helpers
```

Run experiments and tests **from the repo root** so imports resolve (`MAGeomHerd`, `common`, …).

## Quick start (E1)

Example head-to-head run (short smoke configuration):

```bash
python -m MAGeomHerd.experiments.E1_lead_time_headtohead --quick
```

With an explicit config:

```bash
python -m MAGeomHerd.experiments.E1_lead_time_headtohead \
  --config MAGeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml \
  --quick --n-seeds-per-value 5
```

See the module docstring in [`MAGeomHerd/experiments/E1_lead_time_headtohead.py`](MAGeomHerd/experiments/E1_lead_time_headtohead.py) for flags and output layout.

## Tests

```bash
pytest MAGeomHerd/tests -q
```

## Configuration

YAML experiment configs live under [`MAGeomHerd/configs/`](MAGeomHerd/configs/). Copy or edit a config to point `output_dir` and substrate knobs to your environment.

## Citation

If you use this code in academic work, cite the accompanying paper when available and reference this repository URL.
