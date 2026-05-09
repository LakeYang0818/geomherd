# GeomHerd

Research code for **geometric quantification of herding** in multi-agent market simulations: discrete curvature on **agent graphs**, stylized-fact baselines, and head-to-head lead-time experiments (see `GeomHerd/experiments/`).

- **License:** MIT ([`pyproject.toml`](pyproject.toml))
- **Python:** 3.10+

## Repository layout

| Path | Role |
|------|------|
| [`GeomHerd/common/`](GeomHerd/common/) | Shared geometry (Ollivier–Ricci), diagnostics, ABM helpers, baselines, forecasting utilities |
| [`GeomHerd/experiments/`](GeomHerd/experiments/) | Everything that **runs the model and conducts training**: E1/E3 drivers, sprint 2/3/4 runners, calibration, diagnostics, ablations, scaling, tools |
| [`GeomHerd/paper_assets/`](GeomHerd/paper_assets/) | Everything that **generates paper resources** from experiment results: figures, tables, macros, audits, preflight |
| [`GeomHerd/configs/`](GeomHerd/configs/) | YAML experiment configs |
| [`GeomHerd/tests/`](GeomHerd/tests/) | pytest suite |
| [`GeomHerd/data/`](GeomHerd/data/) | **Directory skeleton only** (`.gitkeep`); populate locally |
| [`GeomHerd/results/`](GeomHerd/results/) | Per-experiment artefacts (gitignored) |
| [`cloud/`](cloud/) | EC2 launch / sync / teardown helpers |
| [`paper/`](paper/) | LaTeX manuscript |
| [`run_local.sh`](run_local.sh) | Local launcher: pytest gate → E1 + Sprint 2/3/4 |
| [`run_ec2.sh`](run_ec2.sh) | EC2 launcher: pytest gate → sync → launch via `cloud/laptop/*` |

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

Run experiments and tests **from the repo root** so imports resolve (`GeomHerd.common`, `GeomHerd.experiments`, …).

## Quick start

Headline E1 (short smoke):

```bash
python -m GeomHerd.experiments.e1.E1_lead_time_headtohead --quick
```

With an explicit config:

```bash
python -m GeomHerd.experiments.e1.E1_lead_time_headtohead \
  --config GeomHerd/configs/E1_headtohead_v34c_cws_scale2.yaml \
  --quick --n-seeds-per-value 5
```

Full local pipeline (pytest gate → E1 → Sprint 2/3/4):

```bash
bash run_local.sh
```

EC2 pipeline (pytest gate → sync → launch instance):

```bash
bash run_ec2.sh
```

See the docstring in [`GeomHerd/experiments/e1/E1_lead_time_headtohead.py`](GeomHerd/experiments/e1/E1_lead_time_headtohead.py) for flags and output layout.

## Tests

```bash
pytest GeomHerd/tests -q
```

## Configuration

YAML experiment configs live under [`GeomHerd/configs/`](GeomHerd/configs/). Copy or edit a config to point `output_dir` and substrate knobs to your environment.

## Citation

If you use this code in academic work, cite the accompanying paper when available and reference this repository URL.
