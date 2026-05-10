# GeomHerd

Forward-looking herding quantification via Ricci flow geometry on agent
interaction graphs in multi-agent financial simulators.

## What is this

GeomHerd is the geometric early-warning pipeline behind the paper
*"GeomHerd: A Forward-looking Herding Quantification via Ricci Flow Geometry
on Agent Interactive Simulations."* The library:

- builds dynamic agent-interaction graphs from action streams produced by
  agent-based models (CWS Cividino-Sornette, Vicsek, LLM-driven), or from
  real-world disclosure data (13F-style fund holdings);
- computes discrete Ollivier-Ricci curvature with exact 1-Wasserstein via
  linear programming, plus a Sinkhorn fallback for very large graphs;
- decomposes the curvature into a herding-side scalar `kappa_pos_mean` and
  a contagion-side scalar `beta_minus`, each fed into a one-sided CUSUM
  detector OR-combined with a Kendall-tau slope test;
- evaluates the resulting alarms against a slate of seven price-graph and
  trading-flow baselines (CSAD, LSV, Sandhu, Srinivasan, Lap-CSAD, Jiang,
  AA-MI), with paired-bootstrap lead-time differences on co-firing
  trajectories.

## Install

```bash
git clone https://github.com/geomherd-contributors/geomherd.git
cd geomherd
pip install -e ".[dev,figures]"
```

For the optional substrates and forecasting head:

```bash
pip install -e ".[dev,figures,forecasting,substrates_llm]"
```

The hard dependencies install fine on Linux and macOS. The `forecasting`
extra pulls PyTorch; the `substrates_llm` extra pulls boto3 for AWS Bedrock
access.

## Quickstart

```python
import numpy as np
from geomherd.geometry import AgentGraphConfig, agent_graph_trajectory
from geomherd.detectors import OneSidedCUSUM

rng = np.random.default_rng(42)
T, N = 600, 30
actions = rng.choice([-1, 0, 1], size=(T, N))

traj = agent_graph_trajectory(
    actions,
    snap_every=10,
    cfg=AgentGraphConfig(edge_semantic="action_corr",
                         edge_weight="binary",
                         window=100,
                         sparsification="threshold",
                         threshold=0.5),
)

detector = OneSidedCUSUM(direction="up", baseline_window=20,
                         k_sigma=2.0, h_sigma=4.0)
detector.fit_baseline(traj["kappa_pos_mean"])
alarm_idx = detector.detect(traj["kappa_pos_mean"])
print(f"alarm at snapshot {alarm_idx} (t = {traj['snap_times'][alarm_idx]})")
```

## Documentation

- [`docs/PROJECT_ARCHITECTURE_AND_RUNBOOK.md`](docs/PROJECT_ARCHITECTURE_AND_RUNBOOK.md) — architecture, modules, experiments E01–E20, how to run, reproducibility, compute, macro map
- [`docs/RESULTS_STATUS_AND_ROADMAP.md`](docs/RESULTS_STATUS_AND_ROADMAP.md) — experimental results status, gaps, Sprint gates, producer wiring todos, roadmap

## Run everything (train + tests)

The single end-to-end driver is `run.sh` at the repo root. Each section in
the script is fenced by a banner comment and can be skipped via env vars or
by commenting out the block:

```bash
bash run.sh                       # default: install + tests + smoke E01-E20 + verify
QUICK=0 bash run.sh               # full-scale (slow; multi-hour)
N_WORKERS=8 bash run.sh           # parallelism for the experiment loop
ONLY="E01 E04 E15" bash run.sh    # subset of experiments
SKIP_INSTALL=1 SKIP_TESTS=1 bash run.sh   # only run experiments + verify
```

## Tests only

```bash
pytest                              # full unit suite
pytest tests/data_integrity         # placeholder-leak guards
pytest -m "not slow"                # skip slow tests
pytest --cov=geomherd               # coverage
```

## Reproducing the paper

After re-running the experiments (via `run.sh` above), every macro under
`paper/auto/*.tex` will have a sibling `.provenance.json` recording the seeds,
config hash, and code commit. To diff a regenerated macro against a
committed legacy bundle:

```bash
python -m geomherd.verify.against_legacy --experiment E01
```

## License

MIT. See `LICENSE`.
