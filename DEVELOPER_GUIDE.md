# GeomHerd — Developer Guide

---

## Repository layout

```
geom-herd/
├── geom_herd/                 # importable library
│   ├── abm/                   # Chen 2013, Cont–Bouchaud, Cividino O(n), LLM agents
│   ├── bcf/                   # Behavioral Complexity Frontier
│   ├── data/                  # Binance, Coinglass, Nansen, yfinance adapters + cache
│   ├── geometry/              # OR curvature, CSAD bridge, geo features
│   ├── neural/                # curvature-conditioned Transformer
│   ├── strategy/              # early warning, meta strategy, deflated Sharpe
│   ├── tokenizer/             # hierarchical VQ + V_eff
│   ├── trading/               # paper broker, risk gate
│   └── utils/                 # stylized facts, visualization
├── experiments/               # eight canonical paper experiments
│   ├── 01_abm_validation.py
│   ├── 02_csad_curvature_bridge.py
│   ├── 03_agent_saturation_sweep.py
│   ├── 04_real_saturation_calibration.py
│   ├── 05_ews_liquidation_auc.py
│   ├── 06_llm_sweep.py
│   ├── 07_transformer_forecasting.py
│   ├── 08_strategy_comparison.py
│   ├── build_abm_corpus.py
│   ├── run_paper_pipeline.py            # one-command orchestrator
│   └── _legacy/                         # older variants — do not use
├── scripts/                   # smoke runners + setup
├── tests/                     # pytest suite
├── DOCS_EN.md / DOCS_ZH.md    # research content
├── DEVELOPER_GUIDE.md         # this file
├── DEVELOPER_GUIDE_ZH.md
├── pyproject.toml
├── requirements.txt
└── Makefile
```

---

## 0. Installation

```bash
git clone <repo-url> geom-herd
cd geom-herd
bash scripts/setup.sh           # creates .venv, installs deps, runs import smoke
```

Or manually:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
pytest -q
```

Optional heavy ML extras (JAX, GraphRicciCurvature, transformers):

```bash
pip install -e ".[ml]"
```

Smoke check that the install worked:

```bash
pytest -q                    # ≈10 s
make smoke                   # ≈30 s
```

If both pass you are ready to run experiments.

---

## Quick start (Python)

```python
from geom_herd.abm import OnVectorABM, OnVectorABMParams
from geom_herd.geometry import OllivierRicciCurvature, agent_graph_to_networkx

params = OnVectorABMParams(N_noise=200, n_assets=4, T=2000, kappa=3.92, seed=42)
sim = OnVectorABM(params).simulate()

G = agent_graph_to_networkx(sim['spin_overlap'])
orc = OllivierRicciCurvature(alpha=0.5, method='sinkhorn')
curvatures = orc.compute(G)
```

---

## One-command runs

```bash
make smoke                   # import check + smallest ABM + curvature on triangle graph
make experiment-01           # ABM validation
make experiment-02           # CSAD-curvature bridge
make pipeline                # all 8 canonical experiments
make pipeline-offline        # only experiments that need no external API
make tests                   # pytest suite
```

---

## 1. ABM validation — `experiments/01_abm_validation.py`

**What it does.** Reproduces (a) Chen et al. 2013 leverage and anti-leverage effects on S&P 500 / Shanghai parameters, (b) Cividino et al. 2023 phase transition near κ_c, (c) Cont & Bouchaud 2000 fat tails.

**Run.**

```bash
python experiments/01_abm_validation.py
```

**Outputs.** `results/01a_chen_sp500.png`, `results/01b_chen_shanghai.png`, `results/01c_on_vector_prices.png`, `results/01c_on_vector_dynamics.png`, `results/01d_phase_sweep.png`.

**Time.** ≈3 minutes on a laptop. Set `T=5000` instead of `T=20000` in the script for a 30 s smoke version.

---

## 2. CSAD–curvature bridge — `experiments/02_csad_curvature_bridge.py`

**What it does.** Sweeps κ ∈ [0.5κ_c, 1.3κ_c]. At each setting computes `CSAD_t` and `κ̄_OR(t)`. Fits `CSAD = a(1 − κ̄_OR)^b + c`; runs augmented regression `CSAD = α + γ₁|R_m| + γ₂R²_m + γ₃κ̄_OR`; Granger causality test.

**Run.**

```bash
python experiments/02_csad_curvature_bridge.py
```

**Outputs.** `results/02_csad_curvature_bridge.png` plus printed regression table.

**Acceptance criteria.** R² > 0.6 on the analytical bridge, γ₃ < 0 with t-stat > 2 in the augmented regression.

**Time.** ≈4 minutes.

---

## 3. Agent-saturation sweep — `experiments/03_agent_saturation_sweep.py`

**What it does.** Headline plot for the agent-saturation framing. Sweeps `s = κ/κ_c` and reports stylized facts + curvature features as a function of s.

**Run.**

```bash
python experiments/03_agent_saturation_sweep.py
```

**Outputs.** `results/03_saturation_sweep.png`, `results/03_saturation_features.csv`.

**Time.** ≈5 minutes.

---

## 4. Real-data calibration — `experiments/04_real_saturation_calibration.py`

**What it does.** Calibrates the agent-saturation framing on real markets across two tracks:

- **Crypto track** — BTC, ETH, SOL via Coinglass (funding, OI, liquidations) + Nansen (label flow, optional) + Binance (spot prices). Targets crypto-native cascades: LUNA 2022, FTX 2022.
- **US-equity track** — S&P 500 + NASDAQ-100 via Yahoo Finance / yfinance (public, no key). Targets 2008 GFC, 2010 Flash Crash, 2020 COVID, 2023 SVB contagion.

Use the track that fits the experiment / paper section being written. The crypto track is closer to direct agent-graph observability (label flow); the US-equity track has longer history and the canonical Sandhu (2016) reproduction baseline.

**Required environment** (crypto track only). Place at repo root in `.env`:

```
COINGLASS_API_KEY=...
NANSEN_API_KEY=...        # optional, for label-flow agent fraction
```

US-equity track needs no credentials.

**Run.**

```bash
python experiments/04_real_saturation_calibration.py                 # both tracks
python experiments/04_real_saturation_calibration.py --track crypto  # crypto only
python experiments/04_real_saturation_calibration.py --track equity  # US equity only
```

**Outputs.** `results/04_features.parquet` (rolling features, both tracks), `results/04_calibration.json` (fitted s_t per asset and track).

**Time.** Crypto first run ≈10 minutes (downloads + caches). US equity ≈3 minutes. Cached re-runs ≈30 s.

**Notes.** Cache directories: `.cache/coinglass/`, `.cache/binance/`, `.cache/yfinance/`. Delete to force a fresh download.

---

## 5. EWS evaluation against liquidations — `experiments/05_ews_liquidation_auc.py`

**What it does.** Reads the feature table from experiment 04, builds the EWS fragility score `F_t = w₁·g(τ_sing) + w₂·g(V_eff) + w₃·g(dκ̄/dt) + w₄·g(|m|)`, and benchmarks AUC at multiple lead times against Coinglass liquidation labels (crypto track) or known crisis events (US-equity track).

**Prerequisite.** Experiment 04 must have run successfully (writes `results/04_features.parquet`).

**Run.**

```bash
python experiments/05_ews_liquidation_auc.py
```

**Outputs.** `results/05_ews_auc.csv`, `results/05_ews_curves.png`.

**Time.** ≈1 minute.

---

## 6. LLM-agent BCF sweep — `experiments/06_llm_sweep.py`

**What it does.** Behavioral Complexity Frontier with LLM-instantiated agents. Fixed κ, sweeps the number of LLM agents from low to high; measures stylized-fact fidelity and curvature signatures. Fits `F(K) = F_max(1 − e^{−λK}) + ε(K)` and identifies K*.

**Required environment.** AWS credentials (Bedrock):

```
AWS_REGION=us-west-2
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
```

**Run (cheap iteration).**

```bash
GEOMHERD_LLM_MODE=mock python experiments/06_llm_sweep.py     # local stub LLM
```

**Run (full).**

```bash
python experiments/06_llm_sweep.py
```

**Outputs.** `results/06_llm_sweep.csv`, `results/06_bcf_fit.json` (F_max, λ, K*).

**Time.** Mock mode ≈1 minute. Bedrock mode ≈30 minutes (depends on rate limits).

---

## 7. Curvature-conditioned forecasting — `experiments/07_transformer_forecasting.py`

**What it does.** Trains the AdaLN-Zero curvature-conditioned Transformer on joint price + action token sequences with a geometry side-channel. Compares against a curvature-blind baseline (geo channel zeroed).

**Prerequisite.** Run the corpus builder once:

```bash
python experiments/build_abm_corpus.py     # writes data/abm_corpus.npz
```

**Run.**

```bash
python experiments/07_transformer_forecasting.py
```

**Configurable knobs (env vars).**

```
GEOMHERD_EPOCHS=20         # default 5
GEOMHERD_DEVICE=cuda       # default cpu (auto-detect)
GEOMHERD_BATCH_SIZE=64     # default 32
```

**Outputs.** `results/07_train_log.csv`, `results/07_eval.json` (cross-entropy, RankIC, directional accuracy), `results/07_loss_curves.png`.

**Time.** CPU ≈30 minutes for default config; GPU ≈3 minutes.

---

## 8. Strategy comparison — `experiments/08_strategy_comparison.py`

**What it does.** Head-to-head backtest of curvature-blind vs. curvature-aware meta-strategy on (i) ABM-generated data across all three regimes, (ii) real BTC/ETH/SOL hourly data using features from experiment 04, (iii) US equity using features from experiment 04. Reports Sharpe, max drawdown, cascade-participation rate, and **deflated Sharpe** (guards against multiple-testing bias).

**Prerequisite.** Experiments 04 and 07.

**Run.**

```bash
python experiments/08_strategy_comparison.py
```

**Outputs.** `results/08_strategy_metrics.csv`, `results/08_equity_curves.png`.

**Time.** ≈5 minutes.

---

## End-to-end pipeline

```bash
make pipeline
```

Equivalent to:

```bash
python experiments/01_abm_validation.py
python experiments/02_csad_curvature_bridge.py
python experiments/03_agent_saturation_sweep.py
python experiments/04_real_saturation_calibration.py
python experiments/05_ews_liquidation_auc.py
python experiments/06_llm_sweep.py            # mock mode by default
python experiments/build_abm_corpus.py
python experiments/07_transformer_forecasting.py
python experiments/08_strategy_comparison.py
```

Or run only the no-credentials subset (1, 2, 3, 6-mock, build_abm_corpus, 7):

```bash
make pipeline-offline
```

Total time: ≈45 minutes laptop CPU, ≈15 minutes GPU.

---

## Smoke runs (infrastructure tests)

These exercise the trading and data layers in isolation. They are not paper experiments.

```bash
python scripts/smoke_data.py            # data adapter determinism + cache layout
python scripts/smoke_paper_broker.py    # paper broker fill mechanics + PnL
python scripts/smoke_risk_gate.py       # risk gate invariants R1–R6
```

Each prints a pass/fail table. They use only synthetic prices and tempfile directories — no network or credentials.

---

## Tests

```bash
pytest -q                          # full suite, ≈10 s
pytest tests/test_imports.py -v    # verify package imports
pytest tests/test_smoke.py -v      # core ABM + curvature + tokenizer
pytest -q -m "not slow"            # skip optional slow tests
```

CI parity:

```bash
ruff check geom_herd tests
mypy geom_herd/__init__.py
```

---

## Reproducibility

All experiments accept a `seed` argument or use the default `seed=42`. To re-run end-to-end deterministically:

```bash
make clean       # removes results/, data/abm_corpus.npz, .cache/
make pipeline-offline
```

Compare `results/*.csv` byte-for-byte across runs. Floating-point determinism is guaranteed up to the BLAS layer (set `OPENBLAS_NUM_THREADS=1` for strict reproducibility).

---

## Troubleshooting


| Symptom                                                    | Fix                                                                     |
| ---------------------------------------------------------- | ----------------------------------------------------------------------- |
| `ImportError: cannot import name 'OllivierRicciCurvature'` | `pip install -e .` (editable install needed); rerun                     |
| `KeyError: 'COINGLASS_API_KEY'` in experiment 04           | Add `.env` at repo root or export the variable; or use `--track equity` |
| `boto3.exceptions.NoCredentialsError` in experiment 06     | Use `GEOMHERD_LLM_MODE=mock` for offline iteration                      |
| Experiment 07 OOM                                          | Set `GEOMHERD_BATCH_SIZE=8`; if on CPU, reduce `GEOMHERD_EPOCHS=2`      |
| Slow ABM runs                                              | `experiments/01_abm_validation.py`: edit `T=20000` → `T=5000` for smoke |
| Tests fail with `ModuleNotFoundError: geom_herd`           | You did not run `pip install -e .`                                      |
| All plots are black or empty                               | Ensure `matplotlib.use('Agg')` (headless); `mkdir results` first        |


---

## Where to put new code


| Extension type          | Location                                                                      |
| ----------------------- | ----------------------------------------------------------------------------- |
| A new ABM               | `geom_herd/abm/<n>.py` and add it to `geom_herd/abm/__init__.py`              |
| A new curvature variant | `geom_herd/geometry/<n>.py` and update `__init__.py`                          |
| A new EWS signal        | New method on `EarlyWarningSystem`, plus an entry in its `_compute_fragility` |
| A new strategy          | `geom_herd/strategy/<n>.py`, expose via `__init__.py`                         |
| A new experiment        | `experiments/NN_<short_name>.py`, add a Make target, document here            |
| A new dataset adapter   | `geom_herd/data/<n>.py`, register in `geom_herd/data/__init__.py`             |


After changes, run `pytest -q` and `python -c "import geom_herd"`.

---

## Citation

```bibtex
@misc{geomherd2026,
  title  = {GeomHerd: Geometric Quantification of Herding in Multi-Agent Financial Markets},
  author = {Lake, et al.},
  year   = {2026},
  note   = {NeurIPS 2026 submission, work in progress}
}
```

Builds on `saibalmars/GraphRicciCurvature`, `lucidrains/vector-quantize-pytorch`, `shiyu-coder/Kronos`, `lululxvi/deepxde`, `Boulder-Investment-Technologies/lppls`. See `DOCS_EN.md` Part 2 for full reference inventory.