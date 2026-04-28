# GeomHerd —— 开发者指南

---

## 仓库结构

```
geom-herd/
├── geom_herd/                 # 可导入库
│   ├── abm/                   # Chen 2013、Cont–Bouchaud、Cividino O(n)、LLM agents
│   ├── bcf/                   # Behavioral Complexity Frontier
│   ├── data/                  # Binance、Coinglass、Nansen、yfinance adapters + cache
│   ├── geometry/              # OR curvature、CSAD bridge、geo features
│   ├── neural/                # curvature-conditioned Transformer
│   ├── strategy/              # early warning、meta strategy、deflated Sharpe
│   ├── tokenizer/             # hierarchical VQ + V_eff
│   ├── trading/               # paper broker、risk gate
│   └── utils/                 # stylized facts、visualization
├── experiments/               # 八个 canonical paper experiments
│   ├── 01_abm_validation.py
│   ├── 02_csad_curvature_bridge.py
│   ├── 03_agent_saturation_sweep.py
│   ├── 04_real_saturation_calibration.py
│   ├── 05_ews_liquidation_auc.py
│   ├── 06_llm_sweep.py
│   ├── 07_transformer_forecasting.py
│   ├── 08_strategy_comparison.py
│   ├── build_abm_corpus.py
│   ├── run_paper_pipeline.py            # 一键 orchestrator
│   └── _legacy/                         # 旧版本 — 不要使用
├── scripts/                   # smoke runners + setup
├── tests/                     # pytest 套件
├── DOCS_EN.md / DOCS_ZH.md    # 研究内容
├── DEVELOPER_GUIDE.md         # 英文版本运行手册
├── DEVELOPER_GUIDE_ZH.md      # 本文件
├── pyproject.toml
├── requirements.txt
└── Makefile
```

---

## 0. 安装

```bash
git clone <repo-url> geom-herd
cd geom-herd
bash scripts/setup.sh           # 创建 .venv、安装依赖、跑 import smoke
```

或手工安装:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
pytest -q
```

可选的重型 ML 依赖(JAX、GraphRicciCurvature、transformers):

```bash
pip install -e ".[ml]"
```

Smoke 检验是否安装成功:

```bash
pytest -q                    # ≈10 s
make smoke                   # ≈30 s
```

两个都通过即可开始跑 experiments。

---

## 快速开始(Python)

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

## 一键运行

```bash
make smoke                   # import 检查 + 最小 ABM + triangle graph 上的 curvature
make experiment-01           # ABM validation
make experiment-02           # CSAD-curvature bridge
make pipeline                # 全部 8 个 canonical experiments
make pipeline-offline        # 仅跑无外部 API 依赖的实验
make tests                   # pytest 套件
```

---

## 1. ABM validation —— `experiments/01_abm_validation.py`

**做什么。** 重现 (a) Chen et al. 2013 在 S&P 500 / Shanghai 参数上的 leverage / anti-leverage effect,(b) Cividino et al. 2023 在 κ_c 附近的 phase transition,(c) Cont & Bouchaud 2000 fat tails。

**运行。**

```bash
python experiments/01_abm_validation.py
```

**输出。** `results/01a_chen_sp500.png`、`results/01b_chen_shanghai.png`、`results/01c_on_vector_prices.png`、`results/01c_on_vector_dynamics.png`、`results/01d_phase_sweep.png`。

**时间。** 笔记本上 ≈3 分钟。把脚本里的 `T=20000` 改成 `T=5000` 可作 30 秒 smoke。

---

## 2. CSAD–curvature bridge —— `experiments/02_csad_curvature_bridge.py`

**做什么。** 扫描 κ ∈ [0.5κ_c, 1.3κ_c]。每个设定下计算 `CSAD_t` 和 `κ̄_OR(t)`。拟合 `CSAD = a(1 − κ̄_OR)^b + c`;跑增广回归 `CSAD = α + γ₁|R_m| + γ₂R²_m + γ₃κ̄_OR`;Granger causality 检验。

**运行。**

```bash
python experiments/02_csad_curvature_bridge.py
```

**输出。** `results/02_csad_curvature_bridge.png` 加 printed regression table。

**验收标准。** 解析桥的 R² > 0.6,增广回归中 γ₃ < 0 且 t-stat > 2。

**时间。** ≈4 分钟。

---

## 3. Agent-saturation sweep —— `experiments/03_agent_saturation_sweep.py`

**做什么。** Agent-saturation 框架的头条 plot。扫描 `s = κ/κ_c`,报告 stylized facts + curvature features 随 s 的变化。

**运行。**

```bash
python experiments/03_agent_saturation_sweep.py
```

**输出。** `results/03_saturation_sweep.png`、`results/03_saturation_features.csv`。

**时间。** ≈5 分钟。

---

## 4. 真实数据 calibration —— `experiments/04_real_saturation_calibration.py`

**做什么。** 在两条真实市场轨道上 calibrate agent-saturation 框架:

- **Crypto 轨道** —— BTC、ETH、SOL via Coinglass(funding、OI、liquidations)+ Nansen(label flow,可选)+ Binance(spot prices)。目标:crypto-native cascades(LUNA 2022、FTX 2022)。
- **US-equity 轨道** —— S&P 500 + NASDAQ-100 via Yahoo Finance / yfinance(公开,无需 key)。目标:2008 GFC、2010 Flash Crash、2020 COVID、2023 SVB contagion。

按当前实验/论文 section 的需要选轨道。Crypto 轨道更接近直接可观测的 agent graph(label flow);US-equity 轨道有更长的历史和 Sandhu (2016) 复现 baseline。

**所需环境**(仅 crypto 轨道)。在仓库根目录的 `.env`:

```
COINGLASS_API_KEY=...
NANSEN_API_KEY=...        # 可选,用于 label-flow agent fraction
```

US-equity 轨道无需任何 credentials。

**运行。**

```bash
python experiments/04_real_saturation_calibration.py                 # 双轨
python experiments/04_real_saturation_calibration.py --track crypto  # 仅 crypto
python experiments/04_real_saturation_calibration.py --track equity  # 仅 US equity
```

**输出。** `results/04_features.parquet`(双轨 rolling features)、`results/04_calibration.json`(每个标的 / 每个轨道的 fitted s_t)。

**时间。** Crypto 首次 ≈10 分钟(下载 + cache)。US equity ≈3 分钟。Cached 重跑 ≈30 秒。

**Notes.** Cache 目录:`.cache/coinglass/`、`.cache/binance/`、`.cache/yfinance/`。删除即可强制重新下载。

---

## 5. EWS 对清算事件的评估 —— `experiments/05_ews_liquidation_auc.py`

**做什么。** 读 experiment 04 输出的 feature table,构造 EWS fragility score `F_t = w₁·g(τ_sing) + w₂·g(V_eff) + w₃·g(dκ̄/dt) + w₄·g(|m|)`,在多个 lead time 下对照 Coinglass liquidation 标签(crypto)或已知危机事件(US equity)做 AUC benchmark。

**前置条件。** Experiment 04 已成功跑过(写入 `results/04_features.parquet`)。

**运行。**

```bash
python experiments/05_ews_liquidation_auc.py
```

**输出。** `results/05_ews_auc.csv`、`results/05_ews_curves.png`。

**时间。** ≈1 分钟。

---

## 6. LLM-Agent BCF sweep —— `experiments/06_llm_sweep.py`

**做什么。** 使用 LLM 实例化 agent 的 Behavioral Complexity Frontier。固定 κ,从低到高扫描 LLM agent 数量;测量 stylized-fact fidelity 和 curvature signatures。拟合 `F(K) = F_max(1 − e^{−λK}) + ε(K)` 并识别 K*。

**所需环境。** AWS credentials(Bedrock):

```
AWS_REGION=us-west-2
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
```

**运行(便宜迭代模式)。**

```bash
GEOMHERD_LLM_MODE=mock python experiments/06_llm_sweep.py     # local stub LLM
```

**运行(完整版)。**

```bash
python experiments/06_llm_sweep.py
```

**输出。** `results/06_llm_sweep.csv`、`results/06_bcf_fit.json`(F_max、λ、K*)。

**时间。** Mock 模式 ≈1 分钟。Bedrock 模式 ≈30 分钟(取决于 rate limits)。

---

## 7. Curvature-conditioned forecasting —— `experiments/07_transformer_forecasting.py`

**做什么。** 在 joint price + action token sequences 加 geometry side-channel 上训练 AdaLN-Zero curvature-conditioned Transformer。对照 curvature-blind baseline(geo channel 置零)。

**前置条件。** 先跑一次 corpus builder:

```bash
python experiments/build_abm_corpus.py     # 写入 data/abm_corpus.npz
```

**运行。**

```bash
python experiments/07_transformer_forecasting.py
```

**可调旋钮(env vars)。**

```
GEOMHERD_EPOCHS=20         # 默认 5
GEOMHERD_DEVICE=cuda       # 默认 cpu(自动检测)
GEOMHERD_BATCH_SIZE=64     # 默认 32
```

**输出。** `results/07_train_log.csv`、`results/07_eval.json`(cross-entropy、RankIC、方向准确率)、`results/07_loss_curves.png`。

**时间。** CPU 默认配置 ≈30 分钟;GPU ≈3 分钟。

---

## 8. 策略对比 —— `experiments/08_strategy_comparison.py`

**做什么。** Curvature-blind vs curvature-aware meta-strategy 在 (i) ABM 三 regime,(ii) 真实 BTC/ETH/SOL 小时数据(用 experiment 04 的 features),(iii) US equity(同样用 experiment 04 features)上的 head-to-head backtest。报告 Sharpe、max drawdown、cascade-participation rate、**deflated Sharpe**(防 multiple-testing bias)。

**前置条件。** Experiments 04 和 07。

**运行。**

```bash
python experiments/08_strategy_comparison.py
```

**输出。** `results/08_strategy_metrics.csv`、`results/08_equity_curves.png`。

**时间。** ≈5 分钟。

---

## 端到端 pipeline

```bash
make pipeline
```

等价于:

```bash
python experiments/01_abm_validation.py
python experiments/02_csad_curvature_bridge.py
python experiments/03_agent_saturation_sweep.py
python experiments/04_real_saturation_calibration.py
python experiments/05_ews_liquidation_auc.py
python experiments/06_llm_sweep.py            # 默认 mock 模式
python experiments/build_abm_corpus.py
python experiments/07_transformer_forecasting.py
python experiments/08_strategy_comparison.py
```

只跑无 credentials 子集(1、2、3、6-mock、build_abm_corpus、7):

```bash
make pipeline-offline
```

总时间:笔记本 CPU ≈45 分钟,GPU ≈15 分钟。

---

## Smoke runs(基础设施测试)

这些独立测试 trading 与 data 层,**不是** paper experiments。

```bash
python scripts/smoke_data.py            # data adapter 确定性 + cache 布局
python scripts/smoke_paper_broker.py    # paper broker fill 机制 + PnL
python scripts/smoke_risk_gate.py       # risk gate invariants R1–R6
```

各自 print pass/fail 表。仅用合成价格与 tempfile 目录,无网络、无 credentials。

---

## 测试

```bash
pytest -q                          # 全套件,≈10 s
pytest tests/test_imports.py -v    # 验证 package imports
pytest tests/test_smoke.py -v      # 核心 ABM + curvature + tokenizer
pytest -q -m "not slow"            # 跳过可选慢测试
```

CI parity:

```bash
ruff check geom_herd tests
mypy geom_herd/__init__.py
```

---

## 可重现性

所有 experiments 接受 `seed` 参数或使用默认 `seed=42`。端到端确定性重跑:

```bash
make clean       # 删除 results/、data/abm_corpus.npz、.cache/
make pipeline-offline
```

逐字节比较 `results/*.csv`。浮点确定性保证到 BLAS 层(严格可重现请设 `OPENBLAS_NUM_THREADS=1`)。

---

## 故障排查


| 症状                                                         | 解决                                                                 |
| ---------------------------------------------------------- | ------------------------------------------------------------------ |
| `ImportError: cannot import name 'OllivierRicciCurvature'` | `pip install -e .`(需要 editable install);重跑                         |
| Experiment 04 报 `KeyError: 'COINGLASS_API_KEY'`            | 在仓库根目录加 `.env` 或 export 变量;或用 `--track equity`                     |
| Experiment 06 报 `boto3.exceptions.NoCredentialsError`      | 用 `GEOMHERD_LLM_MODE=mock` 离线迭代                                    |
| Experiment 07 OOM                                          | 设 `GEOMHERD_BATCH_SIZE=8`;CPU 上同时减 `GEOMHERD_EPOCHS=2`             |
| ABM 跑得慢                                                    | `experiments/01_abm_validation.py`:把 `T=20000` 改成 `T=5000` 做 smoke |
| 测试报 `ModuleNotFoundError: geom_herd`                       | 你没跑 `pip install -e .`                                             |
| 所有 plot 都黑或空                                               | 确保 `matplotlib.use('Agg')`(headless);先 `mkdir results`             |


---

## 在哪儿写新代码


| 扩展类型                  | 路径                                                            |
| -------------------- | ----------------------------------------------------------- |
| 新的 ABM               | `geom_herd/abm/<n>.py`,加到 `geom_herd/abm/__init__.py`       |
| 新的 curvature variant | `geom_herd/geometry/<n>.py`,更新 `__init__.py`                |
| 新的 EWS signal        | `EarlyWarningSystem` 上加新方法,在其 `_compute_fragility` 中加 entry |
| 新的 strategy          | `geom_herd/strategy/<n>.py`,通过 `__init__.py` 暴露             |
| 新的 experiment        | `experiments/NN_<short_name>.py`,加 Make target,在本文档里记录      |
| 新的数据 adapter         | `geom_herd/data/<n>.py`,在 `geom_herd/data/__init__.py` 注册   |


改完之后跑 `pytest -q` 与 `python -c "import geom_herd"`。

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

构建于 `saibalmars/GraphRicciCurvature`、`lucidrains/vector-quantize-pytorch`、`shiyu-coder/Kronos`、`lululxvi/deepxde`、`Boulder-Investment-Technologies/lppls`。完整文献清单见 `DOCS_ZH.md` 第二部分。