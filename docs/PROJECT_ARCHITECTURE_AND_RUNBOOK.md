# GeomHerd — 架构与运行手册

本文件合并原 `ARCHITECTURE.md`、`GUIDE.md`、`EXPERIMENTS.md`、`REPRODUCIBILITY.md`、`COMPUTE.md`、`PAPER_CROSSREF.md` 以及各 `experiments/E**/README.md` 中的说明性内容。公开仓库的极简入口仍为根目录 [`README.md`](../README.md)。

---

## 1. 项目在做什么

GeomHerd 从多智能体仿真轨迹中构造三类**前向**羊群标量，并各自接变更点检测器；检测器触发时刻相对底层仿真「羊群事件」的**提前量（lead time）**是主实验指标。

1. **κ̄⁺(t)** — 羊群侧：代理交互图中正曲率边子集上的 Ollivier–Ricci 曲率快照均值；团簇收紧时上升。  
2. **β⁻(t)** — 传染侧：负曲率边占比；跨社区桥增多时上升。  
3. **τ_sing(t)** — 接近拓扑塌缩：代理图上离散 Ricci 流首次越过临界曲率阈值的首达时间描述量；系统接近 neckpinch 时趋近零。

工作流（概念）：

```text
agent action stream
  └→ AgentGraphConfig + agent_graph_trajectory
        └→ snapshot edge-curvature distributions
              ├→ kappa_pos_mean_trace         → CUSUM(up)             → κ̄⁺ alarm
              ├→ beta_minus_trace              → Composite(CUSUM, KT)  → β⁻ alarm
              └→ ricci_flow + tau_sing detector                        → τ_sing alarm
```

---

## 2. 包布局与模块职责

### 2.1 模块图

```
geomherd/
├── geometry/          # 离散 Ricci 几何原语
│   ├── ollivier_ricci.py     # OR 曲率 + 每图指标
│   ├── agent_graph.py        # 五轴 agent 图 + 轨迹
│   ├── correlation_graph.py  # 滚动窗口价格相关图
│   ├── ricci_flow.py         # Ricci 流 + tau_sing
│   ├── sign_decomposition.py # kappa_pos_mean + beta_minus
│   └── csad_bridge.py        # 平均场 CSAD ↔ kappa 桥接
│
├── detectors/         # 变更点检测器
│   ├── base.py          # AbstractDetector + DetectorResult
│   ├── cusum.py         # OneSidedCUSUM (Page 1954)
│   ├── kendall_tau.py   # 滚动 Kendall-tau 斜率
│   ├── zscore.py        # Shewhart 阈值
│   ├── ewma.py          # 指数加权滑动平均
│   └── composite.py     # 多检测器 OR 组合
│
├── baselines/         # 对照基线（输出格式统一）
│   ├── csad_cck.py     # Chang–Cheng–Khorana (2000)
│   ├── lsv.py          # Lakonishok–Shleifer–Vishny (1992)
│   ├── sandhu.py       # Sandhu (2016) Forman-Ricci
│   ├── srinivasan.py   # Srinivasan (2026) 价格图 ORC + tau_sing
│   ├── lap_csad.py     # Huang/Gong (2023) Laplacian-CSAD
│   ├── jiang.py        # Jiang et al. (2023) 交叉激励曲率
│   └── aa_mi.py        # Tessera (2026) action-action 互信息
│
├── statistics/        # bootstrap、HAC SE、AUROC、多重检验
├── macros/            # 论文宏输出 + 溯源
├── verify/            # 可复现性校验（对 legacy、无占位符）
│
└──（Turn 2 扩展：substrates/、tokenizer/、forecasting/、
    pipelines/、tables/、figures/、stylized_facts/ 等）
```

### 2.2 设计边界

- **geometry**：纯函数式；无 I/O、无配置加载；测试可毫秒级跑完。  
- **detectors**：`fit_baseline` → `detect`；换 recall / precision 工作点主要靠配置而非改代码。  
- **baselines**：统一 `*_alarm(...) -> dict`（含 `alarm_t`、`method` 等）；主实验对基线做配对 bootstrap。  
- **macros**：每次 `emit()` 写 `.tex` + `.provenance.json`；CI 拒绝无溯源的 `\providecommand`。

### 2.3 主实验（E01）数据流

```
config.yaml ────▶ run_experiment ─▶ pipelines.trajectory
                       │                          │
                       ▼                          ▼
                  Pydantic model          ABM trajectory(actions, prices,
                                          event_onset_t)
                       │                          │
                       ▼                          ▼
                  seeded RNG               geometry.agent_graph_trajectory
                                                  │
                                                  ▼
                                          {snap_times, kappa_pos_mean, ...}
                                                  │
                                                  ▼
                                         detectors.OneSidedCUSUM
                                                  │
                                                  ▼
                                         alarm_t (per trajectory)
                                                  │
                                                  ▼
                                         pipelines.alarm_eval
                                                  │
                                                  ▼
                                  baselines.{srinivasan, sandhu, ...}
                                                  │
                                                  ▼
                                       statistics.paired_bootstrap_median_diff
                                                  │
                                                  ▼
                                       tables.lead_time_table → macros.emit
                                                  │
                                                  ▼
                                       paper/auto/lead_time_cws_macros.tex
```

---

## 3. 库用法：论文主配置（κ̄⁺ + CUSUM）

```python
from geomherd.geometry import AgentGraphConfig, agent_graph_trajectory
from geomherd.geometry import SignDecompositionConfig, kappa_pos_mean_trace
from geomherd.geometry import OllivierRicciCurvature
from geomherd.detectors import OneSidedCUSUM

agent_cfg = AgentGraphConfig(
    edge_semantic="action_corr",
    edge_weight="binary",
    window=100,
    sparsification="threshold",
    threshold=0.5,
)
sign_cfg = SignDecompositionConfig(kappa_plus=0.1, kappa_minus=-0.1)

orc = OllivierRicciCurvature(method="lp")
traj = agent_graph_trajectory(actions, snap_every=50, cfg=agent_cfg, orc=orc,
                              kappa_pos_threshold=sign_cfg.kappa_plus)
detector = OneSidedCUSUM(direction="up", baseline_window=20,
                         k_sigma=2.0, h_sigma=4.0)
detector.fit_baseline(traj["kappa_pos_mean"][:20])
result = detector.detect(traj["kappa_pos_mean"])
alarm_t = traj["snap_times"][result.alarm_idx] if result.alarm_idx is not None else -1
```

---

## 4. 配置、输出与论文宏

- 每个实验带 YAML；加载时用 Pydantic 校验，无效配置在仿真开始前失败。  
- 输出目录示例：`results/E01_lead_time_cws/`  
  - `_manifest.json`、`per_trajectory.csv`、`lead_times_summary.json`、`paired_bootstrap.json`、`extended_metrics_panel.json`、`diagnostics_health.json`  
- 论文数值经 `geomherd.macros.emit` 写出，且带 `.provenance.json`；`tests/data_integrity` 拒绝无溯源的 `paper/auto/*.tex`。

对迁移的 v34d bundle 校验宏：

```bash
python -m geomherd.verify.against_legacy --experiment E01 \
    --legacy archive/results/legacy_E1_v34d_cws_binary
```

### LP 与 Sinkhorn

OR 曲率需每边 1-Wasserstein；默认精确 LP（`ot.emd2`）。大 N（≥500）LP 慢时可用 Sinkhorn（如 ε=0.01–0.1），曲率约与 LP 差 ~1%；选择写入各次运行的 manifest。

---

## 5. 可复现性策略

### 5.1 种子

```yaml
seed_policy:
  master_seed: 42
  derive_seed_per_unit: "hash(master_seed, sweep_value, seed_index)"
  numpy_thread_limit: 1
```

编排脚本通常设置 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。

### 5.2 LLM 缓存（E03）

- `readonly_strict`（默认）：命中读缓存，未命中则报错。  
- `readonly_skip`：未命中静默丢轨迹（不推荐）。  
- `call`：未命中调 Bedrock 并写缓存。

预热缓存示例：

```bash
GEOMHERD_LLM_MODE=call python experiments/E03_lead_time_llm/run.py
```

### 5.3 确定性层级

| 层级 | 给定种子是否确定 |
|------|------------------|
| ABM（CWS、Vicsek、CTZ） | 是 |
| 动作图构造 | 是 |
| OR LP（POT） | 是 |
| Sinkhorn OR | 是（初值有种子） |
| CUSUM / Kendall / EWMA | 是 |
| 配对 / 聚类 bootstrap | 是 |
| LLM 底物 | 仅当缓存命中 |

### 5.4 与 legacy 对比的容差

纯数值模块常用 `rtol=1e-9`；端到端因 LP 调度差异可用 `rtol=1e-6`；`verify_against_legacy` 对宏偏差报告阈值约 `rtol=1e-3`。

---

## 6. 实验 E01–E20 一览

**粗体**行为 rebuttal 新增或重点实验。

### 6.1 CWS 工作点

| ID | 标题 | 服务论文点 | 全量墙钟（量级） |
|----|------|------------|------------------|
| E01 | Lead time，precision | Table 2 precision、abstract 178 steps | ~25 min |
| **E02** | **Lead time，recall** | **S1.1：配对 bootstrap n≥30** | **~25 min** |
| E03 | Lead time，LLM 底物 | tab_lead_time LLM 行 | 缓存回放 ~30 min；冷启动见算力节 |

### 6.2 N 缩放与消融

| ID | 标题 | 服务论文点 | 全量墙钟 |
|----|------|------------|----------|
| E04 | N=66/200/500 | n_scaling、S1.4 | N=500 LP：1.5–3 hr |
| E05 | (k_sigma, h_sigma) 校准扫 | App D Table 8 | ~30 min |
| E06 | 十轴消融 | Table 4 | ~3 hr |

### 6.3 Augmented CCK

| ID | 标题 | 服务论文点 | 全量墙钟 |
|----|------|------------|----------|
| E07 | 每 seed CCK + Newey-West HAC SE | gammaThreeMedian 等 | ~5 min |
| **E08** | **池化 CCK + 聚类稳健 SE** | **S1.2：0/240 → 池化显著性** | **~5 min** |

### 6.4 符号分解与基线诊断

| ID | 标题 | 服务论文点 | 全量墙钟 |
|----|------|------------|----------|
| E09 | β⁻ 传染桥检测 | Table 2 末块、abstract beta_minus | ~10 min |
| **E10** | **κ± 阈值敏感性** | **S2.4：magic numbers** | **~1 hr** |
| **E11** | **AA-MI tessera2026 sweep** | **S2.1：AA-MI 退化** | **~2 hr** |
| **E12** | **Agent vs price lag** | **替换未溯源 agentLeadPriceSteps=40** | **~10 min** |

### 6.5 Vicsek 迁移

| ID | 标题 | 服务论文点 | 全量墙钟 |
|----|------|------------|----------|
| E13 | Vicsek 事件处 AUROC | Result 3 VicsekAUROC≈0.99 | ~30 min |
| **E14** | **Vicsek lead time** | **S2.2：与 CWS 并列指标** | **~30 min** |

### 6.6 预测与真实数据

| ID | 标题 | 服务论文点 | 全量墙钟 |
|----|------|------------|----------|
| E15 | 曲率条件预测头 | Result 3 Fig 5 | ~4 hr 训练 |
| **E16** | **预测 MAE 配对 bootstrap** | **S2.3** | **~10 min** |
| E17 | 13F 回顾 | App I 定性面板 | ~30 min |
| **E18** | **算力基准** | **S3：每格墙钟** | **~2 hr** |
| E19 | 程式化事实 | stylized_facts_macros | ~10 min |
| **E20** | **AFR-3 vs ORC** | **为何 ORC 而非 Forman** | **~30 min** |

### 6.7 各实验目录内一句话（原 README）

- **E01** — CWS precision-oriented lead time。  
- **E02** — CWS recall-oriented（rebuttal）。  
- **E03** — LLM-agent lead time；默认缓存回放。  
- **E04** — N 缩放；每 N 子 YAML。  
- **E05** — CWS 回放上 (k_sigma, h_sigma) 校准扫。  
- **E06** — 消融：cosine 边、窗口 50/200、Sinkhorn、无符号分解、替代检测器等。  
- **E07** — 每 seed augmented CCK + Newey-West。  
- **E08** — 池化 augmented CCK + seed 聚类 Liang–Zeger SE（rebuttal）。  
- **E09** — β⁻ 传染桥：CUSUM(up) + Kendall-tau 斜率。  
- **E10** — κ± 符号分解阈值扫（rebuttal）。  
- **E11** — AA-MI (k_sigma, edge_weight) sweep（rebuttal）。  
- **E12** — agent 相对价格领先步数（rebuttal）。  
- **E13** — Vicsek 极化事件 AUROC。  
- **E14** — Vicsek lead time 与 Vicsek 专用 CUSUM 校准（rebuttal）。  
- **E15** — AdaLN-Zero 曲率条件预测头。  
- **E16** — 基于 E15 的配对 bootstrap MAE（rebuttal）。  
- **E17** — 三档压力期 13F 回顾。  
- **E18** — 附录运行时表逐格墙钟（rebuttal）。  
- **E19** — CWS 上尾指数、波动 ACF 斜率、峰度等程式化事实。  
- **E20** — AFR-3 与 ORC 头对头（rebuttal）。

---

## 7. 如何运行

### 7.1 根目录总入口

详见 [`README.md`](../README.md) 的 **Run everything**：

```bash
bash run.sh                       # 默认：安装 + 测试 + E01–E20 smoke + verify
QUICK=0 bash run.sh               # 全规模（很慢）
N_WORKERS=8 bash run.sh
ONLY="E01 E04 E15" bash run.sh
SKIP_INSTALL=1 SKIP_TESTS=1 bash run.sh
```

### 7.2 仅测试

```bash
pytest
pytest tests/data_integrity
pytest -m "not slow"
```

### 7.3 EC2 / 本地编排（若仓库含 `orchestration/`）

- 重算 rebuttal pack（约数日预算）：`bash orchestration/run_ec2_heavy.sh`（先 trace-cache 轻量、再 N=500/消融、再 LLM/13F/预测等依赖缓存者）。  
- 本地 smoke：每实验 n=4 seeds、T=200，总 <~30 min：`bash orchestration/run_local_smoke.sh`。

---

## 8. 算力与依赖关系（摘要）

在 `c7i.metal-48xl`、约 `--n-workers 128` 量级下的经验估计：

| 实验 | 全量 | 缓存回放 | 关键路径 |
|------|------|----------|----------|
| E01 | ~25 min | <1 min | 是（其它依赖其 trace cache） |
| E02 | ~25 min | <1 min | 否 |
| E03 | ~24 hr 冷缓存 | ~30 min | 是（底物/缓存策略） |
| E04 N=500 LP | 1.5–3 hr | — | 是 |
| E05–E12, E17–E20 | 见上表 | 部分 <1 min | 视打包而定 |
| E15 | ~4 hr | — | 是（可选 PyTorch） |
| E16 | ~10 min | <1 min | 否 |
| E18 | ~2 hr | — | 否 |

**总预算**：仅缓存回放约 ~5 hr；EC2 全量约 1.5–5 天（视 N=500 LP 与 LLM 冷启动）。降本要点：用迁移的 v34d trace；N=500 先试 Sinkhorn；有 LLM 缓存则勿重复冷启动 E03；若审稿只关心 lead/CCK 可跳过 E15/E16。

**内存**：E04 N=500 LP 峰值约 ~30 GB；E15 约 16 GB GPU 或 ~45 GB CPU；其余多数 <8 GB/worker。

---

## 9. 论文宏 ↔ 实验（速查）

### Lead time 与 Table 2 配对行

| 宏 | 实验 | 文件示例 |
|----|------|----------|
| `\leadKappaBarVd`、`\leadKappaBarVdCI`、recall/FAR precision 点 | E01 | `paper/auto/e01_macros.tex` |
| `\leadKappaBarLoose`、`\recallKappaBarLoose`、`\farKappaBarLoose` | E02 | `paper/auto/e02_macros.tex` |
| `\diffSrinVd`、`\diffSandhuVd`、`\diffGongVd`、`\diffCSADVd` 等 | E01/E02 | 同上 |

### β⁻、CCK、滞后、Vicsek、程式化事实、N 缩放、预测

| 宏 | 实验 |
|----|------|
| `\betaMinusRecall`、`\betaMinusLead`、… | E09 |
| `\gammaThreeMedian`、`\gammaThreeFracSig` | E07 |
| `\gammaThreePooled*`（新） | E08 |
| `\agentLeadPriceSteps`、`\agentLeadPriceCI` | E12 |
| `\VicsekAUROC*` | E13；`\VicsekLead*` | E14 |
| `\styFactAlpha` 等 | E19 |
| `\scaleDeltaN66` 等 | E04 |
| 预测 MAE、`\maeBuryPair*` | E15 / E16 |

### 兼容 shim（计划中）

提交版 `paper/main.tex` 可能仍读 `paper/auto/v34d_macros.tex`。可通过：

```bash
python -m geomherd.macros.compatibility --emit-legacy-aliases
```

在 rebuttal 周期同时写语义化文件名与 legacy 别名（以 `geomherd.macros.compatibility` 实际实现为准）。

---

## 10. 数值声明与生产者（注册表摘要）

论文 `main.tex` 与 `\input{tex/...}` 中的表格/宏应对应 `results/` 下 JSON 或构建脚本。**详细行级映射、待接线项与已废弃声明**见 [`RESULTS_STATUS_AND_ROADMAP.md`](RESULTS_STATUS_AND_ROADMAP.md)。

典型绑定（保留作快速索引）：

- **Table lead-time / paired bootstrap（v34d）**：`paper/auto/v34d_macros.tex` ← `paper_assets/tables/build_v34d_publication_tables.py` ← `results/E1_v34d_cws_binary/paired_bootstrap.json` 等。  
- **Precision/recall 表**：`paper/auto/precision_recall_lead_table.tex` + v34d 桥。  
- **β⁻ 块**：`beta_minus_summary.json` → `beta_minus_macros.tex`。  
- **Augmented CCK**：`summary.json` → `cck_augmented_macros.tex`；池化字段来自 E08。  
- **Vicsek**：`vicsek_rescore_macros.tex` 等（以本地 Vicsek sweep 接线为准）。  
- **程式化事实**：`stylized_facts_macros.tex`。  
- **Agent–price**：`agent_vs_price_lag_macros.tex`。  
- **消融 Table 4**：`build_ablation_table.py` on `results/ablations/A02_*`…`A10_*`。

---

## 11. 延伸阅读

- 实验与论文的**真实完成度、缺口、Sprint 门控、后续工作**：[`RESULTS_STATUS_AND_ROADMAP.md`](RESULTS_STATUS_AND_ROADMAP.md)。  
- 给自动化代理的完整交接上下文：根目录 `HANDOFF.md`（不参与上述合并，仅供 LLM 提示）。
