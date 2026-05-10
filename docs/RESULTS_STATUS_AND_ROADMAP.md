# GeomHerd — 结果现状、缺口与路线图

本文件合并原 `DATA_SHEET.md` 中关于**生产者状态、待接线、已弃用声明、Sprint 实测门控**等内容，并补充原 `COMPUTE.md` / `PAPER_CROSSREF.md` 中偏「工程现实」的说明。架构、如何跑实验、宏表速查见 [`PROJECT_ARCHITECTURE_AND_RUNBOOK.md`](PROJECT_ARCHITECTURE_AND_RUNBOOK.md)。

---

## 1. 总览：可信与未稳

**已相对扎实（在 v34d / CWS headline bundle 前提下）**

- CWS 上 precision / recall 双工作点的 lead time 与扩展指标面板有明确结果目录与表格构建链。  
- Vicsek 迁移在 Sprint 2  realized 小节中记为 **PASS**（见下文 §6）。  
- 宏系统强制 `.provenance.json`，可降低「假数值混入论文」风险；仍需保证 `paper/auto` 与 `results/` 同步刷新。

**仍弱、待补或已知有问题**

- **Augmented CCK（E07）**：`\gammaThreeFracSig` 曾长期为 **0/240**；per-seed Newey-West 路径下显著性结构弱；**E08 池化 + 聚类稳健 SE** 为 rebuttal 设计的补强，需以实际重跑为准。  
- **N 缩放（E04）**：`\scaleDeltaN200`、`\scaleDeltaN500` 在交叉引用中曾标为 **n/a**，直到完整 LP（或 Sinkhorn）扫完。  
- **跨底物「加强叙述」**：CTZ Path A、LLM-agent v35 在 Sprint 2 汇总中为 **0 配对 / nan**，门控为 **PENDING/FAIL**；论文叙述上已触发「回退」 framing（见 §6）。  
- **E03 LLM**：全量冷缓存成本高（~24 hr + Bedrock 费用）；`COMPUTE` 表注为底物/缓存策略关键路径；**「not yet ported」类表述**以当前分支代码为准。  
- **E13/E14 Vicsek**：与「Vicsek not yet ported」类备注并存时，以本仓库实际 `experiments/` 与 CI 为准。  
- **宏兼容 shim**：`geomherd.macros.compatibility` 在 `PAPER_CROSSREF` 中描述为 **rebuttal 周期计划**；提交版 `main.tex` 仍可能依赖 `v34d_macros.tex` 等 legacy 文件名。

---

## 2. 待完成的生产者 / 表格接线

（由原 `DATA_SHEET.md` §2 合并）

| 事项 | 目标动作 / 生产者 |
|------|-------------------|
| 消融 Table 4 | `results/ablations/A02_*` … `A10_*` → `build_ablation_table.py` |
| 7 轴 / 扩展面板与 Table 2 对齐 | 全量重跑 E1 v34d headline → `extended_metrics_panel.json` → `build_v34d_publication_tables.py` |
| 校准扫（附录 B） | `results/E1_v34d_calib_*/calibration_grid.json` 或 `calibrate_cusum.py` |
| `v34d_macros` 中 LSV / Jiang 配对行 | headline bundle 启用对应检测器时的 `lsv1992_metrics.json`、`jiang2023_metrics.json` |
| β⁻ 亚临界 FAR（缓存扩展后） | `regenerate_v34d_subcritical.sh` → `beta_minus_detector_v2.py` |
| κ̄⁺ vs 全局 κ̄ 诊断（可选） | `kappa_pos_mean_diagnostic.py` → `diagnostic_summary.json` |
| v34d trace cache | `regenerate_v34d_traces.py` → `results/v34d_traces_cache/*.npz` |

---

## 3. 稿外 / 实验室内工件（不进入主文数字）

（由原 `DATA_SHEET.md` §3 合并）

| 路径 | 用途 |
|------|------|
| `results/sprint_2/cross_substrate_summary.json` | 跨底物配对 Δ、门控结论 |
| `sprint_2/v35_vicsek/eta_sweep_summary.json` | η 扫 AUROC（与正文 Vicsek  headline 关系见方法/附录） |
| `sprint_2/v35_realdata/retrospective.json` | 13F 定性面板（附录 `app:realdata`，无正文硬数字） |

`paper/main.tex` 中 `CTZDelta*` / `LLMDelta*` 若为 **nan** 占位且未在 `\input{tex/...}` 使用，可在后续卫生清理中删除。

---

## 4. 已弃用声明（勿再写回论文）

（由原 `DATA_SHEET.md` §4 合并）

| 已弃用说法 | 原因 | 替代 |
|------------|------|------|
| 无来源的「260 step lead, CI…, n=24」 | `results/` 无匹配生产者 | v34d 配对 bootstrap 行 |
| 不提「在触发条件下」的「lead 全面优于」 | 与条件 lead / 总体 recall 混淆 | 摘要与实验节显式条件 framing |
| 无稀疏性 caveat 的「forward-looking」 | recall@precision 负载高 | 局限节 + Table 2 画像 |
| 无 `\agentLeadPriceSteps` 生产者时的「+40 steps vs price」硬陈述 | 旧摘要措辞 | E12 生成 `agent_vs_price_lag_macros.tex` |
| `n_sub=0` 时 β⁻ precision=1、FAR=0 | 空算术 | v2 检测器 `n/a` + 脚注说明 |
| CTZ「仅靠 YAML 旋钮固定 recall」 | 与 κ̄⁺ 标量接线混淆 | 代码与 headline bundle 统一用 `kappa_pos_mean` 等处 |

---

## 5. Sprint 2（已实现）— 交叉底物与门控

以下块由原 `DATA_SHEET.md` 中 **Sprint 2 (realized)** 自动区合并而来；**权威数据源**为 `results/sprint_2/cross_substrate_summary.json`（若存在 `update_data_md.py`，重跑可刷新旧 DATA_SHEET 中对应节）。

### 5.1 交叉底物 Δ（对 Srinivasan2026 配对）

| Direction | n_paired | median Δ | 95% CI | note |
|-----------|---------:|---------:|:----:|------|
| CWS → CWS (headline bundle) | 6 | 192 | [-35, 393] | reference (E1 headline) |
| CTZ → CTZ (Path A, v35) | 0 | nan | [nan, nan] | Sprint 2 / A (CI excl 0: ✗) |
| LLM-agent → LLM-agent (v35) | 0 | nan | [nan, nan] | Sprint 2 / B (CI excl 0: ✗) |

### 5.2 相对 CWS 的退化

| Substrate | (CWS_med − sub_med) / CWS_med |
|-----------|------------------------------:|
| CTZ Path A | — |
| LLM-agent | — |

### 5.3 G4（Vicsek）已实现

- Orientation-cosine agent graph AUROC：**0.639** CI **[0.509, 0.761]**  
- ABM headline AUROC（CWS 参考）：**0.91** [0.88, 0.94]  
- 相对 ABM 退化：**+29.81%**  
- Verdict：**PASS**

### 5.4 真实数据回顾（仅定性）

- 覆盖 episode：GFC_2007_2009、FlashCrash_2010、COVID_2020  
- 免责声明：仅定性面板；正文无数值；局限见附录 `app:realdata`。

### 5.5 门控结论（Sprint 2 close）

- CWS headline (G1)：**PASS**  
- CTZ v35 Path A：**PENDING/FAIL**  
- LLM-agent v35：**PENDING/FAIL**  
- Vicsek v35：**PASS**  
- 13F retrospective v35：**EMITTED (qualitative)**

### 5.6 Sprint 2 收束决策（叙事层）

- 「两底物加强」行：**False**  
- 「需要回退」行：**True**  
- Vicsek 主文可用：**True**  
- 2′ framing 触发：**False**  
- Ship Ricci headline：**True**

---

## 6. 工程与算力层面的「现实」

- **E01 trace cache**：多实验依赖；无缓存则全 pack 墙钟显著上升。  
- **E04 N=500 LP**：内存与时间的最大单点之一；可先用 Sinkhorn 填表再换 LP  headline。  
- **E03**：冷启动 LLM 代价高；策略上应 `readonly_strict` 并事先确认缓存覆盖 sweep。  
- **E15/E16**：PyTorch 与训练时长；若审稿范围仅限 lead/CCK，可策略性跳过。

---

## 7. 建议的后续工作（优先级供讨论）

1. **跑完并固化 E04** 的 N=200、N=500 行写入 `paper/auto`（或明确脚注「进行中」）。  
2. **E07/E08 与正文 RQ3 句子**对齐：池化 p 值与 per-seed 分数并存时避免读者误读。  
3. **完成宏兼容 shim** 与 `main.tex` 输入路径卫生（legacy 与语义化文件名双写）。  
4. **CTZ / LLM**：要么补实验至 n_paired>0 且 CI 可用，要么维持「回退」叙述并减少主文暗示强度。  
5. **消融表**：`A02`–`A10` 全量结果 → `ablation_table.tex` 一键再生。  
6. **β⁻ 亚临界样本**：扩展缓存后重算 FAR/precision，替换脚注中的 caveat。  
7. **Handoff / CI**：任何容差或路径变更写入维护者可见 changelog（若项目保留 `docs/CHANGELOG.md`）。

---

## 8. 与 `paper/main.tex` 的同步提醒

附录 `app:headline` 等处的 `\dataMdSync` 类宏（若存在）应对齐**最后一次数值刷新日期**，而非本文档版本号。

---

## 9. 索引

- **怎么跑、模块图、实验卡、宏速查**：[PROJECT_ARCHITECTURE_AND_RUNBOOK.md](PROJECT_ARCHITECTURE_AND_RUNBOOK.md)  
- **对外极简说明**：[README.md](../README.md)  
- **LLM 代理长上下文**：根目录 `HANDOFF.md`（不合并进本二文件）
