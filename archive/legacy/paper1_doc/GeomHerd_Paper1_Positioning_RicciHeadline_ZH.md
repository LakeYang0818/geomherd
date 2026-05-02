# GeomHerd Paper 1 — 定位声明（Ricci 流几何为核心，中文版）

---

## 立意

**GeomHerd: Measuring Herding via Ricci Flow Geometry on the Agent Interaction Graph in Multi-Agent Financial Simulators**

GeomHerd：在金融多智能体模拟器的 agent 交互图上，用 Ricci 流几何度量从众

## Intro

金融多智能体模拟器中的从众级联，目前只能在事后用输出端统计量（CSAD、波动率、相关图曲率）检测——它们都是下游、聚合、滞后的信号。我们把测量直接搬到模拟器自带的 agent 交互图上，用 *离散 Ricci 流的几何动力学* 度量从众：agent 之间耦合越紧，图上的离散 Ollivier-Ricci 曲率越向正方向集中；当系统接近相变时，Ricci 流上 *瓶颈点* (neckpinch) 的首达时 τ_sing 急剧缩短，给出一个具备前瞻性的标量预警信号。我们额外用一个码本利用率指标 V_eff 做信息论交叉验证，并通过一个曲率条件预测下游任务证明几何信号携带超出 7 个基线的预测内容。

## 问题

金融多智能体模拟器是金融稳定性研究里越来越中心的工具——它们能产生真实市场难以观测的从众级联事件，并按构造给出地面真值的相变标签。但目前检测从众级联起点的工具都不够用：

- **CSAD / Gong-Laplacian-CSAD** 是输出端统计量——下游、聚合、滞后，无法定位 *哪些* agent 在抱团；
- **Sandhu (Sci. Adv. 2016) / Samal (RSOS 2021) / Srinivasan (arXiv:2510.15942, 2026)** 把 Ricci 曲率搬到 *相关图* 上——但相关图是 agent 交互的下游影子，相关图上的 neckpinch 形成 *滞后于* agent 级耦合的 neckpinch；
- **Tessera 2026 / Shefin 2026** 等同期 MARL 工作把信息论探针 / critic 二阶导曲率搬到 agent 图上，但目标是 Dec-POMDP 推理审计与失败归因，不是即将发生的从众；
- **Bury-DL-EWS (PNAS 2021) / persistent-homology L1 (Ismail 2022)** 完全不利用多智能体 / 交互图结构。

我们填补的空白：把 Ricci 流的几何动力学（曲率 + 流 + 瓶颈点）搬到 agent 交互图上，让从众级联在它真正发生的层面被检测—— *causal upstream*，不是 *observational downstream*。

## 贡献

**核心贡献：** Ricci 流几何在 agent 交互图上作为金融多智能体模拟器的从众度量仪。

具体地：

1. **agent 图上的 Ricci 流诊断**：在金融多智能体模拟器的 agent 交互图上明确定义离散 Ollivier-Ricci 曲率 κ̄_OR(t)、Ricci 流瓶颈点首达时 τ_sing(t)。
2. **agent 图 vs 相关图的 lead-time 实证**：在两个有解析相变点的标定 ABM 底盘（Chen-Zheng-Tan 多层级；Cividino-Westphal-Sornette O(n) Ising）上，证明 *agent 图* 上的 ORC 比 *相关图* 上的 ORC（Srinivasan 2026 的方法）平均提前 ≥ X 个模拟步触发——这是与最近邻论文 Srinivasan 的核心差异化数字。
3. **与已有工作的一致性核对**：命题 1 连接 κ̄_OR 与标准 CSAD 估计量，证明 κ̄_OR 不与 25 年的 CSAD 文献开战，是兼容物；实证发现 κ̄_OR 比 CSAD 提前 ≥ 8 个模拟步触发。
4. **AUROC 头对头**：对照 7 个基线（CSAD、Gong-Laplacian-CSAD、Sandhu-Samal Forman-Ricci 相关图、Bury-DL-EWS、persistent-homology L1、Tessera-2026 AA 互信息、Srinivasan-2026 相关图 neckpinch）报 lead-time + AUROC + rliable IQM CIs。

**辅助证据（不是核心 contribution，但帮助说服审稿人）：**

5. **信息论交叉验证**：V_eff = exp(H(p)) 在与 ORC 同步的控制参数值附近坍缩，提供 *独立* 的信息论确认。这是 sanity check，不是 co-equal pillar。
6. **曲率条件预测下游任务**（折回的 P3）：在冻结的 Kronos 风格分词器上训练 AdaLN-Zero 条件预测头，证明几何信号 *携带超出基线的预测内容*——直接回答 ML 审稿人"这套测量到底有没有用"的诉求。

**鲁棒性（附录）：**

7. **跨底盘鲁棒性**：原封不动的诊断在 Vicsek flocking 上的迁移退化测试。不作为通用性 headline claim。

## 和原本计划 / 邻近论文的隔离

- **不是 通用 MARL 诊断工具**。不在 SMAX / Overcooked / Hanabi 上跑；跨底盘退到附录。这是清醒的 trade-off：用一个真实可拿到的小赢面（金融 ABM 上的 Ricci 流几何）换一个赢不了的大赌注（通用 MARL 诊断器在 Tessera/Shefin 主场对决）。
- **不是 联合诊断论文**。V_eff 是辅助证据，§6 是下游验证，核心 contribution 只有一个：agent 图上的 Ricci 流几何。
- **不是 V_eff 论文**。V_eff 用的是已有概念（FSQ Mentzer 2024、BSQ Zhao 2025），不在指标本身上 claim novelty；novelty 在 ORC + 流 + 首达时上。
- **不是 行为复杂度 scaling-law 论文**（Paper 2 单独做 BCF）。
- **不是 LLM-agent 金融模拟论文**。Behavioral-Consistency-Validation 2026 (arXiv:2602.07023) 已占据相邻位置；附录给一个 off-the-shelf TradingAgents 上的定性演示，明确作为 future work 而非贡献。
- **不是 交易策略 / paper trading 论文**。"Dragon-rider"、所有 P&L、live trading 都被排除。
- **不是 真实数据部署论文**。仅附录给 2007–08 / 2010 / 2020 的回顾性定性 case study。

## 关键差异化（必须正面 cite 并写入 §2）

| 邻近论文 | 它做了什么 | 我们的差异化 |
|---|---|---|
| **Srinivasan, arXiv:2510.15942, 2026** | NASDAQ-100 *相关图* 上的 ORC + Ricci 流 + neckpinch surgery | 在 *agent 图* 上做（causal upstream，不是 observational downstream）；τ_sing 是 *forward-looking 首达时* 而不是 *观察形成中的* neckpinch；实证：lead-time 提前 ≥ X 步——这一项必须有数字 |
| **Masum et al., IEEE Access 2026** | 神经 ODE 学习 Ricci 流做闪崩与传染预测 | 我们用 *离散*（非学习）Ricci 流；ABM 给出地面真值标签而非真实金融网络；首达时是显式标量而非神经 ODE 隐式动力 |
| **Sandhu Sci. Adv. 2016 / Samal RSOS 2021** | 相关图上的 ORC / Forman-Ricci 作为系统性风险指标 | agent 图，不是相关图；Ricci *流*，不是静态曲率 |
| **Tessera et al., AAMAS 2026** | Dec-POMDP 推理审计的互信息探针（AA / PIF / DAI） | 几何而非纯信息论；金融 ABM 而非 MARL 游戏；测量目标是即将级联而非推理审计 |
| **Shefin et al., AAMAS 2026** | critic 二阶导曲率做 MARL contagion graph，需要梯度访问 | 我们的曲率是 *离散 Ollivier-Ricci on 交互图*，不需要训好的策略 |
| **Behavioral-Consistency-Validation, arXiv:2602.07023, 2026** | LLM agent S&P 500 模拟中的风格切换一致性 + Mann-Whitney 对齐 | 系统级级联起点而非 agent 级风格对齐；底盘是标定 ABM 而非 LLM agent |
| **Weber group, arXiv:2509.22362, 2026** | 神经网络特征演化 = 离散 Ricci 流 | 同样数学机器，不同图（agent 交互 vs 特征图）、不同目的（级联检测 vs 表示演化） |
| **CSAD (Chiang-Zheng 2010) / Gong-Laplacian-CSAD 2023** | 输出端 / 整图聚合的从众回归 | 命题 1 给一致性；agent 图给 edge-level 局部化 + flow 给 forward-lookingness |

## Headline 数字目标

| 指标 | 目标 | 不达就降级到 |
|---|---|---|
| **agent 图 ORC vs 相关图 ORC 的 lead-time（vs Srinivasan）** | ≥ 5 步、CI 不含零、双底盘成立 | **核心 framing 塌；回退到联合诊断版本** |
| 命题 1 实证：κ̄_OR 在增广 CSAD 回归里 γ_3 < 0 | t > 10 σ on ≥ 30 seeds | 直接挂 |
| τ_sing lead-time CI 不含零 | 双底盘成立 | reframe 为"检测质量" |
| Cohen's d 在 cascade vs pre-cascade 窗口 | \|d\| > 2 on ≥ 30 seeds | 重做样本 |
| §6 cascade-window MAE：GeomHerd vs 7 基线 | rliable IQM CI 不交叠 | §6 弱化为"consistency check" |
| Vicsek 跨底盘迁移 | degradation < 50% | 退到附录 |

## 两个 framing 风险（动笔写 §1 之前必须想清楚）

### 风险 1：Srinivasan 护城河的实证支撑

这套 framing 的全部命脉是"agent 图比相关图早"。如果 lead-time CI 跨零，整个核心 contribution 就站不住，必须回到联合诊断版本。

**第一周必须跑的实验**：在 Chen-Zheng-Tan 单底盘、20 seeds、扫一个控制参数 κ ∈ {0.5, 1.0, 1.5, 2.0, 2.5}，每条轨迹同时算 (a) agent 图上的 ORC，(b) 价格相关图上的 ORC（Srinivasan 风格），看 (a) 的明显变化时间 vs (b) 的明显变化时间。报 lead-time 分布 + bootstrap CI。

如果 lead-time 中位数 ≥ 5 步且 CI 不跨零，绿灯，按本文件写 §1。
如果 lead-time 中位数 < 5 步或 CI 跨零，红灯，回到联合诊断版本（之前那份文件）。

### 风险 2：O(n) Ising 里"agent 图"是什么

在 Chen-Zheng-Tan 多层级 ABM 里，agent 图是 Watts-Strogatz 小世界 + 共同交易加权，是 *演化* 的，所以 ORC 随时间变。

但在 Cividino-Sornette O(n) Ising 里，spin-coupling 图通常是固定 lattice 或 fully connected，是模型 *参数* 而不是 *观测量*。如果固定 lattice，静态 ORC 是常量，Ricci 流就完全 trivial——你想表达的"agent 之间耦合结构演化"在 O(n) 上根本没法体现。

两个出路：

**出路 A**：把 spin agreement 做局部 edge weight。定义动态加权图 G_t = (V, E_lattice, w_t)，其中 w_ij(t) = max(0, σ_i(t) · σ_j(t))（O(n) spin 内积的非负部分）。这样 agent 图的 *拓扑* 是固定 lattice，但 *边权* 随 spin 演化而演化，ORC 就有非平凡动力学。这个定义和 Cividino-Sornette 的 Hamiltonian 自洽（Hamiltonian 本来就是 σ_i · σ_j 求和）。

**出路 B**：把第二底盘换成 agent 图本就动态的 ABM。候选：
- Bornholdt 模型 + co-trading dynamics（Giorgio 2025 arXiv:2504.19050 用过）；
- Chen 2015 multi-level + periodic rewiring（你 P1 doc 里已经引了）；
- Cont-Bouchaud 2000 random graph cluster 版本。

**建议**：先试出路 A，因为它保留 O(n) 的解析相变点（这是你想要的 ground truth），同时让 agent 图变得有动力学。如果出路 A 在实证上 ORC 演化不明显，再切到出路 B。

## 投稿路径

| 触发条件 | 投稿目标 |
|---|---|
| 风险 1 + 风险 2 都解决 + 全部 headline 数字达到 | NeurIPS 2026 主会，强投稿 |
| 风险 1 解决但 §6 cascade-window MAE 不全胜 | NeurIPS 2026 主会，§6 降级为 consistency check |
| 风险 1 不达（lead-time CI 跨零） | **回退到联合诊断版本**；或转 D&B track |
| Cividino-Sornette 重实现来不及（出路 A 也不行） | 单底盘 (Chen-Zheng-Tan) 投 D&B track |

---

## 与上版（联合诊断）的差异速查

| 维度 | 上版（联合诊断） | 本版（Ricci 流为核心） |
|---|---|---|
| 标题主语 | "joint geometry and information diagnostic" | "Ricci flow geometry on agent graph" |
| 核心 contribution 数 | 5 条并列 | 1 条核心 + 2 条辅助证据 + 1 条鲁棒性 |
| V_eff 的角色 | co-equal pillar | sanity check / 信息论交叉验证 |
| §6 下游预测的角色 | empirical centerpiece | 验证几何信号有 predictive content 的下游证据 |
| 与 Srinivasan 的差异化 | "agent graph + τ_sing 标量 + V_eff + 下游" 组合 novelty | "agent graph 比 correlation graph 早" 的单一 sharp claim |
| 故事弧线 | 三脚架 | 单刀直入 |
| 反驳面 | 大（每条腿都要守） | 小（守住一条 lead-time 数字就行） |
| 最大风险 | Tessera-AA-MI 在 cascade-window MAE 上追平 | agent vs correlation 的 lead-time CI 跨零 |
| 哪种情况下用上版 | 如果风险 1 的实证不达 | — |

