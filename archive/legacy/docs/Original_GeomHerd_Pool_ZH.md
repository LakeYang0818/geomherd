# Original_GeomHerd_Pool_ZH

---

## 目录

- **第 A 部分 — 项目立意**
  - A.1 触发整个项目的实证事实（Cividino 悖论）
  - A.2 三个操作性悖论
  - A.3 文献的五个空白
  - A.4 六项贡献
  - A.5 创新点对照表
- **第 B 部分 — 文献全景图（合并后的引用清单）**
  - B.1 实证羊群效应度量
  - B.2 带羊群机制的 ABM
  - B.3 LLM agent 在金融模拟中的应用
  - B.4 金融 / agent 网络上的 Ricci 曲率
  - B.5 神经 tokenization 与基础模型
  - B.6 零和心态与行为参数化
  - B.7 相变、早期预警、拓扑信号
  - B.8 MARL / 社会困境
  - B.9 社交交易
  - B.10 开源代码库
- **第 C 部分 — 数学框架（完整方程集）**
- **第 D 部分 — 行为复杂度边界（BCF）**
- **第 E 部分 — 架构与应用**
- **第 F 部分 — 实验套件与验证**
- **第 G 部分 — 工程实现脊柱**
- **第 H 部分 — 风险登记册**
- **第 I 部分 — 稿件层面元信息**
- **第 J 部分 — 原稿原文片段（逐字保留）**
- **第 K 部分 — 评审意见记录（合作者的诊断）**

---

# 第 A 部分 — 项目立意

## A.1 触发整个项目的实证事实（Cividino 悖论）

整个项目从 Cividino, Westphal & Sornette（*Phys. Rev. Research*, 2023）所点出的一个事实开始：

> **传染的真正传播者，是基本面交易者那种谨慎的、偏风险厌恶的再平衡——而不是他们的进攻性。**

机制：当噪声交易者扎堆涌入资产 A 时，A 价格上涨。基本面交易者为了回到目标权重，于是卖出 A 并买入 B、C、D。这些被动加仓推高了 B、C、D，又把噪声交易者吸引过去——级联就是这么产生的。临界羊群强度 κ_c 标记着稳定市场与系统性脆弱市场之间的相变。

这一个机制就足以重现金融文献关心的大多数 stylized facts：厚尾收益率（α ≈ 3）、波动聚类、杠杆效应、卖出端的非对称传染。

## A.2 三个操作性悖论

原稿用三个悖论来组织故事；保留一个作为论文开篇，另两个被吸收到后面的章节里。

1. **谨慎再平衡传播传染**——保留为 Act I 的开头。
2. **个体随机性越低，市场越不稳定。** 当 agent 越确定（模仿越强、探索越少、零和心态越重），系统就越接近临界点，小扰动会触发大规模集体反应。这是 Ising / O(n) 相变。→ 吸收进 Pillar A 的曲率单调性论证。
3. **LLM agent 太理性，根本不会羊群。** Hansen & Lee（FEDS 2025-090）和 Li et al.（arXiv:2602.07023, 2026）报告：开箱即用的 LLM agent 理性决策占比 61–97%（人类专业人士只有 46–51%），羊群发生率 0–9%（人类约 20%）。它们缺少真实地复现市场现象所需的行为丰富度。→ 吸收进 BCF（第 D 部分），构成 Paper 2 的动机。

## A.3 文献的五个空白


| #      | 空白                                             | 为什么重要                                                                                              |
| ------ | ---------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| **G1** | 没有人在 **agent 交互图** 上做 Ricci 曲率（只在股票相关性图上做）。    | 股票图是涌现的、下游的影子；agent 图——谁抄谁、谁在哪个抱团里——才是因果对象。在它上面测量应该更早、信息更丰富。                                       |
| **G2** | **CSAD**（25 年的统计羊群度量）和 **图曲率**（几何度量）之间没有正式的桥梁。 | Chang–Cheng–Khorana 2000 是教科书；Gong et al. 2023 把 Laplacian 能量加进 CSAD 增广回归。还没人把 OR 曲率和 CSAD 直接联系起来。 |
| **G3** | 没人做过 agent 行为 + 价格序列的 **联合 tokenization**。     | Kronos（Shi et al. 2025）做 K 线 token；ABM 模 agent 决策。两边没合过。                                           |
| **G4** | 没有原则性的 **行为复杂度 scaling 理论**。                   | Li et al. 2026 显示 LLM agent 行为只是部分一致。哪几个维度才真正起作用？是不是有一个 kink point，再加维度也没用？                        |
| **G5** | 没有 **曲率感知的元策略**。                               | 曲率被当作事后指标用过（Sandhu 2016）、做过崩盘预测（Masum 2026），但没人把它当作活信号驱动开仓 / 平仓。                                   |


## A.4 六项贡献


| C#     | 贡献                                                | 一句话主张                                                               |
| ------ | ------------------------------------------------- | ------------------------------------------------------------------- |
| **C1** | 在 agent 图上做几何羊群度量                                 | κ̄_OR(G_agent) 关于羊群强度 κ 单调递增，并在 κ_c 处出现尖锐的相变。                       |
| **C2** | CSAD–曲率桥（命题 1）                                    | CSAD_t ≈ σ_ξ √(2/π)·(1 − κ̄_OR(t))^{1/2}；曲率 Granger 引导 CSAD 5–20 步。 |
| **C3** | 价格 + 行为 + 曲率联合 tokenization 与 vocabulary collapse | V_eff = exp(H(p)) 在临界处坍缩；可作为单资产、模型无关的羊群指数。                          |
| **C4** | 行为复杂度边界（BCF）                                      | F(K) = F_max(1 − exp(−λK)) + ε(K)，存在 kink K* ≈ 6–12，再加维度只会引入噪声。     |
| **C5** | 曲率条件预测与早期预警                                       | AdaLN-Zero side-channel transformer，τ_sing 给出可计算的预警时长。              |
| **C6** | 羊群感知的元策略                                          | 把曲率塞进 PPO observation 的 MARL agent 在临界附近显著优于不知曲率的 baseline。         |


## A.5 创新点对照表


| 维度       | 传统做法                | GeomHerd                   | 优势                   |
| -------- | ------------------- | -------------------------- | -------------------- |
| 羊群检测     | 收益率截面 CSAD（事后、聚合）   | agent 图 OR 曲率（实时、边级、因果）    | 因果、本地、可预测            |
| 相变检测     | 模拟参数扫描              | Ricci flow 颈缩奇点 + V_eff 坍缩 | 可计算的早期预警，附预警时长       |
| Agent 建模 | 固定人格（2 类）或不受约束的 LLM | 行为复杂度边界——原则性的复杂度选择         | 保真度-效率最优权衡           |
| 预测       | 收益率上的 GARCH / LSTM  | 曲率条件 token Transformer     | 体系感知、几何、生成式          |
| 网络拓扑     | 静态 Laplacian 能量标量   | 完整 Ricci 曲率分布 + flow 动力学   | 丰富、动态、分层             |
| 应用       | 仅学术模拟               | 带曲率信号的 paper trading       | 真实 P&L 验证（仅后续 paper） |


---

# 第 B 部分 — 文献全景图（合并后的引用清单）

原稿里有三处重叠的参考清单。这里合并成一份。带 ★ 的条目按原稿的标星保留；研究增补部分有显式标注。

## B.1 实证羊群效应度量

1. Christie & Huang (1995) — CSSD。
2. Chang, Cheng & Khorana (2000) — CSAD。★★★★★
3. Chiang & Zheng (2010) — 国际羊群传染。
4. Hwang & Salmon (2001, 2004) — HS 贝塔离散度模型。
5. Gong, Li, Wang & He (Economic Modelling, 2023) — CSAD + Laplacian-energy-like (LEL)。★★★★★
6. Nguyen & Crane (PLOS ONE, 2025) — 社区级羊群。
7. ASEAN BiLSTM herding (ScienceDirect, 2025) — ML 预测的 CSAD。
8. Bikhchandani & Sharma (IMF, 2001) — 综述。
9. Dang & Lin (JBF, 2017) — CSAD null bias 修正。

## B.2 带羊群机制的 ABM

1. Chen, Zheng & Tan (PLOS ONE, 2013) — 非对称交易 + 羊群。★★★★★
2. Chen, Tan & Zheng (Sci. Reports, 2015) — 多层次羊群（个股 / 行业 / 市场）。★★★★★
3. Cividino, Westphal & Sornette (Phys. Rev. Research, 2023) — O(n) ABM；本项目的核心模拟器。★★★★★
4. Cont & Bouchaud (2000) — 随机图羊群。
5. Alfarano, Lux & Wagner (2005) — 非对称羊群估计。
6. Lux–Marchesi (1999) — 交互 agent + 厚尾。
7. Kaizoji, Leiss, Saichev & Sornette (2015) — 超指数泡沫。
8. Westphal & Sornette (2020) — Dragon-rider 套利者。
9. Sornette (Rep. Prog. Phys., 2014) — 物理 + 金融经济学综述。
10. Raseta, Silver & Bazarova (IEEE Access, 2025) — 多分量 Ising + 有界理性。
11. Giorgio (arXiv:2504.19050, 2025) — Bornholdt spin 模型 + S&P 500。
12. Xupeng Chen (arXiv:2604.03272, 2026) — 算法羊群 + 9950 万 13F 持仓。★★★★

## B.3 LLM agent 在金融模拟

1. Li et al. (arXiv:2602.07023, 2026) — 行为一致性与风格切换。★★★★★
2. Hansen & Lee (FEDS WP 2025-090) — LLM 羊群实验。★★★★
3. LLM Trading (arXiv:2502.15800, 2025) — 实验金融对照。★★★★
4. TradingAgents — Xiao et al. (arXiv:2412.20138, 2025)。
5. QuantAgents (EMNLP 2025 Findings) — 四 agent A 股框架。
6. Mehta (arXiv:2602.11619, 2026) — LLM 行为不一致性度量。
7. IMF (2024, 2025) — AI 在证券市场。
8. Financial Stability Board (2024) — AI 模型 monoculture。

## B.4 金融 / agent 网络上的 Ricci 曲率

1. Sandhu, Georgiou & Tannenbaum (*Sci. Adv.*, 2016) — 奠基。★★★★★
2. Samal et al. (*Royal Soc. Open Sci.*, 2021) — 在 S&P 500 / Nikkei 上比较四种曲率。★★★★★
3. Srinivasan (arXiv:2510.15942, 2025) — NASDAQ 上的 Ricci-flow surgery。★★★★★
4. Masum et al. (*IEEE Access*, 2026) — Neuro Ricci Flow；最近的竞品。★★★★★
5. Sánchez García & Gherghe (arXiv:2405.07134, 2024) — 把 Sandhu 扩到 NASDAQ，事后型。
6. Gosztolai & Arnaudon (*Nature Comms*, 2021) — multi-scale 动力学曲率。
7. Ni et al. (*Sci. Reports*, 2019) — Ricci flow 社区检测。
8. Ollivier (2009) — Markov 链上的 Ricci 曲率。
9. Jost & Liu (2014) — curvature-dimension 不等式。
10. Lin, Lu & Yau (2011) — 离散曲率极限。
11. Bai, Lin & Lu (*Amer. J. Math*, 2024) — 加权图上 ORC flow 的存在唯一性。
12. Gaban et al. (*Axioms*, 2026) — 土耳其市场维度坍缩，曲率放大 258%。

**ML 领域的曲率脉络（研究增补）：**

1. Topping, Di Giovanni, Chamberlain, Dong, Bronstein (ICLR 2022, Outstanding Paper) — over-squashing + balanced Forman 曲率。**ML canon。**
2. Nguyen et al. (ICML 2023) — BORF；ORC 是 over-smoothing/squashing 诊断的标准曲率。
3. Yu et al. (ICLR 2025) — PIORF（mesh GNN 上的物理感知 Ollivier-Ricci flow）。
4. Chen et al. (ICLR 2025) — Graph Neural Ricci Flow (GNRF)。
5. Wang et al. (AAAI 2026, arXiv:2508.02600) — Adaptive Riemannian GNN (ARGNN)。
6. Grover et al. (ICLR 2025) — CUSP / Spectro-Riemannian GNN。
7. Fesser & Weber (LoG 2023/2024) — augmented Forman-Ricci AFR-3/AFR-4，线性时间。
8. Hevapathige et al. (KDD 2025) — GNN 中的可学 Bakry-Émery 曲率。
9. Ye et al. (ICLR 2020) — CurvGN，第一篇 ORC message passing。
10. van der Hoorn, Lippner, Trugenberger, Krioukov (Discrete & Computational Geometry, 2023) — 随机几何图的 Ollivier 曲率收敛到流形 Ricci。
11. Hehl et al. (arXiv:2509.22362, 2025) — 神经特征几何 = 离散 Ricci flow。
12. Devriendt & Lambiotte (arXiv:2201.06385, 2022) — resistance curvature。
13. Tori, Holst, Ginis (2024) — 反向证据：GNN-rewiring 收益部分来自超参。

## B.5 神经 tokenization 与基础模型

1. Kronos — Shi et al. (arXiv:2508.02739, AAAI 2026)；14.7k★。★★★★★
2. van den Oord, Vinyals, Kavukcuoglu (NeurIPS 2017) — VQ-VAE。
3. Razavi et al. (NeurIPS 2019) — VQ-VAE-2（分层 + EMA）。
4. Esser et al. (CVPR 2021) — VQ-GAN。
5. Mentzer et al. (ICLR 2024, arXiv:2309.15505) — FSQ。**★ 关键。**
6. Yu et al. (ICLR 2024) — MAGVIT-v2 / LFQ；熵正则化的隐式码本。
7. Zhao, Xiong, Krähenbühl (ICLR 2025, arXiv:2406.07548) — BSQ；用了 "effective vocabulary" 这个表述。**★ 关键。**
8. Lee et al. (CVPR 2022) — RQ-VAE（残差 VQ）。
9. Dhariwal et al. (2020) — Jukebox；随机重启修死码。
10. Łańcucki et al. (IJCNN 2020) — perplexity 作为码本健康指标。
11. Roy et al. (2018) — index collapse 这个名字的来源。
12. Zheng & Vedaldi (ICCV 2023) — CVQ-VAE / online clustered codebook。
13. Zhu et al. (ICCV 2025) — SimVQ；用一层线性映射修 representation collapse。
14. Takida et al. (ICML 2022 / TMLR 2024) — SQ-VAE / HQ-VAE。
15. TOTEM (TMLR 2024) — 时序中离散 > 连续。
16. Huh et al. (ICML 2023) — VQ 中的 STE 病态。
17. Fifty et al. (2024) — rotation-trick STE。
18. Raissi et al. (J. Comput. Phys., 2019) — PINN。
19. DSN-PINNs (arXiv:2510.09422, 2025) — 中国 A 股 GBM 上的 Fokker-Planck。
20. Peebles & Xie (2023) — AdaLN-Zero。

## B.6 零和心态 / 行为

1. Andrews-Fearon & Götz (JPSP 2024) — 跨国 ZSM 证据。★★★★★
2. Davidai & Tepper (Nature Reviews Psychology, 2023) — ZSM 触发通道。★★★★
3. Hughes et al. (NeurIPS 2018) — MARL inequity aversion。
4. PNAS 2025 — ZSM 的演化动力学。
5. Różycka-Tran et al. (2015) — 零和信念作为社会公理。

## B.7 相变、早期预警、拓扑信号

1. Scheffer et al. (*Nature*, 2009) — critical transitions 早期预警。**canon。**
2. Dakos et al. (*PLOS ONE*, 2012) — 方法学清单 + R 工具箱。
3. Boettiger & Hastings (*J. R. Soc. Interface*, 2012) — EWS 的 ROC + 似然比评估。
4. Bury et al. (*PNAS*, 2021) — 深度学习 EWS 分类器。
5. Carpenter & Brock (2006) — rising variance 作为 EWS。
6. Kéfi et al. (2014) — 空间 EWS。
7. Wissel (1984) — characteristic return time。
8. Kuehn (2011) — fast-slow 随机框架。
9. Liu et al. (*PRX*, 2024) — GIN-GRU 网络 tipping 预测。
10. Masuda et al. (*Nat. Comm.*, 2024) — 多节点 EWS 聚合。
11. Cole, Loges, Shiu (*PRB*, 2021) — TDA 作为序参量。
12. Akingbade et al. (CNSNS, 2024) — 解释 TDA 为什么领先。
13. Gidea & Katz (*Physica A*, 2018) — 崩盘前 TDA persistence-landscape 范数上升。
14. Guritanu et al. (Computers, 2025) — 实用 TDA 泡沫检测。
15. H-LPPLS (arXiv:2510.10878, 2025) — LPPLS + NLP。
16. Filimonov & Sornette (2013) — LPPLS confidence indicator。
17. TDA-LPPLS (Comm. Nonlinear Sci., 2024) — TDA 检测泡沫的形式证明。
18. Adams & MacKay (2007) — Bayesian Online Changepoint Detection。
19. Saatçi, Turner, Rasmussen (ICML 2010) — GP change-point 模型。
20. Truong et al. (2020) — 离线 CPD 综述。
21. Aminikhanghahi & Cook (2017) — CPD 综述。
22. Page (1954); Lorden (1971); Lucas & Saccucci (1990) — CUSUM、EWMA。
23. Wu & Keogh (2023) — 时间序列异常 benchmark 批评。
24. Liu & Paparrizos (NeurIPS 2024) — TSB-AD benchmark。
25. Kaplan et al. (2020) — neural scaling laws（BCF 类比）。
26. Mei, Montanari, Nguyen (*PNAS*, 2018) — 均场 NN 极限；**命题 1 的模板。**
27. Hertz & Tyrcha (2025) — 深度 RNN 的玻璃动力学 + critical slowing down。
28. Hennick & Corlouer (arXiv:2603.29805, 2026) — DL 中相变的谱早期预警。
29. Trugenberger (2017) — 组合量子引力；Ricci 作为序参量的先例。
30. Bahri 等 (Annual Review CMP, 2020) — 深度学习的统计力学综述。

## B.8 MARL / 社会困境

1. Leibo et al. (AAMAS 2017) — 时序社会困境。
2. Hughes et al. (NeurIPS 2018) — inequity aversion。
3. Reciprocators (NeurIPS 2024) — 内在互惠。
4. Ren (IJCAI 2024) — 选择性交互 + 长期经验。
5. Evolutionary MARL (arXiv:2411.10459 / Chaos 2025) — 公共品博弈。
6. GovSim (Piatti et al., NeurIPS 2024) — LLM 战略交互。
7. StockMARL (ICAIF 2025) — 异质 MAS。
8. Dou et al. (2025) — RL 串通 vs. 羊群。
9. Yang et al. (ICML 2018) — Mean-Field MARL。
10. Tessera et al. (AAMAS 2026 / preprint 2025) — Probing Dec-POMDP Reasoning；**diagnostic suite 框架先例。**
11. ZSC-Eval (Wang et al., NeurIPS 2024) — evaluation toolkit 措辞。
12. JaxMARL (Rutherford et al., NeurIPS 2024 D&B) — evaluation crisis 先例。
13. BenchMARL (Bettini et al., NeurIPS 2024) — reproducibility crisis 先例。
14. DEBATE (Chuang et al., NeurIPS 2025 D&B) — premature convergence 措辞。
15. Zhu et al. (2025) — LLM 多 agent 系统的羊群行为。
16. MeltingPot 2.0 (Agapiou et al.); MeltingPot Contest (Trivedi et al., NeurIPS 2024)。
17. Concordia, Generative Agents (Park et al., UIST 2023), SOTOPIA (Zhou et al., ICLR 2024), AgentBench。
18. Hu, Xie, Liang, Chang (ICML 2022) — 通过角色多样性做策略诊断；**单标量诊断的先例。**

## B.9 社交交易

1. Heimer & Simon (SSRN 2022) — 社交交易平台羊群。
2. Pelster & Hofmann (JBF 2018) — 社交交易中的 disposition effect。

## B.10 开源代码库


| 组件               | 仓库                                          | 用途                              |
| ---------------- | ------------------------------------------- | ------------------------------- |
| ORC + Ricci flow | `saibalmars/GraphRicciCurvature`            | 核心曲率管线                          |
| K 线 tokenizer    | `shiyu-coder/Kronos`（14.7k★）                | 基线                              |
| VQ-VAE 工具箱       | `lucidrains/vector-quantize-pytorch`（3.2k★） | FSQ / BSQ / LFQ / 残差 VQ         |
| 曲率 GNN           | `yuyudeep/piorf`                            | mesh GNN 曲率 rewiring            |
| PINN             | `lululxvi/deepxde`（4k★）                     | Fokker–Planck 反问题               |
| LPPLS            | `Boulder-Investment-Technologies/lppls`     | 泡沫 baseline                     |
| 多 agent LLM      | `TauricResearch/TradingAgents`（8.7k★）       | LLM agent baseline              |
| 金融网络             | `asamallab/StockMarkNetIndicator` 等         | MST + Forman-Ricci              |
| Multi-scale 曲率   | `agosztolai/geometric_clustering`           | 多尺度动力学曲率                        |
| OT               | `PythonOT/POT`                              | Sinkhorn                        |
| Vicsek 模型        | `Stanvk/vicsek` 等                           | 跨域通用性实验                         |
| MARL             | MeltingPot 2.0, SocialJax, JaxMARL          | 跨域通用性（MARL 侧）                   |
| 多种子统计            | `agarwl/rliable`                            | IQM、BCa CI、performance profiles |


---

# 第 C 部分 — 数学框架

## C.1 两层数据生成过程

把数据生成过程显式写成两层结构，正是为了支撑 agent-graph 的重置：

- **Layer 1：agent 图** G^A_t = (V^A, E^A_t, w^A_t)。顶点是 agent；边权刻画行为耦合强度——模仿、共同交易、O(n) Hamiltonian 下的意见对齐。
- **Layer 2：股票图** G^S_t，由滑动窗口的收益相关矩阵生成。

Layer 2 是 Layer 1 的确定性投影加外生噪声：一群 agent 在某个篮子上抱团交易，会让该篮子内收益相关，从而让 G^S_t 的对应位置出现正项。

因为 Layer 2 是 Layer 1 的粗化投影，Layer 1 上有的曲率信号到 Layer 2 上必然 (a) 要等到价格冲击落地之后才出现，(b) 被聚合稀释，(c) 不知道是哪个 agent 子集导致的。Agent 图把这三点都保住。

## C.2 ABM 公式

### C.2.1 价格生成

$$r_k(t) = \frac{D_k(t)}{\lambda_k N},\quad D_k = N_{\text{buy},k} - N_{\text{sell},k}.$$

### C.2.2 基本面交易者（CARA + 再平衡）

$$q_k^{\text{fund}} = \frac{F_k - P_k}{\gamma_i \sigma_k^2},\quad \text{当 } |w_k - w_k^*| > \delta \text{ 时再平衡。}$$

### C.2.3 O(n) 噪声交易者 Hamiltonian

$$H(\sigma) = -\kappa\sum_{\langle i,j\rangle} \sigma_i\cdot\sigma_j - \sum_i h_i\cdot\sigma_i,$$
$$h_{i,k} = \alpha_{\text{mom}}r_k(t-1) + \alpha_{\text{fund}}(F_k - P_k)/P_k.$$
Metropolis 接受概率 P(σ_i → σ_i') = min(1, e^{−β ΔH}).

### C.2.4 非对称交易（Chen 2013）

P_trade,i 在牛 / 熊状态下取不同值，比 A_trade = P_bull/P_bear。

### C.2.5 多层次羊群（Chen 2015）

σ_i^eff = w_stock σ_i^stock + w_sector σ_i^sector + w_market σ_i^market。

### C.2.6 均值场临界点

$$\kappa_c = \frac{n}{\beta N}.$$
临界附近 Landau 势 V(φ) = a₂φ² + a₄φ⁴，a₂ ∝ (T − T_c)。

### C.2.7 ZSM 形式的 MARL 奖励

$$R_i = r_{\text{port},i} - z_i \max(0, \bar r_{\text{others}} - r_{\text{port},i}) + \lambda_{\text{curv}} \mathbb{1}[\text{已退出抱团}].$$

## C.3 Agent 图上的几何度量

α-lazy 随机游走邻域测度：μ_x(v) = α (v=x)、(1−α)w(x,v)/W_x (v∈N(x))、0 (其他)。

**Ollivier–Ricci 曲率：**
$$\kappa_{OR}(u, v) = 1 - \frac{W_1(\mu_u, \mu_v)}{d(u, v)}.$$

W₁ 用 Sinkhorn（Cuturi 2013）求；小图上退化到精确 LP。

**三条定性事实：**

- 抱团内部边：κ_OR > 0；
- 抱团之间的桥：κ_OR < 0；
- 引发 GNN over-squashing 的瓶颈：κ_OR ≪ 0。

**图上均值：** κ̄_OR(t) = (1/|E_t|) Σ_e κ_OR(e; t)。

## C.4 瓶颈点、Ricci flow、奇点时间 τ_sing

**离散 Ricci flow：** w^{(s+1)}(x,y) = w^{(s)}(x,y)·(1 − ε κ_OR^{(s)}(x,y))。

**瓶颈点：** 边 (u, v) 在时刻 t 满足 (1) κ_OR(u,v;t) ≤ κ⁻；(2) u、v 各自处于规模 ≥ η|V| 的不同正曲率连通分量内（默认 η = 0.05）。

**轨迹：** κ_p(t) = min_{e ∈ 瓶颈集} κ_OR(e; t).

**奇点时间：**
$$\tau_{\text{sing}} = \min t \geq t_0 : \kappa_{\mathrm{p}}(t) \leq -\kappa^* ,$$
κ* 取前期窗口上 |κ_p| 的 99 分位。运营上，τ_sing 就是抱团结构对外形成脆弱桥的时刻。验证集上比波动率尖峰早 8–24 步；多种子分布是 M5/E6 交付物。

**Surgery 集：** E_surgery = {(u,v): |κ_OR^{(s)}| < ε_neck ∧ w^{(s)} > μ_w + 2σ_w}。把绝对阈值换成每次迭代的 z-score，使 τ_sing 对 flow step 不敏感。

## C.5 CSAD–曲率桥（命题 1）

**假设 1（O(n) 均值场）：** Agent 在 O(n) Hamiltonian 下演化；序参量 M(t) = ‖(1/N)Σ_i s_i(t)‖ 容许 1/N 展开。
**假设 2（线性价格冲击）：** r_{i,t} = β_i M(t) + ξ_{i,t}，ξ_{i,t} 是独立、零均值、方差 σ_ξ² 的特异噪声。

**命题（曲率–CSAD 关系）：**
$$\boxed{\mathrm{CSAD}*t = \sigma*\xi\sqrt{2/\pi}(1 - \bar\kappa_{OR}(t))^{1/2} + \mathcal{O}(N^{-1/2}),}$$
对 κ̄_OR ∈ [−1, 1) 成立，远离 κ_c。

**增广 CCK 回归：** CSAD_t = α + γ_1|R_m| + γ_2 R_m² + γ_3 κ̄_OR + ε_t。期望 γ_3 < 0，且 γ_2 仍然显著。

**领先性：** 验证集上交叉相关滞后 ℓ* ≈ −20 步（Granger 检验在 lag 1, 5, 10, 20 上证伪 H_0）。

**临界处的崩坏：** κ → κ_c 时桥关系失效——离散度通过临界涨落发散，κ̄_OR 反而饱和。两个 regime 用发散速率区分。

## C.6 分层 tokenization 与 V_eff

- **第 1 级：** 每条边的特征 (κ_e, w_e, deg_u, deg_v) → 码本 K_1 = 64。
- **第 2 级：** 第 1 级 token 图的连通分量 → (κ̄_c, |V_c|, |E_c|, ρ_c) → 码本 K_2 = 16。

**有效词表：**
$$V_{\text{eff}}(t) = \exp\bigl(-\sum_k p_k(t)\log p_k(t)\bigr).$$

均匀使用时 V_eff = K_2；单一 token 主导时 V_eff = 1。

**为什么 V_eff 是个有信号意义的量（机理）：** H(p) 的上界由实现路径上的熵控制；后者经 Pinsker / log-Sobolev 不等式被对齐导致的方差收缩控制，即 1 − m² ≈ 1 − κ̄_OR。所以 dV_eff/dκ 在 κ_c 处应像均值场磁化率一样发散。

VQ-VAE 损失 L_tok = L_recon + β_1‖sg[z]−e‖² + β_2‖z−sg[e]‖² + β_3 L_hierarchy。可选 BSQ / FSQ / LFQ / SimVQ。

## C.7 曲率条件 Transformer side-channel

Decoder-only：6 层 × 8 头 × d_model 256；context 512；通过 AdaLN-Zero 用 g_t = (κ̄, V_eff, κ_p) 调制：
$$\text{embed}_t = E[\text{token}*t] + PE(t) + \text{Linear}*{\text{geo}}(g_t).$$

side-channel 零初始化，使第 0 步退化为纯收益–成交量 baseline。

## C.8 GNRF / PINN / MARL

**GNRF 节点 ODE：** dX_i/dτ = Σ_j κ̃(i,j,τ)(X_j − X_i) + f_θ(X_i, g_i)；双侧约束的 Dirichlet energy 防止 over-smoothing/over-sharpening。

**均值场 Fokker–Planck (PINN)：** 含价格 SDE 漂移和扩散，外加 m 维上的演化方程；正向（预测分布）和反向（推断 κ）两种用法。

**BCF scaling law：** F(K) = F_max(1 − e^{−λK}) + ε(K)，K* = argmax[F(K) − cK]。

## C.9 符号表

（与英文版相同。略，可参见英文 Pool 的 C.9。）

---

# 第 D 部分 — 行为复杂度边界（BCF）

## D.1 动机与猜想

最近一波 LLM-agent 金融模拟暴露出一个矛盾：一类模型 "太理性"（Hansen & Lee 2025），另一类只是 "部分行为一致"（Li et al. 2026）。整个领域缺一个原则性框架来回答：**到底要建模多少个行为维度，模拟才足够忠实？**

定义 F(K) = 1 − d(S_K, S_empirical)，K 是 persona 维度数，S_K 是模拟产出的 stylized fact 向量，d 是归一化欧氏（或 Wasserstein）距离。

Scaling law 猜想：F(K) = F_max(1 − e^{−λK}) + ε(K)，最优复杂度 K* = argmax_K [F(K) − cK]。

指数饱和形式是 *posited*，不是从头推出来的。审稿人会问。回应：每加一个维度都解释残差中的 λ 比例——序贯信息增益（PCA、决策树都是这种结构）；ε(K) 在 "每维度恒定噪声" 假设下大致线性增长。报告备选族（power law、log）。

## D.2 行为维度五层目录


| 层               | K      | 维度                                                  |
| --------------- | ------ | --------------------------------------------------- |
| **1 — 核心**      | 2–4    | 风险厌恶、羊群强度、损失厌恶、基本面 vs. 技术派。                         |
| **2 — 标准行为金融**  | 5–8    | Disposition effect、过度自信、锚定、近期偏差。                    |
| **3 — 社会 / 心理** | 9–16   | 零和心态、财富差异敏感度、社会地位、叙事敏感度、后悔厌恶。                       |
| **4 — 细粒度**     | 17–32  | 模糊厌恶、心理账户、注意偏差、心情、确认偏差。                             |
| **5 — 详尽**      | 33–128 | 禀赋效应、现状偏好、母国偏好、熟悉性、代表性、易得性、framing、沉没成本、赌徒谬误、货币错觉…… |


## D.3 BCF 实验

K ∈ {2, 4, 6, 8, 12, 16, 24, 32, 64, 128} × 100 次 ABM。N = 500、n = 4、T = 5000。LLM persona 用结构化 prompt；经典 agent 通过修改效用函数和决策规则。用 6 个基准指数（S&P 500、Nikkei、FTSE、DAX、Hang Seng、Shanghai）的 stylized fact 向量做对照（沿用 Chen 2013 校准）。Bootstrap CI 拟合 F(K)、识别 K*。K > K* 时逐维剔除做 ablation。

期望 K* ≈ 6–12。任何结果都可发表。

## D.4 与几何的闭环

把 BCF 定位为几何的 *校准工具*，而不是平行论证：

1. K → K* 时，模拟出的 κ̄_OR^(sim)、V_eff^(sim)、τ_sing^(sim) 收敛到真实数据的对应量；
2. CSAD-曲率 R² 在 K* 处取最大——可证伪；
3. 真实市场处于 K_emp，LLM 群体处于 K_LLM ≪ K_emp 时正常状态下会 "羊群不足"，但极端状态下可能产生不同的同步失效模式——这是 AI monoculture 风险的可量化把手。

---

# 第 E 部分 — 架构与应用

## E.1 四层管线

```
Layer 1: ABM 模拟引擎
  ↓ (价格、agent 行为、交互图)
Layer 2: 几何度量管线
  ↓ (曲率分布、聚类分解、τ_sing、d_int)
Layer 3: 神经 tokenization + 预测
  ↓ (token 序列、V_eff、曲率条件预测)
Layer 4: 应用
  ├── 早期预警（τ_sing + V_eff + 曲率趋势）
  ├── 曲率感知 MARL trading agent
  ├── 羊群套利元策略
  └── BCF 行为复杂度分析
```

## E.2–E.4 ABM / 几何 / 神经

详见 Pool EN 对应小节，公式与英文版完全对齐。

## E.5 应用 1 — 早期预警

F_t = w_1 g_1(τ_sing) + w_2 g_2(V_eff) + w_3 g_3(dκ̄/dt)。权重通过历史级联事件做逻辑回归校准（或用一个小 transformer head 做端到端可微）。Benchmark 包括 VIX、CSAD、LPPLS、TDA。目标领先 5–50 交易日。验证 S&P 500 1998–2025，目标事件 2000 / 2008 / 2010 / 2020 / 2023。

## E.6 应用 2 — 曲率条件预测

带几何 side-channel 的 transformer，对临近相变特别敏感；可在反事实 κ̄ 下采样路径；不确定度按距临界点的远近自动校准。Metric：RankIC、MAE、方向准确率、calibration。

## E.7 应用 3 — 羊群套利元策略

带几何信号的 dragon-rider 策略：

1. 亚临界：标准均值回归 / 因子；
2. 接近临界（τ_sing 下降）：通过 Ricci-flow surgery 找到最大抱团，顺其方向，触发条件 τ_sing < 阈值 或 V_eff < 阈值；
3. 级联触发：清仓 + long volatility；
4. 级联后：在超卖资产上反向开仓。

Live validation：US 股票通过 IBKR API 6 个月 paper trading。指标：Sharpe、最大回撤、级联避开率。

## E.8 / E.9 应用 4 / 5 — 平台设计 / AI monoculture

延后处理。E.8 在论文里只作为 broader-impact 一段；E.9 已被吸收进 D.4。

---

# 第 F 部分 — 实验套件与验证

## F.1 八个实验


| #      | 目标                                                                         | 服务          | 类型    |
| ------ | -------------------------------------------------------------------------- | ----------- | ----- |
| **E1** | 相变特征：κ̄、Var_κ、V_eff、d_int、C、级联频率、γ_2 都在 κ_c 处转折。                           | II.2、II.4   | [C]   |
| **E2** | CSAD-曲率桥：CSAD ≈ σ_ξ√(1 − κ̄_OR)，R² > 0.8；Granger 引导 5–20；优于 Gong 2023 LEL。 | II.3        | [M+C] |
| **E3** | 早期预警：与 Sandhu 股票图、LPPLS、VIX、CSAD 比 AUC。                                    | II.5、IV.2   | [C]   |
| **E4** | 预测：曲率条件 transformer 优于 Kronos / 无几何 / GARCH / LSTM。                        | IV.1        | [C]   |
| **E5** | BCF：F(K) 曲线、K*、维度剔除 ablation。                                              | III.2、III.3 | [T+C] |
| **E6** | MARL ablation：曲率感知 vs. 不感知。                                                | IV.3        | [C]   |
| **E7** | 真实数据验证：Sandhu 复现、13F 图领先股票图、增广 CSAD 优于 LEL、V_eff 在 5 次危机处下跌、PINN 推断 κ。     | Act V       | [C]   |
| **E8** | V_eff(κ) 曲线在 κ_c 处出现明显跌落。                                                  | II.4        | [M+C] |


## F.2 头号定量结果

参见英文 Pool F.2 表。

## F.3 验证策略

ABM 模拟提供 ground truth；真实市场两条平行轨道：(a) 加密永续（BTC/ETH/SOL，覆盖 2022 LUNA、FTX）；(b) 美股（S&P 500 + NASDAQ-100，覆盖 2008、2010、2020、2023）。ABM ↔ 真实数据交叉印证是最重要的可信度论据。

---

# 第 G 部分 — 工程实现脊柱

## G.1 仓库结构 / G.2 依赖 / G.3 六大算法 / G.4 时间线

与英文 Pool 一致。中文版保留同样的目录树和伪代码不重复。

---

# 第 H 部分 — 风险登记册

参见英文 Pool 第 H 部分；中文表用同样的字段。**新增针对 NeurIPS 的两条已加粗：**

1. "这是金融论文披着 NeurIPS 外衣"——通过 diagnostic-toolkit framing、上来就引 GNN-curvature canon、加跨域 Vicsek 实验来缓解；
2. 单 trace 的 τ_sing 图——必须做多种子，附 rliable BCa CI 和 ROC 对比 baseline。

---

# 第 I 部分 — 稿件层面元信息

## I.1 风格

- 原稿用 REVTeX 4-1 / `aip,reprint,floatfix`，双栏 AIP 格式，数字上标引用；
- **NeurIPS 重投必须改成 NeurIPS 2026 单栏样式；**
- 不用 em-dash 做插入语；
- 不在开头堆带编号的 contribution 列表，而是把贡献写进 introduction 的论证流；
- 表 1 与表 B 把所有数字与符号性主张统一管理；
- 第 VIII 节明确把可靠主张和初步主张分开；初步项标 †。

## I.2 图清单 / I.3 原稿夸大之处

参见英文 Pool。

---

# 第 J 部分 — 原稿原文片段

J.1（abstract）、J.2（introduction）、J.3（命题与证明草图）、J.4（声明 + 复现性 checklist）逐字保留——见英文 Pool。中文版不另行翻译，避免破坏原文证据链；后续用到这些片段时直接引用英文。

---

# 第 K 部分 — 评审意见记录（合作者诊断）

合作者的核心判断驱动整个 reframe：

> "现在这稿读起来像 *金融阿尔法 + 物理定理*，不像 ML。前三点（曲率作为结构性 alpha、价格是几何的下游、词表坍缩作为风控）都是 *non-CS contribution*。四个评审里至少两个会判它和 ML 无关，desk reject。"
>
> "想真的过 NeurIPS，必须把整个东西重置成 *agent simulation 诊断工具*。要 highlight 我们是在 *跑多 agent 模拟*，并在上面找到 *更合适的协同性指标*。标题、phrasing、abstract，都要改。abstract 里 'κ_OR ≈ +0.29' 这种东西评审看一眼就走人。"
>
> "一个稍微能接受的结构：(1) 解释什么叫 herding，传统金融为什么找不到；(2) given 当下的 LLM 架构，我们开始做 agentic simulation，在里面找到了更合适的指标；(3) 然后才介绍三点，全程往 agent 上靠。整个 tone 必须往 ML 偏。"

这一段是 3-paper 切分的脊柱：P1 就是这份 *agent-simulation 诊断工具* 论文；P2 是 BCF；P3 是曲率条件预测。

---

*Pool（中文）结束。配套：`Original_GeomHerd_Pool.md`（英文）。*