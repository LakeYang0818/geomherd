# GeomHerd_3Papers_Evolution_ZH.md
**3 篇论文的拆分与彼此演化关系——中文版**

原 GeomHerd 文档想用一篇论文同时讲六件事。合作者从 NeurIPS 适配性的角度做了诊断后，我们把它拆成三篇，每篇各做好一件事，并且把"产物 / 主张" 从前一篇明确交接给下一篇。

---

## 1. 一张总览表

| | **P1 — 诊断工具** | **P2 — 行为复杂度边界（BCF）** | **P3 — 曲率条件预测** |
|---|---|---|---|
| **核心主张** | 在多 agent 模拟器的**交互图**上做三种结构 / 信息论诊断，比输出端统计量**更早、更局部**地发现协同。 | 多 agent 模拟器的 persona 维度 `K` 服从饱和 scaling law `F(K) = F_max(1 − e^{−λK}) + ε(K)`，存在 kink `K* ≈ 6–12`。 | 模拟器交互图上的几何 side-channel 通过 AdaLN-Zero 调制改进 token 级金融预测。 |
| **NeurIPS 定位** | *诊断工具* 论文——多 agent 模拟器评测（先例：Tessera 2025、ZSC-Eval、JaxMARL、BenchMARL、DEBATE）。 | *Scaling-law* 论文——行为模拟（先例：Kaplan 2020、Henderson 2018）。 | *基础模型 side-channel* 论文——时间序列预测（先例：Kronos AAAI 2026、AdaLN-Zero、FSQ/BSQ）。 |
| **研究对象（ML 友好语言）** | 多 agent 模拟器（MARL / LLM-agent / ABM）。 | 由 persona 维度参数化的多 agent 模拟器。 | 把多 agent 模拟器视为预测模型的 *数据源*。 |
| **从 ML 借的工具** | 离散 Ricci 曲率（Topping 2022、BORF 2023、PIORF 2025）；VQ 码本利用率（FSQ 2024、BSQ 2025）；change-point / EWS（Boettiger 2012、Bury 2021）。 | Scaling-law 拟合；rliable bootstrap CI（Agarwal 2021）；ablation 方法学。 | AdaLN-Zero（Peebles 2023）；曲率感知 GNN 架构（GNRF、ARGNN）；causal autoregressive transformer（Kronos）。 |
| **头号图表数字** | D2 effect size `|d| > 2`；D5 lead `8–24` 模拟步。 | F(K) 曲线 + bootstrap CI；K*。 | 加 / 不加几何 side-channel 的 RankIC / MAE 对比。 |
| **验证对象** | 三个金融 ABM + 一个跨域模拟器（Vicsek）。 | 同样的 ABM 在不同 K 下；六指数校准。 | S&P 500 / Shanghai 真实日频；Kronos baseline。 |
| **故意排除的范围** | 预测建模；persona 维度校准；交易策略。 | 几何管线（只消费、不引入）；预测建模。 | 诊断理论；persona 理论（都从 P1 / P2 *引入*）。 |
| **投稿目标** | NeurIPS 2026 主会。 | NeurIPS 2027 主会或 ICML 2026。 | 视 P1 / P2 进展，workshop 或正会。 |

---

## 2. 每篇论文从原稿继承的内容

### 2.1 P1 继承

| 原章节 | P1 处置 |
|---|---|
| Acts I、II.1–II.5（storyline.md） | 保留，重写为 *多 agent 模拟器诊断* 故事。 |
| `main.tex` §III–V（方法） | 保留，改成 NeurIPS 单栏。 |
| §VII 实验（E1–E4、E6） | 保留。 |
| §VII 实验（E5 BIC 选码本） | 保留。 |
| §VII 实验（E7、E8 策略） | 删除（→ P3，如有）。 |
| 命题 1 + 证明草图 | 保留，但从 "定理" 降级为 "与已有度量的一致性核对"。 |
| 图 1、2、4（曲率、验证、V_eff） | 保留。 |
| 图 3（5 panel CSAD bridge） | 保留 (a)(b)(e)；(c)(d) 降到 supp。 |
| 图 5（pinch point） | 保留，**必须改成 multi-seed**。 |
| 图 6、7（策略、端到端） | 删除。 |
| 风险登记册（大多数行） | 保留。 |

### 2.2 P2 继承

| 原章节 | P2 处置 |
|---|---|
| Act III（storyline.md）：BCF 动机、猜想、Tier 1–5 目录 | 核心。 |
| §VIII 讨论中关于 Li et al. 2026 的部分 | 核心。 |
| 实验 E5 BCF 扫描 | 核心。 |
| 风险行 "BCF 函数族可辩护性" | 核心。 |
| 应用 5：AI monoculture | 作为 broader-impact 一段保留。 |
| 几何管线、V_eff、τ_sing | **从 P1 引入**（引用，不重新推导）。 |

### 2.3 P3 继承

| 原章节 | P3 处置 |
|---|---|
| Act IV.1（storyline.md）：曲率条件预测 | 核心。 |
| `main.tex` §V–VI：tokenization + AdaLN-Zero side-channel | 核心。 |
| E7、E8 改写成 "预测下游任务" | 核心。 |
| MARL / dragon-rider / 策略 | 可选——只有当多种子跨资产复现成功时才放进去。 |
| 几何管线、V_eff、τ_sing | **从 P1 引入**。 |
| BCF 选定的 K* | **从 P2 引入**（用来定模拟器的 `K`）。 |

---

## 3. 论文之间如何演化——依赖图

```
                 ┌──────────────────────────────────────────┐
                 │             原 GeomHerd 文档               │
                 │       （5 份输入文件，6 项贡献）            │
                 └──────────────────────────────────────────┘
                                     │
                ┌────────────────────┼────────────────────┐
                ▼                    ▼                    ▼
  ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐
  │  Paper 1 (P1)        │ │  Paper 2 (P2)        │ │  Paper 3 (P3)        │
  │  诊断工具             │ │  BCF 行为复杂度       │ │  曲率条件预测         │
  │  (NeurIPS 2026)      │ │  (NeurIPS 2027)      │ │  (workshop / 正会)   │
  └──────────────────────┘ └──────────────────────┘ └──────────────────────┘
                ▲                    ▲                    ▲
                │                    │                    │
                │                    │ 用 P1 的             │ 用 P1 的
                │                    │ {κ̄_OR、V_eff、       │ {κ̄_OR、V_eff、
                │                    │  τ_sing} 当作        │  τ_sing} 当作
                │                    │ fidelity 目标       │ side-channel 输入
                │                    │                    │
                │                    │                    │ 用 P2 的 K* 决定
                │                    │                    │ 模拟器的行为丰富度
                └────────────────────┴────────────────────┘
                  P1 的诊断输出，是 P2 / P3
                  共同需要的 *度量仪*。所以 P1 必须先出。
```

**用一句话写清楚的依赖：**

- **P1 → P2.** 没有可度量的目标，P2 没法定义 "fidelity"。P1 给出了三个：`κ̄_OR^(sim)`、`V_eff^(sim)`、`τ_sing^(sim)`。P2 那个 "CSAD–曲率 R² 在 K* 处最大" 的耦合主张，没有 P1 的桥命题就成立不了。
- **P1 → P3.** P3 的几何 side-channel `g_t = (κ̄_t, V_eff_t, κ_p_t)` 就是 P1 的三个诊断。P3 的 AdaLN-Zero 架构是 P1 输出的直接消费者。
- **P2 → P3.** P3 必须给模拟器选一个 `K`。没有 P2 它就是个超参；有 P2 它就是有原则的选择（K = K*）。

---

## 4. 投稿顺序与理由

| 投稿位 | 论文 | 理由 |
|---|---|---|
| **NeurIPS 2026（2026 年 5 月 deadline）** | P1 | 实证最强（`|d| > 2`、领先 ~20 步）、ML 框架最干净、不依赖另外两篇。是 anchor 论文。 |
| **ICML 2026 / NeurIPS 2027** | P2 | scaling-law 需要大量 ABM 算力（10 个 K × 100 trials × 6 指数）；不是 3 个月能做的事。值得在 P1 工具齐了之后再做。 |
| **Workshop 或正会** | P3 | 预测对照需要严谨的 baseline（Kronos / TimesFM / Chronos），还要把原稿里的 "Task M5" 多种子跨资产复现真做出来。 |

**为什么 P1 必须最先出，即便 P3 看起来最 "应用"：** 诊断工具是另外两篇 *用来度量的仪器*。先出 P3 等于在没有严格定义几何之前就声称 "几何对预测有用"，审稿人有理由质疑。先出 P2 等于在没有度量仪器的情况下争论 "fidelity 是什么"。诊断工具是另外两篇都藏不掉的依赖。

---

## 5. 三篇论文的品牌一致性

| | 复用资产 | 不变的部分 | 各自不同 |
|---|---|---|---|
| **标题模板** | "Diagnosing / Calibrating / Forecasting … on the Interaction Graph" | "interaction graph" 这个短语。 | 动词。 |
| **术语表** | κ̄_OR、V_eff、τ_sing、K、K* | 五个符号。 | P1 引入定义；P2 / P3 引用回 P1。 |
| **跨域实验** | Vicsek 模型 + 金融 ABM | 三篇都用同一族模拟器。 | P1 强调通用性；P2 强调校准；P3 不强调跨域。 |
| **共享教学图** | 一张 "interaction-graph 曲率" 教学图 | 同色板、同符号。 | P1 完整版；P2 一句话引；P3 supp 引入。 |
| **代码库** | `geom-herd/` monorepo | 同一套 Hydra config。 | 每篇打 tag（v1.0 / v2.0 / v3.0）。 |

---

## 6. 互相 cannibalize 的风险地图

多篇切分有个真实风险：第 N 篇评审看见第 N+1 篇 preprint，会觉得 N 是渐进。缓解：

| 配对 | 风险 | 缓解 |
|---|---|---|
| **P1 vs. P2** | 评审看到 BCF 故事可能想要把它合进 P1。 | P1 显式说 BCF 是 future work，并标 "P2 in preparation"；P1 的实证主张（D1–D6）不依赖 K = K*——在合理的 persona 配置下都成立。 |
| **P1 vs. P3** | 评审可能要求看预测结果。 | P1 讨论里有一段说 "downstream forecasting 是另一篇，因为需要严谨的 TSFM baseline 对照；本文不声称诊断能产生可交易信号"。这是诚实正确的。 |
| **P2 vs. P3** | 如果 P3 早于 P2 投，P3 必须任意选 K。 | 顺序投 P1 → P2 → P3，或 P2 / P3 投到不同会议同时投。 |
| **P1 vs. 已有曲率工作（Sandhu 2016、Masum 2026）** | "你这不就是另一张图上做曲率吗？" | P1 的区别点是：(i) *agent* 图（因果上游）；(ii) *pinch point* 特征（不只是均值）；(iii) *codebook collapse* 联系；(iv) *跨域通用性* 实验。Sandhu / Masum 都没有这四点。 |

---

## 7. 每篇论文的 "最小可发表" 版本

如果时间紧，每篇至少要包括：

**P1 最小：**
1. 在 agent 图上明确定义三种诊断；
2. D2 在 ≥30 seed 上 `|d| > 2` 加 bootstrap CI；
3. D5 多种子分布；
4. 与标准输出端度量的一致性核对（命题 1，仅 sketch）；
5. 一个跨域 demo（Vicsek 最小实验，预算 ≤ 1 GPU·小时）；
6. 诚实的 scope 声明。

**P2 最小：**
1. BCF 定义 + scaling law 猜想；
2. K ∈ {2, 4, 6, 8, 12, 16, 32} 上 ≥30 trial 的 F(K)；
3. K* + bootstrap CI；
4. top-3 维度重要性 ablation；
5. 引入 P1 的诊断作为 fidelity 目标。

**P3 最小：**
1. 描述曲率条件预测头；
2. 与两个强 baseline（Kronos + 仅价格 AR）在 ≥2 资产上对比；
3. 单资产 PoC 自我标记为 PoC（不声称 P&L）；
4. 引入 P1 的诊断；用 P2 的 K* 设模拟器。

---

## 8. 每篇论文的关键决策点

| | P1 | P2 | P3 |
|---|---|---|---|
| **悬而未决问题** | 增广 CCK 回归那张面板要不要保留？ | 指数饱和函数族对吗，还是 power-law？ | side-channel 用 agent 图还是 stock 图代理？ |
| **建议决策** | 移到 supp；正文用命题 1 panel (a)。 | 三个族都拟，BIC 最低的胜出；都报。 | 用 agent 图，附一段说 "stock-graph proxy 是真实市场的自然延伸"。 |
| **最早 go/no-go** | D5 multi-seed 跑完。τ_sing lead-time CI 不含 0 → go。 | K = 8 至少 30 seed 拟完。如果 F(K) 没有 kink → reframe 为 "monotone improvement"；仍可发，但作为不同 paper。 | 单资产 baseline 在 RankIC 上明显胜过 Kronos。否则 → workshop。 |

---

## 9. 配套文件

- `Original_GeomHerd_Pool.md` / `..._ZH.md` — 完整源池。
- `GeomHerd_Paper1_Doc.md` / `..._ZH.md` — P1 的长 backbone 文档。
- LaTeX 稿件 skeleton — P1 的 section-level outline 锁定后产出。

P2 / P3 的对应 Doc 和 skeleton 在 P1 投出后按同样模板产出。
