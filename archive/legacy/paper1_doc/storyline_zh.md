# GeomHerd

**命题摘要。** 金融市场中的羊群效应(herding)可表述为 *agent interaction graph 上的几何现象*;该几何结构在因果上生成下游工具(CSAD 回归、stock-correlation graph 上的 Ricci curvature、tokenized price models、cascade early-warning indicators)所观测到的派生模式。GeomHerd 框架的任务包括:界定 primitive(agent graph 上的 Ollivier–Ricci curvature)、阐明其与既有测度的关系、刻画复现该几何所需的 agent behavioral complexity、并将其转化为预测与交易信号。

**演化路径——与前工作的衔接。** GeomHerd 在前述六项工作上做系统衔接:Cividino O(n) ABM(2023)提供微观基础;`GraphRicciCurvature` 提供 ORC + Ricci flow 计算;Kronos(2025)提供 tokenization backbone;Sandhu(2016)作为 stock-graph 基线;Chen et al.(2013)用于 stylized-fact calibration;LPPLS / TDA 作为 EWS baseline。连接性贡献在于将 Ricci-flow 几何施加于 *agent graph*(而非 stock graph),并由 flow 提取几何特征(curvature 分布、neckpinch singularity 形成时间 τ_sing、effective vocabulary V_eff、intrinsic dimension d_int);相较单一标量统计量,其对系统状态具有更高分辨力。

**验证策略——双轨真实数据。** 以 ABM 仿真生成 ground-truth(可控 κ,已知相变位置),并在两条真实数据轨道上对照:(a)crypto perpetuals(BTC/ETH/SOL via Coinglass + Nansen + Binance,覆盖 LUNA 2022、FTX 2022);(b)US 股票市场(S&P 500 + NASDAQ-100,覆盖 2008 GFC、2010 Flash Crash、2020 COVID、2023 SVB contagion)。**ABM 与真实数据的 cross-check 构成可信度论证主干。**

**目标会议。** NeurIPS 2026 主会场。

**阅读指南。** 本文为单线论证结构。各步骤**就地**标注缺口类型:

- **[T] = thinking gap**(思考缺口)—— 须在编码前精确化的概念性主张。
- **[M] = math gap**(数学缺口)—— 须形式写出的推导、定理或 scaling 论证。
- **[C] = code/experiment gap**(代码/实验缺口)—— 须在仿真或真实数据上实现并运行。

缺口可为混合型(如 **[T+M]**、**[M+C]**);凡未纳入主线者收于文末附录,内容保留。

---

## 目录

- [Act I —— 难题:为什么现有工具看到 herding 时已经太晚](#act-i)
- [Act II —— 重新框架:把 herding 视作 agent interaction graph 上的几何](#act-ii)
  - [II.1 为什么是 agent graph 而不是 stock graph](#ii-1)
  - [II.2 为什么 Ollivier–Ricci curvature 是正确的 primitive](#ii-2)
  - [II.3 The CSAD bridge —— 几何到统计的桥梁](#ii-3)
  - [II.4 The vocabulary-collapse bridge —— 几何到信息论的桥梁](#ii-4)
  - [II.5 The Ricci-flow bridge —— 几何到时间的桥梁(early warning)](#ii-5)
- [Act III —— 微观基础:多少 behavioral complexity 才够?](#act-iii)
  - [III.1 Agent generative model](#iii-1)
  - [III.2 The Behavioral Complexity Frontier (BCF)](#iii-2)
  - [III.3 闭环:把 BCF 当作几何框架的 calibration 工具](#iii-3)
- [Act IV —— 落地:forecasting、warning、trading](#act-iv)
  - [IV.1 Curvature-conditioned forecasting](#iv-1)
  - [IV.2 多模态 early warning](#iv-2)
  - [IV.3 Curvature-aware MARL 与 herding-exploiting meta-strategy](#iv-3)
- [Act V —— 真实数据问题:从仿真 agent graph 到可观测市场](#act-v)
- [实现主干](#implementation-spine) —— 仓库、依赖、时间表、伪代码
- [实验套件,与主线对齐](#experiments)
- [风险登记表](#risks)
- [文献清单](#references)
- [附录 A —— 暂未嵌入主线的零散点](#appendix-a)
- [附录 B —— 数学卡片](#appendix-b)

---

<a name="act-i"></a>
## Act I —— 难题:为什么现有工具看到 herding 时已经太晚

驱动这项工作的核心实证事实,是 Cividino, Westphal & Sornette(Phys. Rev. Research, 2023)讲清楚的那个机制:**真正传染 contagion 的,不是 fundamentalists 的激进操作,而是他们谨慎的 rebalancing**。当 noise traders 涌入 asset A,fundamentalists 卖出 A、买入 B、C、D 来恢复目标权重。这种 rebalancing flow 把 noise traders 也吸引到 B、C、D —— cascade 就此诞生。临界 herding propensity κ_c 标记了从稳定市场到脆弱市场的相变点。仅这一个机制就足以重现文献中常见的大部分 stylized facts:fat-tailed returns(α ≈ 3)、volatility clustering、leverage effects、以及 sell-off 的非对称传染。

难题在于,**没有任何标准工具能看到 cascade 形成的过程**:

- **CSAD 类的回归**(Christie & Huang 1995;Chang, Cheng & Khorana 2000;Chiang & Zheng 2010)测量的是 *return realize 之后* 的 cross-sectional dispersion。Dang & Lin(JBF 2017)进一步指出,标准 quadratic 检验的 no-herding null 不是 γ₂ = 0 而是 γ₂ > 0,因此该检验对发现 herding 是带偏的。有用,但是 post-hoc。
- **Network-augmented CSAD**(Gong et al., Economic Modelling 2023)在 DCC-GARCH correlation network 上加了一个 Laplacian-energy scalar。更好,但仍然活在 returns 上;而那个 network 本身就是 herding 的产物——是 *correlation* network。
- **Stock correlation graph 上的 Ricci curvature**(Sandhu, Georgiou & Tannenbaum, *Science Advances* 2016;Samal et al., *Royal Soc. Open Sci.* 2021;Sánchez García & Gherghe 2024)在危机时确实出现 spike,但 Sánchez García & Gherghe 自己得出的结论是这个指标 *ex post*,不是 predictive 的。Sandhu et al. 把 spike 归因于"the well-known herding effect",但从未在形式上把 curvature 与任何 herding measure 连起来。
- **Neuro Ricci Flow**(Masum et al., *IEEE Access* 2026)—— 与本框架最直接可比的工作 —— 用 Neural ODE 学习 financial manifold(融合 returns 与 ESG momentum)上的 Ricci flow 动力学,通过 hyperbolic singularities 作 crash precursor,报告 100% recall。**[T]** 其局限在于缺少 *agent-based micro-foundation*:在 stock graph 上观察几何并推断 crash,难以解释几何变化的微观成因。框架命题为:agent graph 上的 herding 为因,stock-graph 几何为果;agent-graph 视角在时间上先于收益实现。
- **LPPLS**(Sornette 等;H-LPPLS arXiv:2510.10878 2025)和 **TDA bubble detectors**(Comm. Nonlinear Sci. 2024;Guritanu et al. 2025)能捕捉 super-exponential 价格加速,但它们是 model-fit-based 的,通常 flag bubble 偏晚。
- **LLM agent simulations**(Li et al. arXiv:2602.07023 2026;Hansen & Lee FEDS 2025-090;arXiv:2502.15800)走到了相反的失败模式:开箱即用的 LLM 太理性(rational decisions 占 61–97% vs. 人类 46–51%),herd 得太少(信息瀑布 0–9% vs. 人类约 20%)。它们没法在不显式注入 behavioral modification 的前提下,重现自己理论上要研究的 bubbles 和 crashes。

把这六种失败模式连起来的共同点是:**所有人要么看错了图,要么根本没在看图**。Return-correlation graph 是一个 emergent shadow。Agent interaction graph —— 谁在抄谁、谁与谁同处一个 herding cluster —— 才是因果对象。若在 agent interaction graph 上测量 curvature,可在收益实现之前观测 contagion 的形成过程。

**以上为 GeomHerd 框架核心命题的概括。**

---

<a name="act-ii"></a>
## Act II —— 重新框架:把 herding 视作 agent interaction graph 上的几何

<a name="ii-1"></a>
### II.1 为什么是 agent graph 而不是 stock graph

**[T]** 论文中可以这样干净地论证:把 data-generating process 建模成一个两层结构。Layer 1 是 agent graph G^A_t = (V^A, E^A_t, w^A_t),其中节点是 agents,edge weight 编码 *behavioral coupling* 的强度(imitation、co-trading、O(n) Hamiltonian 下的 opinion alignment)。Layer 2 是 stock graph G^S_t,由 sliding-window return-correlation matrix 得到。Layer 2 是 Layer 1 加上外生噪声后的一个确定性 functional:同一篮股票上的 herding cluster 会让那一篮的 returns 相关,从而在 G^S_t 中产生正向条目。

由于 Layer 2 是 Layer 1 的粗化投影,Layer 1 中存在的 curvature 信号到了 Layer 2 会(a)只有在价格冲击已经实现之后才出现,(b)被聚合稀释,(c)无法识别 *是哪一组 agents* 在驱动这件事。Agent graph 把这三件事都保留下来。

但 **这种 reframe 有两个代价** 必须诚实面对,因为审稿人一定会问:

1. **Agent graph 在真实市场中无法直接观测。** 该限制在 [Act V](#act-v) 讨论;在仿真层面,其为 ABM 输出的 ground-truth 对象。
2. **即便在仿真中,"agent graph"也不是唯一的。** 其为若干图的某种组合:(a)静态社交网络(Watts–Strogatz 初始化,co-trading 加权),(b)O(n) Hamiltonian 中 nearest-neighbour 求和 Σ_⟨i,j⟩ σ_i·σ_j 隐含的 imitation graph,(c)由近期 net order flow 重叠定义的 co-trading graph。**[T]** 论文须明确界定所用图定义及依据。默认构造为 *behaviorally weighted social graph*:时刻 t 的 w^A(i,j) 为 social-network support 上内积 alignment ⟨σ_i(τ), σ_j(τ)⟩ 于窗口 τ ≤ t 上的 EWMA。该构造使 graph 动态、平滑并继承 O(n) coupling 结构。

<a name="ii-2"></a>
### II.2 为什么 Ollivier–Ricci curvature 是正确的 primitive

给定一个 weighted graph 和 α-lazy random walk measure µ_x,边 (x, y) 的 Ollivier–Ricci(OR)curvature 定义为

$$\kappa_{OR}(x,y) = 1 - \frac{W_1(\mu_x, \mu_y)}{d(x,y)}$$

其中 W₁ 为 one-step neighbourhood distributions 之间的 Wasserstein-1 距离,d(x,y) 为(加权)最短路径距离。在该设定下,可作如下解读:

- **κ_OR(i,j) > 0**:agents i 和 j 处于一个紧密的 herding cluster 中 —— 它们的 one-hop neighbourhood 高度重叠。
- **κ_OR(i,j) < 0**:边 (i,j) 桥接两个 cluster;切掉它会把市场分成两个阵营。
- **κ_OR(i,j) ≈ 0 且 w(i,j) 异常大**:一个 *neckpinch candidate* —— 在两个本不相通的 community 之间承重的桥;对应不稳定 cascade-origin edge 的几何特征。

为什么 curvature 比其他选项好:

| Primitive | 看到什么 | 漏掉什么 |
|---|---|---|
| Degree, clustering coefficient | 局部连通性 | 不区分 cluster vs. bridge;无 metric 内容 |
| Spectral / Laplacian energy(LEL,Gong et al. 2023) | 整体网络 tightness | 单一 scalar;没有 edge-level 定位;没有 flow dynamics |
| Persistent homology / TDA | 拓扑 loops、tipping points | 粗;在 dynamic graph 上昂贵;没有 edge-level 信号 |
| **OR curvature** | **每条边上的 cluster vs. bridge;支持 flow dynamics;直接 bound metric distortion** | 比 Laplacian 贵(需要 Sinkhorn 近似 W₁) |
| Forman–Ricci | 同样的定性信息,O(\|E\|) | 表达力弱于 OR(Samal et al. 2021) |

**[T]** 论文须回应 multi-scale dynamical curvature(Gosztolai & Arnaudon, *Nature Comms* 2021)及 Samal et al. 2021 的 four-curvatures 比较。Samal et al. 指出在 stock graph 上 Forman 与传统 volatility/risk 相关性最高且计算代价更低。可辩护路径为:Forman 在 stock graph 上因聚合充分而往往足够;在 agent graph 上,OR 的 W₁ transport 用于区分"众人模仿 j"与"j 为 hub 但模仿模式分散"。实验设计为同时报告 OR 与 Forman —— OR 用于主分析,Forman 在大 N 下作快速近似。

**[M]** 拟单独写明的结果为 **monotonicity theorem**:在固定 support graph G^A 上的 O(n) noise-trader Hamiltonian 下,population-mean OR curvature κ̄_OR(G^A) 为 herding propensity κ 的单调不减函数,且在 κ = κ_c 处导数存在严格正的跳变。论证要点:κ < κ_c 时 alignment ⟨σ_i, σ_j⟩ 为 O(1/√N)(paramagnetic),加权邻域 µ_i, µ_j 在 N(i), N(j) 上接近均匀,W₁(µ_i, µ_j) ≈ d(i,j)。κ > κ_c 时自发对称性破缺(Cividino et al. 2023;Raseta et al. 2025)使 ⟨σ_i, σ_j⟩ → m_∞ > 0,邻域质量沿 magnetization 方向集中,W₁ 缩小,κ_OR 上升。κ_c 处跳变可由 Landau-potential V(φ) = a₂φ² + a₄φ⁴(a₂ ∝ T − T_c) 表述。该结果为将 curvature 解释为 "herding intensity" 提供形式支撑。

<a name="ii-3"></a>
### II.3 The CSAD bridge —— 几何到统计的桥梁

Cross-sectional absolute deviation(Chang–Cheng–Khorana)是 herding 统计学中的主力指标:

$$CSAD_t = \frac{1}{N}\sum_i |r_{i,t} - r_{m,t}|$$

标准检验把 CSAD_t 对 |R_m,t| 和 R²_m,t 作回归,寻找显著为负的二次项系数 γ₂。

**[M]** *推导草图(待正文补全)。* 在 ABM 下,给定 agent allocation vectors {σ_i},个体收益 r_{i,t} = Σ_k σ_{i,k}(t) · r_k(t) + ε_{i,t}。市场收益 r_{m,t} = (1/N) Σ_i r_{i,t}。代入得:

$$CSAD_t = \frac{1}{N}\sum_i \left| (\sigma_i - \bar\sigma)^\top r_t + (\epsilon_i - \bar\epsilon) \right|$$

在 mean-field 极限下,⟨(σ_i − σ̄)·(σ_j − σ̄)⟩ = 1 − m²,其中 m = ‖⟨σ̄⟩‖ 是 order parameter。由 II.2 的 monotonicity theorem,agent graph 在 mean-field 极限下的 OR curvature 是 f(m²) 的严格递增函数;在最简的两态近似中 κ̄_OR ≈ m²。代入,并集中在 σ-cross-section 主导噪声的高 volatility regime:

$$CSAD_t \approx \sigma_\epsilon \sqrt{1 - \kappa^{(\text{eff})}_{OR}(t)}$$

上式即 bridge 公式。**[M]** 尚需补全:(i)κ^{(eff)}_OR 的精确定义(在 dynamic agent graph 上的 population mean,以 trading volume 适当加权),(ii)适用范围 —— 该式对 n ≥ 2 的 O(n) opinion vector 成立,n=1 的 Ising 情形需要单独算,(iii)区域依赖:在 supercritical phase 公式开始失效,因为 m² 趋近 1,CSAD 在噪声水平 σ_ε 处见底。

**[C]** *配套实验。* 跑 ABM,κ ∈ [0.3, 3.0] 取 30 个值,每个 100 trials。在每个 (κ, trial) 上计算 CSAD_mean 和 κ̄_OR,拟合 CSAD = a(1 − κ̄_OR)^b + c,目标 R² > 0.8。然后跑增广回归

$$CSAD_t = \alpha + \gamma_1 |R_{m,t}| + \gamma_2 R_{m,t}^2 + \gamma_3 \bar\kappa_{OR}(t) + \varepsilon_t$$

在同一份数据上对比 Gong et al. 2023 的 Laplacian-energy specification;证明 γ₃ < 0 且显著性更高,并且相对 LEL specification 提供 incremental R²。Granger 检验 κ̄_OR 在 5–20 timestep 上 lead CSAD。

仅这一项贡献就足以闭合 Gap G2,本身就已经是可发表的工作。

<a name="ii-4"></a>
### II.4 The vocabulary-collapse bridge —— 几何到信息论的桥梁

II.3 的 bridge 依赖 agent graph。另需构造 *仅依赖价格数据* 亦可计算的 herding 特征,以覆盖审稿人或监管场景下不可观测 agent graph 的情形。路径:discrete tokenization。

沿着 Kronos(Shi et al., AAAI 2026;GitHub `shiyu-coder/Kronos`,14.7k★)和 TOTEM(TMLR 2024)的思路,把每根 K-line x_t = (o_t, h_t, l_t, c_t, v_t) 分层 token 化为 (c_t, f_t),其中 c_t 是 coarse code(类 regime),f_t 是 fine code(regime 内细节)。标准 VQ-VAE loss 加 straight-through estimator;另一种选择是 Kronos 的 Binary Spherical Quantization(BSQ),它给出大小为 2^L 的隐式 codebook,无需学习 codebook 参数。

定义 **effective vocabulary**

$$V_{\text{eff}}(\kappa) = \exp(H(p)) = \exp\left(-\sum_k p_k \log p_k\right)$$

其中 p 是某窗口下经验 token 分布。所有 token 均匀使用时 V_eff = K(codebook size);单个 token 主导时 V_eff = 1。

**[T+M]** *猜想。* 当 herding propensity κ 趋向 κ_c,V_eff(κ) 急剧下降 —— 概率质量重重集中于一小撮 "herding tokens"。直觉是:agents 同步时,大多数 i 有 σ_i ≈ σ̄,所以每步收益分布几乎退化(在 n-asset return 空间中只有少数主导方向),最优 codebook 把质量集中到覆盖那些方向的少数 code 上。从信息论看,熵 H(p_κ) 由实现的 return path 的熵给出上界,而后者通过 Pinsker / log-Sobolev 论证又被 alignment 引起的方差收缩限制 —— 也就是被 1 − m² ≈ 1 − κ̄_OR 限制。据此可预期 dV_eff/dκ 在 κ_c 处发散,与 mean-field 理论中 susceptibility 的发散方式一致。

这是一个 *猜想*,不是定理。要补的数学缺口:

1. **[M]** 用一个在 κ_c 处发散的、关于 m(等价地 κ̄_OR)的函数,给出 H(p) 的上界。
2. **[M]** 证明在 rate-distortion 最优 codebook 下(即大数据极限下训练完成的 Kronos codebook),该上界被达到。

**[C]** *配套实验。* 在每个 ABM regime 上训练一个 Kronos 风格的 hierarchical VQ-VAE,测量 V_eff(κ),拟合 power-law / kink 曲线,对比仅用 return-volatility V_ret 作为 herding proxy 的 baseline。Ablation:standard VQ-VAE vs. BSQ;有无 hierarchical (coarse, fine) split。

**即便解析证明尚未闭合,该方向仍具应用价值:** 存在可经验测量、单资产、model-free 的 herding 指标且无须 agent graph;监管机构可在不部署 ABM 的条件下于 S&P 500 等数据上计算。

<a name="ii-5"></a>
### II.5 The Ricci-flow bridge —— 几何到时间的桥梁(early warning)

加权图上的离散(Ollivier-)Ricci flow 是

$$w^{(s+1)}(x,y) = w^{(s)}(x,y) \cdot (1 - \varepsilon \cdot \kappa_{OR}^{(s)}(x,y))$$

正曲率边(intra-cluster)收缩;负曲率边(cluster 间的桥)拉伸;曲率为零但权重异常大的边为 *neckpinch candidate*。迭代 flow 使其在数值上奇异化。**[T]** Bai, Lin & Lu(Amer. J. Math 2024)证明了加权图上 *normalized continuous-time* OR flow 的存在唯一性;此处 agent graph 另随底层 ABM 演化。作法是在 *snapshot* G^A_t 上运行 flow,以识别临近的 neckpinch。flow 无须全局收敛 —— 仅需相对于底层市场动力学更快地显现近奇异结构。

定义 **singularity timing**

$$\tau_{\text{sing}}(t) = \inf\{ s > 0 : \exists (x,y) \text{ with } |\kappa_{OR}^{(s)}(x,y)| < \varepsilon_{\text{neck}} \text{ and } w^{(s)}(x,y) > \mu_w + 2\sigma_w \}$$

解读:在当前 snapshot G^A_t 上,需要多少 flow iteration 才能浮现一个 neckpinch?短的 τ_sing 意味着 agent graph 即将在两个紧密耦合的 cluster 之间裂开 —— 也就是即将出现 cascade。

**[T]** 在发表前需要谨慎想清楚的两个问题:

1. 阈值 ε_neck 与 heavy-edge 条件 w > μ_w + 2σ_w 是耦合的、非平稳的,因为 flow 把每条边的权重都在缩。宜将其定义于 *flow-normalized* 量上,例如相对于 iteration s 处的边权分布,而非 snapshot 时刻的分布。**[M]** 一种形式化作法:将绝对阈值替换为各 flow step 上 (κ, w) 分布的 z-score。
2. τ_sing 对离散步长 ε 敏感。扫描 ε ∈ {0.01, 0.05, 0.1, 0.2};报告 sensitivity。

**[M]** 一个更有野心的目标结论:**用 flow iteration 中的 τ_sing 给出 cascade 到来时间(以真实市场 timestep 计)的 bound**。Flow 步长 ε 对应某个 effective temperature decrement;ABM 的 Metropolis dynamics 对应一个并行的"实际"温度漂移。一阶匹配论证应给出

$$T_{\text{cascade}} - t \sim C(\varepsilon, \beta, N) \cdot \tau_{\text{sing}}(t)$$

其中 C 为常数。上式可视作对操作层面 "5–50 trading day lead time" 经验表述的解析对应;启发式版本亦具论证价值。

**[C]** 真实世界 early-warning benchmark:在 S&P 500(1998–2025)上把 τ_sing 和 LPPLS(Boulder-Investment-Technologies/lppls)、TDA persistence(Guritanu et al. 2025)、VIX、CSAD 一起跑,目标事件:dot-com(2000)、GFC(2008)、flash crash(2010)、COVID(2020)、SVB contagion(2023)。测量在 10/20/50 步前瞻下 cascade 预测的 AUC。同时复现 Sandhu et al. 2016 stock-graph curvature spike —— 并展示 agent graph(或 Act V 中的可观测代理)在时间上 lead 它。

---

<a name="act-iii"></a>
## Act III —— 微观基础:多少 behavioral complexity 才够?

Act II 给出 primitive(agent graph 上的 κ_OR)与三条下游 bridge(CSAD、V_eff、τ_sing);均在 ABM 假设下推导。故 ABM 须在表达能力与过拟合风险之间取得平衡:足够丰富以生成实证可比的 herding,且不致过度参数化。Behavioral Complexity Frontier 用于刻画该权衡。

<a name="iii-1"></a>
### III.1 Agent generative model

本文将三条文献线合成单一模型:

- **Chen, Zheng & Tan(PLOS ONE 2013)** —— 非对称的 trading 与 herding intensity(P_trade^bull ≠ P_trade^bear;D^bull ≠ D^bear)。在 S&P 500、Nikkei、FTSE、DAX、Hang Seng、Shanghai 上 calibrate。重现 leverage 与 anti-leverage effects。多层扩展(Sci. Reports 2015)叠加 stock/sector/market herding 三层。
- **Cividino, Westphal & Sornette(Phys. Rev. Research 2023)** —— Noise traders 的 O(n) vector Hamiltonian,与执行 portfolio rebalancing 的 fundamentalists 耦合。κ_c 处的相变,mean-field κ_c = n/(βN)。
- **Li et al.(arXiv:2602.07023, 2026)** —— LLM agents 携带 persona 编码的 behavioral traits(loss aversion、herding、wealth differentiation、price misalignment)。Behavioral consistency 部分一致。

合并后的模型有四类 agent —— fundamentalists(CARA、rebalancing)、noise traders(O(n) Metropolis 加非对称交易)、opportunistic herders(Li et al. 风格的 style-switching)、market makers(库存型) —— 以及一个 dynamic weighted social graph,Watts–Strogatz 初始化、co-trading 加权。完整方程组在[附录 B](#appendix-b);操作上重要的事实是:每个 agent 携带一个 **persona vector** p_i ∈ ℝ^K,编码 K 个 behavioral dimensions。K 是旋钮。

<a name="iii-2"></a>
### III.2 The Behavioral Complexity Frontier (BCF)

**[T]** *把它框定为一条 scaling law。* Neural scaling laws(Kaplan et al. 2020)用一条定量 tradeoff 曲线取代了"越大越好",彻底改变了 LLM 设计的范式。Behavioral simulation 面临反向版本的同一问题:整个领域在 zero-intelligence agents(过简,无法重现 stylized facts)和 unbounded LLM personas(过丰富,行为变得不一致 —— 见 Mehta arXiv:2602.11619 2026)之间摇摆。一条 behavioral complexity 的 scaling law 给整个领域一个有原则的答案。

定义 **fidelity**

$$F(K) = 1 - d(S_K, S_{\text{empirical}})$$

其中 K 是 persona vector 的 behavioral dimension 数,S_K 是在 complexity K 下仿真生成的 stylized-fact 向量(fat-tail exponent α、Hurst exponent H、volatility-clustering ACF、leverage correlation L(τ)、CSAD 系数 γ₂、cascade frequency、bubble amplitude),S_empirical 是基准指数篮子上对应的实证向量。距离 d 取归一化欧氏距离(分布性事实上用 Wasserstein)。F 越大越好;F = 1 是完美重现。

**[M]** *Scaling-law 猜想。*

$$F(K) = F_{\max}\left(1 - e^{-\lambda K}\right) + \varepsilon(K)$$

其中 ε(K) 关于 K 递增(过度参数化的 persona 产生 inconsistency 噪声)。最优 complexity 为

$$K^* = \arg\max_K [F(K) - c \cdot K]$$

c 是计算成本参数。指数饱和形式的论证:每新增一个 behavioral dimension 解释 stylized-fact 残差未解释方差的固定比例 λ —— 一个 PCA 与 decision tree 都熟悉的 sequential information gain 论证。噪声项 ε(K) 服从另一个机制(过度参数化 → agent 决策更不一致 → 仿真 stylized facts 更嘈杂),在 per-dimension 噪声常数的假设下,大致随 K 线性增长。

这个函数形式是 *设定的*,不是从第一性原理推出来的。审稿人会追问:"为什么是 exponential saturation 而不是 power-law?" **[T]** 须给出形式选择的理由(或明确将其表述为刻画"边际收益递减"的最简两参数族),并报告经验拟合及备选函数族。

**Behavioral dimensions catalog** 把候选维度组织为五个 tier:

1. **Tier 1(K=2–4)** —— risk aversion(CARA γ_i)、herding propensity κ_i、loss aversion λ_loss、fundamental vs. technical style。
2. **Tier 2(K=5–8)** —— disposition effect、overconfidence、anchoring、recency bias。
3. **Tier 3(K=9–16)** —— zero-sum mindset z_i(Andrews-Fearon & Gotz 2024;Davidai & Tepper 2023)、wealth differentiation sensitivity、social status seeking、narrative sensitivity、regret aversion。
4. **Tier 4(K=17–32)** —— ambiguity aversion、mental accounting、attention bias、mood effects、confirmation bias。
5. **Tier 5(K=33–128)** —— 完整 bias 百科:endowment effect、status quo、home bias、familiarity、representativeness、availability、framing、sunk cost、gambler's fallacy、money illusion 等等。

**[C]** *BCF 实验。* 扫描 K ∈ {2, 4, 6, 8, 12, 16, 24, 32, 64, 128}。每个 K 跑 100 个 ABM trials(N=500, n=4, T=5000)。LLM 化的 agent 用结构化 prompt 注入 persona;classical agent 用 utility-function 修改和决策规则修饰来注入。在六大基准指数(S&P 500, Nikkei, FTSE, DAX, Hang Seng, Shanghai —— 沿用 Chen et al. 2013 calibration set)上测量 S_K。拟合 F(K),用 bootstrap 给出 K* 的 CI。Ablation:在 K > K* 时,逐项 drop 各维度,识别影响最大/最小者。

预期 K* ≈ 6–12。如果是这个数,信息就是 targeted behavioral engineering 击败极简和极繁两端。如果 K* 高于此(例如 20–30),信息就是:标准 ABM 系统性地过简,而 LLM-agent 文献推动更丰富 persona 的方向是对的。任一结果都可发表;这是个好实验。

<a name="iii-3"></a>
### III.3 闭环:把 BCF 当作几何框架的 calibration 工具

原稿把 BCF 列为独立贡献。更可取的叙述为:**BCF 用于选定 ABM 生成 agent graph 时的行为维度数 K,Act II 的 curvature primitive 定义于上述 graph**。BCF 因而成为框架其余部分的 *calibration 工具*,而非独立叙事支线。

闭环包含三条具体的耦合主张:

1. **[C]** 当 K 升向 K*,仿真 curvature 分布 κ̄_OR^{(sim)}(t)、V_eff^{(sim)}(t)、τ_sing^{(sim)}(t) 收敛于在基准数据上的实证对应物。超过 K* 后又开始偏离,因为过度参数化的 persona 注入噪声。
2. **[C]** CSAD-curvature 的 R²(II.3)在 K* 附近最大化。这是一个可证伪的预测:bridge 在恰到好处的 behavioral richness 处最紧。
3. **[T]** *AI monoculture risk 的概念延伸。* 若真实市场对应某实证 K_emp,则 K_LLM ≪ K_emp(Hansen & Lee 的证据指向此类情形)的 LLM trading agent 群体在常态下可能 *under-herd*,而在压力 regime 下出现异于实盘的同步失效模式。BCF 为该对比提供可量化表述,并与 FSB 2024 / IMF 2024-25 的 monoculture 关切衔接。

---

<a name="act-iv"></a>
## Act IV —— 落地:forecasting、warning、trading

至此框架具备 primitive(curvature)、三条 bridge(CSAD、V_eff、τ_sing)及经 BCF 标定的微观基础。以下为三种部署方式。

<a name="iv-1"></a>
### IV.1 Curvature-conditioned forecasting

**架构。** Decoder-only Transformer(6 层、8 头、d_model = 256,context length 512 ≈ 170 timesteps × 每步 3 token),作用于联合 token 序列

$$T = (c_1, f_1, a_1, c_2, f_2, a_2, \dots)$$

其中 c_t 是 coarse price token,f_t 是 fine price token,a_t 是 agent-action-summary token。每一步的 embedding 加入 geometry side-channel:

$$\text{embed}_t = E[\text{token}_t] + PE(t) + \text{Linear}_{\text{geo}}(g_t), \quad g_t = (\bar\kappa_t, \text{Var}_\kappa(t), C(t), d_{\text{int}}(t), \tau_{\text{sing}}(t))$$

自回归分解,coarse、fine、action 三个 head 分开。Cross-entropy loss。

**[C]** *为什么应当跑赢 baseline。* Baseline:(a)Kronos(仅 price token,fine-tune),(b)有 price+action token 但无几何,(c)returns 上的 GARCH,(d)returns 上的 LSTM。改善机制是 regime-awareness:知道 κ̄_t 与 τ_sing_t 让模型把 return 分布条件化于"距相变还有多远",这是标准模型看不到的。

**[C]** *Counterfactual generation。* 几何通道为显式输入时,可在反事实 κ̄ 等设定下采样路径(例如 "κ̄ 翻倍时后续 50 步的分布")。GARCH、LSTM、原版 Kronos 不含该接口。所得样本可用于 IV.3 meta-strategy 的压力情景构造。

**与 GNRF 和 PINN 的关系。** **[T]** 原稿的一个含混点是三个 forecasting 模块(Transformer、GNRF、PINN)被并列提出而无清晰关系。澄清如下:

- **Transformer** 为 *主 forecaster*,作用于 price + action token 并以 geometry 条件化;用作对标 TSFM baseline(Kronos、TimesFM、Chronos)的主模型。
- **GNRF**(Graph Neural Ricci Flow,Chen et al. ICLR 2025;PIORF,Yu et al. ICLR 2025 GitHub `yuyudeep/piorf`)是 *互补* 的、作用于 agent graph 上的 node-level predictor,预测每个 agent 的下一步动作和 graph-level regime。它的输出喂入 action-token tokenizer,供 Transformer 使用;它本身也独立有用,用于研究 *是哪些 agents* 在下一步移动。GNRF 是 Transformer 在 agent-graph 端的对应物。
- **PINN**(基于 DeepXDE)解决 *逆问题*:给定可观测的价格轨迹,在 mean-field Fokker–Planck 层面推断潜在的 herding propensity κ。这正是让框架在没有可直接观测的 agent graph 时仍能用于真实数据的关键(见 Act V)。

所以:Transformer 是主力 forecaster,GNRF 提供更丰富的 agent-level 信号去喂它,PINN 弥合到真实数据的距离。

<a name="iv-2"></a>
### IV.2 多模态 early warning

Early warning 系统是一个三元组:

- **τ_sing** 趋势(Ricci-flow neckpinch timing,II.5)
- **V_eff** 下降率(vocabulary collapse,II.4)
- **dκ̄/dt** 持续为正(curvature concentration,II.2)

合成单一 fragility score F_t = w_1 · g_1(τ_sing) + w_2 · g_2(V_eff) + w_3 · g_3(dκ̄/dt),其中 g_i 是单调 gauge 函数。**[C]** Calibration:权重通过对历史 cascade 事件作 logistic regression 学得;或者,更有趣地,用一个小型 Transformer head 直接对 geometry 特征输出 fragility score —— 让整个框架端到端可微。

Benchmark 对照 VIX、单独 CSAD、LPPLS、TDA-based 信号。目标事件与指标见 [Experiments § E3](#experiments)。

<a name="iv-3"></a>
### IV.3 Curvature-aware MARL 与 herding-exploiting meta-strategy

**为何采用 MARL。** 标准 ABM 提供 noise-trader 启发式。若要得到 *利用 herding geometry 的 trading agent*,可将一 RL agent 置入 ABM 参与者集合并训练策略。Reward shaping 采用 ZSM 框架:

$$R_i(t) = r_{\text{portfolio},i}(t) - z_i \cdot \max(0, \bar r_{\text{others}}(t) - r_{\text{portfolio},i}(t)) + \lambda_{\text{curv}} \cdot \mathbb{1}[\kappa_{OR}^{\text{local}}(i,t) > \kappa_{\text{warn}} \wedge \text{exited\_position}]$$

第一项是 raw return。第二项是 ZSM penalty(Andrews-Fearon & Gotz 2024;Davidai & Tepper 2023;Hughes et al. NeurIPS 2018)。第三项是 *curvature-awareness bonus* —— 在邻域刚刚变正曲率时主动退出仓位的小奖励。PPO,centralized critic + decentralized actors。Observation:(自身 portfolio、prices、σ_i、κ_OR^local、degree、C)。Action:{strong_sell, sell, hold, buy, strong_buy}。

**[C]** *决定性的 ablation。* 两个策略:
- **A** —— observation 不含 (κ_OR^local, C, τ_sing)。同 reward、同架构训练。
- **B** —— 完整 observation 加 curvature side-channel。

在相同 ABM 轨迹上训练,在 held-out 轨迹上、分别在 {subcritical, near-critical, supercritical} regime 下评估。指标:Sharpe、max drawdown、cascade-participation rate(被 cascade 卷入的比例)、portfolio turnover。假设:B 在 near-critical 与 supercritical regime 下显著优于 A;在 subcritical regime 下二者大致相当(无 herding 可探时,curvature 不携带信息)。

**Meta-strategy。** 一个更高层 wrapper,使用 curvature 分类器与训练好的策略实施一个**带几何信号的 "dragon-rider" 策略**(Westphal & Sornette 2020):

1. 用 curvature 分类检测 regime(subcritical / approaching-critical / supercritical)。
2. Subcritical 下:回退到标准 mean-reversion / factor 策略。
3. Approaching-critical(τ_sing 下降)下:用 Ricci-flow surgery 找最大 herding cluster;沿其方向(骑泡沫);设退出触发 τ_sing < τ_threshold 或 V_eff < V_threshold。
4. Cascade onset:平掉所有与 herding 相关的仓位;做多 volatility。
5. Cascade 后:在被 oversold 的资产上建反向仓。

**[C]** *Live 验证计划。*(i)在 ABM 生成的数据上跨三 regime 做 backtest。(ii)在真实 S&P 500(2000–2025)上 backtest,几何 pipeline 使用 Act V 中的可观测代理。(iii)通过 Interactive Brokers API 在美股做 6 个月的 paper trading。追踪:annualized return、Sharpe、max drawdown、cascade-avoidance rate。

**[T]** *正文应明示的范围:* (i)–(ii) 为全信息下的研究性回测;(iii) 为禁用实盘的 forward test,符合学术论文常见披露标准。正文不宣称 live profitability;论证重点为相对同等 curvature-blind 策略的 cascade 暴露差异。

---

<a name="act-v"></a>
## Act V —— 真实数据问题:从仿真 agent graph 到可观测市场

该部分在原稿中展开不足,亦为审稿高风险点。框架核心对象 —— agent interaction graph —— 在真实市场中不可直接观测,须给出可操作的替代方案。

**[T]** *三种可观测代理,按质量与可得性排序。*

1. **13F filings(美国机构持仓)。** 季度快照,所有 >$100M 机构持仓。把基金作节点、组合向量的余弦相似度(共持比例)作 edge weight,构造 agent graph。时间分辨率粗,但覆盖率极高。Xupeng Chen(arXiv:2604.03272 2026)基于 99.5M 条 13F 持仓数据验证了 algorithmic-herding 的 18–54% tail-loss 放大;该数据集可作为对照引用。
2. **Order-book / co-trading proxies(高频)。** 用短窗口内 net order flow 的 lead-lag co-direction 加权。需要 TAQ 或 Lobster 数据;时间分辨率细;agent 是 broker/strategy,不是投资人。
3. **Social trading platform graphs。** eToro 等直接公开 copy-trading 边。Heimer & Simon(SSRN 2022);Pelster & Hofmann(JBF 2018)。规模较小、人群特定,但 agent graph 是 *字面可观测* 的。

**[C]** *真实数据验证 pipeline。*

- *Step 1 —— Sandhu 复现。* 在 S&P 500 stock-correlation graph 上(1998–2025)算 OR curvature。复现 2000 / 2008 / 2010 / 2020 / 2023 处的 spike 模式。
- *Step 2 —— 13F 衍生 agent graph。* 构建季度基金共持图。算 κ̄_OR(t)。检验在同一组事件附近,它是否 lead stock-graph curvature 1–4 个季度。
- *Step 3 —— 真实数据上的增广 CSAD。* 跑 CSAD_t = α + γ_1|R_m| + γ_2 R²_m + γ_3 κ̄_OR(t) + ε_t,对照 Gong et al. 2023 的 LEL specification。证明 γ_3 < 0 且更显著,相对 LEL 提供 incremental R²。
- *Step 4 —— 仅价格数据上的 Kronos V_eff。* 在 S&P 500 / NASDAQ 日频上跑 Kronos tokenizer;在滚动窗口上算 V_eff;在五次危机事件上展示其下降。这是无需 agent graph 也无需专有数据的 regulator-friendly 版本。
- *Step 5 —— PINN 逆问题。* 用 IV.1 的 DeepXDE PINN,经 Fokker–Planck 逆问题由可观测价格推断 κ(t)。得到 agent-graph-free 的 herding propensity 估计,并与 13F-derived κ̄_OR 对照。

**[T]** *论文须明确陈述的实现范围。* 完整 GeomHerd 几何 —— agent graph curvature、agent graph 上的 Ricci flow、cascade-origin neckpinch surgery —— 仅在仿真中完整实现。真实数据侧为 *部分* 实现:13F 提供粗粒度 curvature,V_eff 提供 model-free 指标,PINN 提供 mean-field 下的 κ 推断。可检验命题为:仿真 agent-graph curvature、13F curvature、V_eff、PINN κ 四者在已知历史事件上沿可比尺度、同向变动(cross-modality coherence)。

---

<a name="implementation-spine"></a>
## 实现主干

### 仓库结构

```
geom-herd/
├── README.md
├── requirements.txt
├── configs/                     # Hydra configs
│   ├── base.yaml
│   ├── abm/                     # 各 regime 的 ABM 参数、persona 定义
│   ├── geometry/                # OR / Forman、flow ε、surgery 阈值
│   ├── tokenizer/               # VQ-VAE vs. BSQ、codebook size、hierarchy
│   ├── neural/                  # Transformer / GNRF / PINN
│   ├── bcf/                     # K-sweep 计划
│   └── experiments/             # 各实验覆盖项
├── geom_herd/
│   ├── abm/
│   │   ├── engine.py            # JAX-vectorized 主循环
│   │   ├── agents/
│   │   │   ├── fundamentalist.py
│   │   │   ├── noise_trader.py  # O(n) Metropolis + 非对称交易
│   │   │   ├── opportunist.py
│   │   │   ├── market_maker.py
│   │   │   └── persona.py       # K 维 persona vector
│   │   ├── market.py
│   │   ├── graph.py             # Watts-Strogatz 初始化、EWMA 边更新
│   │   └── calibration.py       # 6-index calibration
│   ├── geometry/
│   │   ├── curvature.py         # OR(via GraphRicciCurvature)+ Forman
│   │   ├── ricci_flow.py        # 离散 flow + neckpinch surgery + τ_sing
│   │   ├── dimension.py         # MLE intrinsic dimension(Facco et al. 2017)
│   │   ├── csad_bridge.py       # Bridge regression + Granger 检验
│   │   └── metrics.py           # 整体 fragility 指标
│   ├── tokenizer/
│   │   ├── hierarchical_vq.py
│   │   ├── action_tokenizer.py
│   │   ├── joint_sequence.py
│   │   └── vocab_collapse.py    # V_eff 计算
│   ├── neural/
│   │   ├── transformer.py       # Curvature-conditioned predictor
│   │   ├── gnrf.py              # Graph Neural Ricci Flow
│   │   ├── pinn.py              # Fokker-Planck(DeepXDE),前向 + 逆向
│   │   └── marl.py              # Curvature-aware PPO(Stable-Baselines3)
│   ├── strategy/
│   │   ├── meta_strategy.py     # 几何信号驱动的 dragon-rider
│   │   ├── early_warning.py     # τ_sing + V_eff + dκ̄/dt fragility score
│   │   └── live_trading.py      # Interactive Brokers paper-trading 包装
│   ├── bcf/
│   │   ├── complexity_sweep.py
│   │   ├── fidelity_metrics.py  # Stylized-fact 比较
│   │   └── scaling_law.py       # F(K) 拟合
│   └── utils/
│       ├── data.py
│       ├── visualization.py
│       └── evaluation.py
├── experiments/
│   ├── E1_phase_transition.py
│   ├── E2_csad_curvature_bridge.py
│   ├── E3_early_warning.py
│   ├── E4_forecasting.py
│   ├── E5_bcf_frontier.py
│   ├── E6_marl_ablation.py
│   ├── E7_real_data.py
│   ├── E8_vocab_collapse.py
│   ├── E9_meta_strategy.py
│   └── E10_singularity_timing.py
├── notebooks/
├── scripts/
└── tests/
```

### 依赖

Core:`numpy>=1.24`、`scipy>=1.11`、`jax[cuda]>=0.4.20`、`networkx>=3.0`。
Geometry:`GraphRicciCurvature>=0.5.3`、`scikit-learn>=1.3`。
Neural:`torch>=2.1`、`vector-quantize-pytorch>=1.14`、`torchdiffeq>=0.2.3`、`transformers>=4.35`、`deepxde>=1.10`。
RL:`stable-baselines3>=2.2`、`gymnasium>=0.29`。
Financial:`qlib`(Kronos fine-tune)、`lppls`。
Infra:`hydra-core>=1.3`、`wandb>=0.16`、`pandas>=2.0`、`matplotlib>=3.8`。

### 关键外部仓库

| 组件 | 仓库 | 用途 |
|---|---|---|
| ORC + Ricci flow | `saibalmars/GraphRicciCurvature` | 核心 curvature pipeline |
| K-line tokenizer | `shiyu-coder/Kronos`(14.7k★) | Tokenizer 主干 + baseline |
| VQ-VAE | `lucidrains/vector-quantize-pytorch`(3.2k★) | 自定义 tokenizer |
| Curvature GNN | `yuyudeep/piorf` | 基于 curvature 的 graph rewiring |
| PINN | `lululxvi/deepxde`(4k★) | Fokker–Planck PDE 前向 + 逆向 |
| LPPLS | `Boulder-Investment-Technologies/lppls` | Bubble baseline |
| Multi-agent LLM | `TauricResearch/TradingAgents`(8.7k★) | LLM agent baseline |
| Financial networks | `asamallab/StockMarkNetIndicator` | Stock graph 上的 MST + Forman–Ricci |

### 时间表(NeurIPS 投稿前 10 周,投稿后部署 paper-trading)

| 周 | 阶段 | 交付物 |
|---|---|---|
| 1–3 | ABM engine + 6-index calibration | 重现 stylized facts(Chen et al. 2013 基准)的 ABM |
| 2–4 | 几何 pipeline | Agent graph 上的 OR + Forman curvature、Ricci flow、surgery、τ_sing |
| 3–4 | CSAD bridge | E2 —— 经验验证 CSAD ≈ σ_ε √(1 − κ̄_OR) |
| 3–5 | Tokenizer + V_eff | Hierarchical VQ + BSQ;vocab-collapse 测量 |
| 4–6 | BCF sweep | E5 —— F(K) 曲线、带 bootstrap CI 的 K* |
| 4–7 | Neural backbone | Transformer + GNRF + PINN 训练完成 |
| 5–7 | MARL | Curvature-aware 策略;A vs. B ablation |
| 5–8 | 全实验套件 | 全部 10 个实验加 ablation |
| 7–9 | 真实数据 pipeline | E7 —— Sandhu 复现、13F curvature、增广 CSAD |
| 8–10 | 论文写作 | Camera-ready 稿件 |
| 10+ | Live trading | Paper-trading 部署(投稿后) |

### 六个核心算法的伪代码

```
Algorithm 1 — ABM Simulation Engine
Input: N, n, T, κ, β, persona vectors {p_i}_{i=1..N}
Output: P[T,n], A[T,N,n], G[T]
1. INIT P[0] ← F (fundamental); G[0] ← Watts-Strogatz; assign personas
2. for t = 1..T:
    a. compute market state (returns, regime indicator)
    b. fundamentalists: CARA-utility decisions + portfolio rebalancing
    c. noise traders: O(n) Metropolis + asymmetric trading (P_trade^bull/bear)
    d. market clearing → P[t]
    e. update edge weights: w(i,j) ← (1−η) w(i,j) + η ⟨σ_i,σ_j⟩
    f. record A[t], G[t]
3. return P, A, G

Algorithm 2 — Geometric Measurement
Input: snapshot G_t
Output: κ̄, Var_κ, C, d_int, τ_sing
1. for each edge e in E(G_t): compute κ_OR(e) via Sinkhorn-W₁
2. run discrete Ricci flow with surgery (S iterations)
3. surgery cut set E_surgery → connected-component count C
4. κ̄, Var_κ from the snapshot; d_int from MLE on price-state cloud
5. τ_sing = first iteration s with neckpinch (z-score-thresholded κ ≈ 0, w heavy)
6. return all metrics

Algorithm 3 — CSAD-Curvature Bridge Validation
Input: sweep of ABM runs over κ
Output: bridge fit + Granger lead-lag
1. for each κ in sweep, for each trial: compute (κ̄_OR, CSAD)
2. fit CSAD = a(1 − κ̄_OR)^b + c — target R² > 0.8
3. Granger-test κ̄_OR → CSAD at lags 1,5,10,20

Algorithm 4 — Behavioral Complexity Frontier
Input: K ∈ {2,4,...,128}
Output: F(K), K*, ablation rankings
1. for each K:
    configure K behavioral dimensions in personas
    run 100 ABM trials → measure stylized facts S_K
    F(K) = 1 − d(S_K, S_empirical)
2. fit F(K) = F_max(1 − exp(−λK)) + ε(K) — also fit alternative families
3. K* = argmax_K [F(K) − c·K]
4. for K > K*, drop each dimension → measure fidelity drop

Algorithm 5 — Curvature-Conditioned Transformer Training
Input: token sequences {(c_t, f_t, a_t)}, geometry features {g_t}
Output: trained autoregressive model
1. embed_t = E[token_t] + PE(t) + Linear_geo(g_t)
2. causal Transformer forward pass
3. cross-entropy loss with separate heads (coarse, fine, action)
4. backprop, AdamW

Algorithm 6 — Curvature-Aware MARL
1. init PPO actor π(a|o_i), centralized critic V(s_global)
2. for each episode, t = 1..T:
    o_i = (P, portfolio_i, σ_i, κ_local, degree, C)
    a_i ~ π(·|o_i)
    step ABM, recompute geometry
    R_i = r_portfolio − z_i·max(0, r̄ − r_i) + λ_curv·exit_bonus
    PPO update with GAE
3. evaluate ablation A (no curvature in obs) vs. B (full)
```

---

<a name="experiments"></a>
## 实验套件,与主线对齐

| # | 目标 | 服务的 Act | 缺口类型 |
|---|---|---|---|
| **E1** Phase-transition characterization | 显示所有可观测量(κ̄、Var_κ、V_eff、d_int、C、cascade freq、γ₂)在 κ_c 处拐点 | II.2、II.4 | **[C]** |
| **E2** CSAD–curvature bridge | 验证 CSAD ≈ σ_ε √(1 − κ̄_OR),R² > 0.8;Granger lead 5–20 步;胜过 Gong et al. 2023 LEL | II.3 | **[M+C]** |
| **E3** Early-warning benchmark | 在 10/20/50 步前瞻下,cascade 预测 AUC 对照(Sandhu stock-graph、LPPLS、VIX、CSAD) | II.5、IV.2 | **[C]** |
| **E4** Forecasting | Curvature-conditioned Transformer 在 RankIC、MAE、方向准确率上击败(Kronos、price+action 无几何、GARCH、LSTM) | IV.1 | **[C]** |
| **E5** Behavioral Complexity Frontier | F(K) 曲线、K*、维度删除 ablation | III.2、III.3 | **[T+C]** |
| **E6** MARL ablation | Curvature-aware(B)在 near-critical / supercritical regime 下优于 curvature-blind(A) | IV.3 | **[C]** |
| **E7** Real-data validation | Sandhu 复现;13F-graph 在时间上 lead stock-graph;增广 CSAD 击败 LEL;V_eff 在五次危机时下降;PINN 推断 κ 与之吻合 | Act V | **[C]** |
| **E8** Vocabulary collapse | V_eff(κ) 曲线,在 κ_c 处急剧下降 | II.4 | **[M+C]** |
| **E9** Meta-strategy | ABM 上、S&P 500 backtest 上、6 个月 paper-trade 上的 Sharpe / max-DD / cascade avoidance | IV.3 | **[C]** |
| **E10** Singularity timing | 不同 τ_sing 阈值下 cascade 预测的 precision/recall | II.5 | **[M+C]** |

各实验对应具体贡献;缺口类型标明运行前须就绪的论证或实现前置条件。

---

<a name="risks"></a>
## 风险登记表

| 风险 | 严重程度 | 缓解 |
|---|---|---|
| Masum et al.(2026)Neuro Ricci Flow 过于接近 | 中 | 差异化点:本文含 ABM 微观基础;强调 agent graph 相对 stock graph;纳入 tokenization、MARL、BCF(彼文未覆盖)。可表述为对其观测到的几何效应提供微观成因解释。 |
| 相变在几何上太平滑而难以检测 | 高 | OR 之外并行使用 Forman–Ricci(Samal et al. 2021 在金融图上发现 Forman 更敏感);加大 N。提前跑 E1 以确认信号是否存在。 |
| CSAD–curvature 桥的 R² 不达标 | 中 | 框成强经验规律;即便达不到猜想的 0.8,只要相对 Gong et al. LEL 有改进即可。 |
| BCF scaling law 噪声大 | 中 | 每个 K 至少 100 trials;bootstrap CI;同时报告备选函数族。即便曲线带噪、只要 K* 可识别仍可发表。 |
| Kronos BSQ vs. 标准 VQ-VAE 抉择 | 低 | 都跑。BSQ 更可扩展,VQ-VAE 更可解释。 |
| GNRF 在 ABM 规模 graph 上不可扩展 | 中 | 用 PIORF rewiring,或大 N 时回退到 Forman curvature。 |
| ABM 模拟器太慢 | 低–中 | JAX GPU 向量化;N > 10000 时用 mean-field 近似。 |
| 审稿人要看真实数据结果 | 高 | E7 + E9 直接覆盖;ABM 校准到真实市场;Sandhu 复现。 |
| Live trading 出现亏损 | 低 | 仅 paper trading;先经 backtest 验证;有仓位上限。 |
| Li et al.(2026)对比 | 高 | BCF 覆盖其四维行为分析维度;正文可对照其所谓"缺失的复杂行为特征"逐项说明。 |
| Gong et al.(2023)LEL 对比 | 中 | 在增广 CSAD 中,显示 OR curvature 主导 LEL(更高 R²、更早信号)。 |
| Vocabulary collapse 定理无法解析证明 | 中 | 用 30×100 网格在经验上展示;框成由 mean-field 启发式支撑的强规律。 |
| **Agent graph 在真实数据中不可观测** | **高** | **Act V 的三代理路径(13F、order-book、social-trading)+ PINN 逆问题 + V_eff 作为 model-free 兜底。** |
| **τ_sing 阈值在 flow 下不稳定** | **中** | **绝对阈值替换为针对每一 iteration 分布测得的 z-score;扫描 ε 做 sensitivity。** |
| **BCF 函数形式(指数饱和)的可辩护性** | **中** | **报告多种函数族(指数、power-law、log);把所选形式定位为最简单的两参数族。** |

最后三行是原稿风险表中没有显式提出、但任何细心审稿人都会指出的缺口。

---

<a name="references"></a>
## 文献清单

### Herding detection(empirical)
1. Christie & Huang(1995)—— CSSD
2. Chang, Cheng & Khorana(2000)—— CSAD ★★★★★
3. Chiang & Zheng(2010)—— international herding contagion
4. Hwang & Salmon(2001, 2004)—— HS beta-dispersion model
5. Gong, Li, Wang & He(Economic Modelling 2023)—— CSAD + Laplacian energy ★★★★★
6. Nguyen & Crane(PLOS ONE 2025)—— community-level herding
7. ASEAN BiLSTM herding(ScienceDirect 2025)—— ML-predicted CSAD
8. Bikhchandani & Sharma(IMF 2001)—— survey
9. Dang & Lin(JBF 2017)—— CSAD null bias correction

### Agent-based models
10. Chen, Zheng & Tan(PLOS ONE 2013)—— asymmetric trading + herding ★★★★★
11. Chen, Tan & Zheng(Sci. Reports 2015)—— multi-level herding ★★★★★
12. Cividino, Westphal & Sornette(Phys. Rev. Research 2023)—— O(n) ABM ★★★★★
13. Cont & Bouchaud(2000)—— random graph herding
14. Alfarano, Lux & Wagner(2005)—— asymmetric herding estimation
15. Kaizoji, Leiss, Saichev & Sornette(2015)—— super-exponential bubbles
16. Westphal & Sornette(2020)—— dragon-rider arbitrageurs
17. Sornette(Rep. Prog. Phys. 2014)—— physics + financial economics review
18. Raseta, Silver & Bazarova(IEEE Access 2025)—— multicomponent Ising + bounded rationality
19. Giorgio(arXiv:2504.19050, 2025)—— Bornholdt spin model on S&P 500
20. Xupeng Chen(arXiv:2604.03272, 2026)—— algorithmic herding + systemic risk;99.5M 13F holdings ★★★★

### LLM agents in finance
21. Li et al.(arXiv:2602.07023, 2026)—— behavioral consistency + style switching ★★★★★
22. Hansen & Lee(FEDS 2025-090)—— LLM herding experiment ★★★★
23. LLM Trading(arXiv:2502.15800, 2025)★★★★
24. TradingAgents —— Xiao et al.(arXiv:2412.20138, 2025)
25. QuantAgents(EMNLP 2025 Findings)
26. Mehta(arXiv:2602.11619, 2026)—— LLM behavioral inconsistency
27. IMF(2024, 2025)—— AI in securities markets
28. Financial Stability Board(2024)—— AI model monoculture

### Ricci curvature / geometry
29. Sandhu, Georgiou & Tannenbaum(Sci. Adv. 2016)—— foundation paper ★★★★★
30. Samal et al.(Royal Soc. Open Sci. 2021)—— four curvatures compared ★★★★★
31. Srinivasan(arXiv:2510.15942, 2025)—— Ricci flow surgery on NASDAQ ★★★★★
32. Masum et al.(IEEE Access 2026)—— Neuro Ricci Flow ★★★★★(最直接竞争者)
33. Sánchez García & Gherghe(arXiv:2405.07134, 2024)
34. Gosztolai & Arnaudon(Nature Comms 2021)—— multi-scale dynamical curvature
35. Ni et al.(Sci. Reports 2019)—— Ricci flow community detection
36. Ollivier(2009)—— Ricci curvature of Markov chains
37. Jost & Liu(2014)—— curvature-dimension inequalities
38. Bai, Lin & Lu(Amer. J. Math 2024)—— ORC flow existence/uniqueness on weighted graphs
39. Gaban et al.(Axioms 2026)—— Turkish market dimensional collapse

### Neural / tokenization
40. Kronos —— Shi et al.(arXiv:2508.02739, AAAI 2026)★★★★★
41. GNRF —— Chen et al.(ICLR 2025)★★★★★
42. ARGNN —— Wang et al.(AAAI 2026, arXiv:2508.02600)
43. PIORF —— Yu et al.(ICLR 2025, arXiv:2504.04052)
44. CUSP —— Amazon(ICLR 2025)
45. Baptista et al.(Sci. Reports 2024)—— DL as Ricci flow
46. Hehl et al.(arXiv:2509.22362, 2025)—— neural geometry as Ricci flow
47. van den Oord et al.(NeurIPS 2017)—— VQ-VAE
48. TOTEM(TMLR 2024)—— discrete tokens > continuous
49. Raissi et al.(J. Comput. Phys. 2019)—— PINNs
50. DSN-PINNs(arXiv:2510.09422, 2025)—— FP for GBM on Chinese A-shares

### Zero-sum mindset / behavioral
51. Andrews-Fearon & Gotz(JPSP 2024)★★★★★
52. Davidai & Tepper(Nature Reviews Psychology 2023)★★★★
53. Hughes et al.(NeurIPS 2018)—— inequity aversion RL
54. PNAS(2025)—— evolutionary dynamics of ZSM
55. Rozycka-Tran et al.(2015)—— zero-sum belief as social axiom

### MARL / social dilemmas
56. Leibo et al.(AAMAS 2017)
57. Reciprocators(NeurIPS 2024)
58. Ren(IJCAI 2024)
59. Evolutionary MARL(arXiv:2411.10459 / Chaos 2025)
60. GovSim(NeurIPS 2024)
61. StockMARL(ICAIF 2025)
62. Dou et al.(2025)—— RL collusion vs. herding distinction

### Phase transitions / early warning
63. H-LPPLS(arXiv:2510.10878, 2025)
64. TDA-LPPLS(Comm. Nonlinear Sci. 2024)
65. Guritanu et al.(Computers 2025)—— practical TDA bubble detection
66. Kaplan et al.(2020)—— neural scaling laws(BCF 类比)

### Social trading
67. Heimer & Simon(SSRN 2022)—— herding on social trading platforms
68. Pelster & Hofmann(JBF 2018)—— disposition effect in social trading

### 开源代码库
69. saibalmars/GraphRicciCurvature —— ORC + Ricci flow
70. shiyu-coder/Kronos —— K-line tokenizer(14.7k★)
71. lucidrains/vector-quantize-pytorch —— VQ-VAE
72. yuyudeep/piorf —— curvature-based GNN rewiring
73. lululxvi/deepxde —— PINN framework
74. Boulder-Investment-Technologies/lppls —— bubble detection
75. TauricResearch/TradingAgents —— multi-agent LLM trading
76. asamallab/StockMarkNetIndicator —— financial network curvature
77. asamallab/FinNetIndicators —— PMFG + centrality
78. agosztolai/geometric_clustering —— multi-scale curvature

---

<a name="appendix-a"></a>
## 附录 A —— 暂未嵌入主线的零散点

这些是原稿中真实有用、但无法自然嵌入主线、但应当保留的内容。

### A.1 原稿的 "Five Gaps" 框架

原稿把贡献组织成五个 "Gaps That Nobody Has Filled" —— G1(agent graph 上的 Ricci)、G2(CSAD–curvature bridge)、G3(joint tokenization)、G4(BCF)、G5(curvature-aware meta-strategy)。每个 gap 现在都被分配进主线(G1 → II.2;G2 → II.3;G3 → II.4 + IV.1;G4 → III;G5 → IV.3)。"Gap" 框架在论文 related-work 一节中修辞上仍有用,但不必在主论证中承重。

### A.2 原稿的 "Three Paradoxes" 框架

(i) 谨慎的 rebalancing 传染 contagion —— *保留为 Act I 的开场*。
(ii) 个体 randomness 越低、市场越不稳定(Ising / O(n) 相变) —— *折入 II.2,作为 monotonicity theorem 背后的机制*。
(iii) LLM agents 太理性以至于不 herd —— *折入 Act III,作为 BCF 的实证动机*。

### A.3 Application 4 —— 社交 trading 平台的设计

原稿列有第四类应用:以 BCF + curvature monitoring 指导社交 trading 平台(eToro、Robinhood)的干预设计(leaderboard 可见度、copy-trading 摩擦、曲率警示等)。其与 Heimer & Simon 2022、Pelster & Hofmann 2018 相连,属产品设计推论。论文中宜作 "broader impact" 简述,不单列为一级应用 —— 缺少平台合作时无法实施政策实验。

### A.4 Application 5 —— AI monoculture risk

原稿将 monoculture risk 列为独立应用;现并入 III.3,作为 BCF 的概念延伸:框架在该议题上的可检验内容集中于 BCF —— 即在 K_LLM ≪ K_emp 设定下量化 LLM agent 群体与真实市场的羊群行为差异。单独升格为独立应用易超出单篇论文可实证交付的范围。

### A.5 PINN 的位置

PINN(DeepXDE Fokker–Planck 求解器)在原稿中与 forecasting 并列。现于 IV.1 将其定位为 *逆问题求解器* —— 由可观测价格推断潜在 herding propensity κ —— 即 Act V 通向真实数据的接口。较"附加 forecaster"的表述,该角色更清晰。

### A.6 原稿的 "Asymmetric Trading" 机制

P_trade^bull ≠ P_trade^bear 与多层 herding 分裂 σ_i^eff = w_stock σ^stock + w_sector σ^sector + w_market σ^market(Chen, Tan & Zheng 2015)是关键的 agent 机制细节。它们现位于[附录 B](#appendix-b)的 agent 方程组下,并由 III.1 引用。

### A.7 原稿的 "ZSM-shaped reward"

Andrews-Fearon / Davidai / Hughes 文献为 MARL reward 中的 ZSM penalty 提供了实证与理论根基。完整 reward 公式保留在 IV.3,文献保留在[文献清单](#references);跨国 / NeurIPS 背景被折入 BCF 维度目录(Tier 3,K=9–16)。

### A.8 原稿中被夸大的内容

下列表述在终稿中宜弱化或加限定条件:

- "100% recall" 或类似关于 τ_sing 的精度-召回率主张,应限定为"在特定阈值设定下高召回率;精度因情形而异;报告完整 ROC"。
- "Live trading with curvature signals" —— 措辞应是 paper trading。原稿"live"用得过松。
- "First formal connection" —— 在 II.3 上为真,但只是相对 Gong et al. 2023 / Sandhu et al. 2016 这条 lineage。要写明限定条件。
- "Solves AI monoculture" —— 没有 solve;只是 *quantifies* 其中一种机制。

---

<a name="appendix-b"></a>
## 附录 B —— 数学卡片

### B.1 Price formation
$$r_k(t) = \ln P_k(t) - \ln P_k(t-1) = \frac{D_k(t)}{\lambda_k N}$$
其中 depth λ_k,excess demand D_k = N_buy,k − N_sell,k。

### B.2 Fundamentalist demand(CARA + rebalancing)
$$q_k^{\text{fund}}(t) = \frac{F_k(t) - P_k(t)}{\gamma_i \sigma_k^2(t)}$$
当 |w_k − w_k*| > δ 时触发 rebalancing。

### B.3 O(n) noise-trader Hamiltonian
$$H(\{\sigma\}) = -\kappa \sum_{\langle i,j\rangle \in E(G)} \sigma_i \cdot \sigma_j - \sum_i h_i \cdot \sigma_i$$
$$h_{i,k} = \alpha_{\text{mom}} r_k(t-1) + \alpha_{\text{fund}} (F_k - P_k)/P_k$$
$$P(\sigma_i \to \sigma_i') = \min(1, e^{-\beta \Delta H_i})$$
$$q_k^{\text{noise}}(t) = Q_i \sigma_{i,k}(t) |\sigma_{i,k}(t)|^{\eta-1}$$

### B.4 Asymmetric trading(Chen et al. 2013)
$$P_{\text{trade},i}(t) = \begin{cases} P^{\text{bull}}_{\text{trade}} & r_{\text{market}}(t-1) > 0 \\ P^{\text{bear}}_{\text{trade}} & r_{\text{market}}(t-1) \le 0 \end{cases}$$
非对称比率 A_trade = P^bull / P^bear。

### B.5 Multi-level herding(Chen, Tan & Zheng 2015)
$$\sigma_i^{\text{eff}}(t) = w_{\text{stock}} \sigma_i^{\text{stock}} + w_{\text{sector}} \sigma_i^{\text{sector}} + w_{\text{market}} \sigma_i^{\text{market}}$$

### B.6 Mean-field critical point
$$\kappa_c = \frac{n}{\beta N}$$
对 O(n=1) Ising 而言,k_B T_c = J z(coordination number z)。Landau potential V(φ) = a₂φ² + a₄φ⁴,其中 a₂ ∝ T − T_c。

### B.7 ZSM-shaped reward
$$R_i(t) = r_{\text{port},i}(t) - z_i \max(0, \bar r_{\text{others}}(t) - r_{\text{port},i}(t)) + \lambda_{\text{curv}} \mathbb{1}[\kappa_{OR}^{\text{loc}}(i,t) > \kappa_{\text{warn}} \wedge \text{exited}]$$

### B.8 Ollivier–Ricci curvature
α-lazy random walk:
$$\mu_x(v) = \begin{cases} \alpha & v = x \\ (1-\alpha) w(x,v)/W_x & v \in N(x) \\ 0 & \text{else} \end{cases}$$
$$\kappa_{OR}(x,y) = 1 - \frac{W_1(\mu_x, \mu_y)}{d(x,y)}$$

### B.9 离散 Ricci flow + surgery
$$w^{(s+1)}(x,y) = w^{(s)}(x,y)(1 - \varepsilon \kappa_{OR}^{(s)}(x,y))$$
Surgery 集合:$E_{\text{surgery}} = \{(x,y) : |\kappa_{OR}^{(s)}| < \varepsilon_{\text{neck}} \wedge w^{(s)} > \mu_w + 2\sigma_w\}$(阈值用 per-iteration 分布的 z-score 归一化)。

### B.10 CSAD–curvature bridge
$$CSAD_t \approx \sigma_\varepsilon \sqrt{1 - \bar\kappa_{OR}(t)}$$
增广回归:
$$CSAD_t = \alpha + \gamma_1 |R_{m,t}| + \gamma_2 R_{m,t}^2 + \gamma_3 \bar\kappa_{OR}(t) + \varepsilon_t$$

### B.11 Singularity timing
$$\tau_{\text{sing}}(t) = \inf\{ s > 0 : \exists e \text{ with } |\kappa_{OR}^{(s)}(e)| < \varepsilon_{\text{neck}} \wedge w^{(s)}(e) \gg \mu_w \}$$

### B.12 整体 fragility 指标
- $\bar\kappa(t) = (1/|E|) \sum_e \kappa_{OR}(e)$
- $\text{Var}_\kappa(t) = (1/|E|) \sum_e (\kappa_{OR}(e) - \bar\kappa)^2$
- C(t) = surgery 后 component 数
- d_int(t) = MLE intrinsic dimension(Facco et al. 2017)

### B.13 VQ-VAE loss
$$L_{\text{tok}} = L_{\text{recon}} + \beta_1 \|sg[z] - e\|^2 + \beta_2 \|z - sg[e]\|^2 + \beta_3 L_{\text{hierarchy}}$$
备选(Kronos BSQ):用 sign(z_norm) 二值化;隐式 codebook {-1/√L, +1/√L}^L;vocabulary 2^L;用 entropy regularization 防 collapse。

### B.14 Effective vocabulary
$$V_{\text{eff}} = e^{H(p)} = \exp\left(-\sum_k p_k \log p_k\right)$$

### B.15 GNRF node ODE(Chen et al., ICLR 2025)
$$\frac{dX_i}{d\tau} = \sum_{j \in N(i)} \tilde\kappa(i,j,\tau)(X_j(\tau) - X_i(\tau)) + f_\theta(X_i(\tau), g_i(\tau))$$
Bilaterally bounded Dirichlet energy 同时防 over-smoothing 与 over-sharpening。

### B.16 Mean-field Fokker–Planck(PINN)
$$\frac{\partial \rho}{\partial t} = -\sum_k \frac{\partial}{\partial P_k}[\mu_k \rho] + \frac{1}{2}\sum_k \frac{\partial^2}{\partial P_k^2}[\sigma_k^2 \rho] - \nabla_m \cdot [F(m,\kappa)\rho] + \frac{1}{2}\text{Tr}[D_m \nabla_m^2 \rho]$$
Loss:$L_{\text{PINN}} = \lambda_{\text{data}} L_{\text{data}} + \lambda_{\text{PDE}} L_{\text{PDE}} + \lambda_{\text{bc}} L_{\text{bc}} + \lambda_{\text{phys}} L_{\text{phys}}$。

逆问题:联合优化 (θ, κ) = argmin L_PINN —— 从可观测价格中恢复 herding propensity。

### B.17 BCF scaling law
$$F(K) = F_{\max}(1 - e^{-\lambda K}) + \varepsilon(K)$$
$$K^* = \arg\max_K [F(K) - cK]$$

### B.18 Quick-reference equations card

| # | 概念 | 方程 |
|---|---|---|
| 1 | Price formation | r_k = D_k / (λ_k N) |
| 2 | O(n) Hamiltonian | H = −κ Σ σ_i·σ_j − Σ h_i·σ_i |
| 3 | Mean-field κ_c | κ_c = n/(βN) |
| 4 | Asymmetric trading | P_trade = P^bull (r>0) + P^bear (r≤0) |
| 5 | OR curvature | κ_OR = 1 − W₁(µ_x,µ_y)/d(x,y) |
| 6 | Ricci flow | w^{s+1} = w^s(1 − ε κ_OR^s) |
| 7 | CSAD–curvature bridge | CSAD ≈ σ_ε √(1 − κ̄_OR) |
| 8 | Singularity time | τ_sing = inf{s : ∃e neckpinch} |
| 9 | VQ-VAE loss | L_recon + ‖sg[z]−e‖² + β‖z−sg[e]‖² |
| 10 | Effective vocabulary | V_eff = exp(−Σ p_k log p_k) |
| 11 | GNRF ODE | dX_i/dτ = Σ_j κ̃(X_j−X_i) + f_θ(X_i) |
| 12 | ZSM reward | R_i = r_i − z_i max(0, r̄−r_i) + λ_curv · exit_bonus |
| 13 | Fokker–Planck | ∂ρ/∂t = −∇·(µρ) + ½∇²(σ²ρ) |
| 14 | BCF scaling | F(K) = F_max(1 − e^{−λK}) + ε(K) |

---

## 本次重写相对原稿的调整(摘要)

原稿以 6 项贡献、5 个 gap、多层 pipeline、多项实验与应用并列展开。重写后主线收敛为:**agent interaction graph 为因果对象;OR curvature 为 primitive;三条 bridge(CSAD、V_eff、τ_sing)衔接既有文献线;BCF 标定底层 ABM 复杂度;forecasting / warning / trading 为三类部署;Act V 给出 agent graph 不可直接观测时的代理观测与 PINN 逆问题**。无法纳入主线的条目保留于[附录 A](#appendix-a);各步骤以 **[T] / [M] / [C]** 标明工作类型。
