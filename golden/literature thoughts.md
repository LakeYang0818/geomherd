finance collaborator

# 关于literature的一些想法和update

出发点：

1. Herding & contagion本质上还是一个finance problem more than a maths/physics problem，所以我觉得我们可能要把最popular的finance literature用紧凑的篇幅cite进去，目前Cividino, Westohal & Sornette这篇paper虽然方法论上跟我们最像，但citation只有16，很难说明这件事的重要性。
2. Finance wise CSAD并不是唯一的衡量herding的指标，当然这是重要的一类（return出发，JFQA article, 2000+ citation），但经典的指标还有一类是交易指标。，good news是无论收益指标还是交易指标都是post-hoc，而我们argue先验；但我不知道加一些实际指标会不会影响我们实验设计（毕竟本质上agent-graph是unobservable但这类指标是observable，这块没argue好会影响reviewer态度）。

## 1. Herding & contagion mechanism literature

### Herding（羊群效应）的两种核心机制

机制 1--more relevant to our paper：信息级联 (Information Cascades) —— “我以为别人知道内幕”
具体机制： 
假设市场上有序贯交易（Sequential trading）。每个 Agent 自己有一个私有信号（比如LLM自己分析觉得某只股票要跌）。但是，当他观察到前面的人都在疯狂买入时，他会通过贝叶斯更新（Bayesian updating）推断：“前面这么多人都买，他们一定掌握了我不知道的利好消息。” 于是，他理性地放弃了自己的私有信号，跟随大众买入。 一旦发生这种情况，后续的所有人都会跟风，形成“信息级联”。
Paper：
Bikhchandani, Hirshleifer, & Welch (1992). A theory of fads, fashion, custom, and cultural change as informational cascades. Journal of Political Economy (JPE). (开山之作，citation 10000+)。
Avery & Zemsky (1998). Multidimensional uncertainty and herd behavior in financial markets. American Economic Review (AER). (专门把信息级联应用到了金融市场定价中, citation 1000+)。

机制 2--less relevant to our paper：声誉担忧 (Reputational Concerns) —— “错也要和大家错在一起”
具体机制： 
这个机制主要针对基金经理等机构投资者。委托人（散户）无法判断经理的能力，只能看结果。如果经理特立独行且亏损，散户会认为他“能力不行”并解雇他；如果他和大家做一样的决策且亏损，散户会认为这是“系统性风险（宏观环境不好）”，从而原谅他。因此，Agent 为了保住饭碗（声誉），会选择和其他 Agent 抱团（Herding）。
Paper:
Scharfstein & Stein (1990). Herd behavior and investment. American Economic Review (AER). (citation 6000+)。

### Contagion（金融传染）的两种核心机制

机制 1--more relevant to our $\kappa_{OR}$ 机制：网络连结与资产交叉持有 (Network Interlinkages)
具体机制： 
银行/金融机构之间存在着复杂的债务关系或资产交叉持有。当机构 A 破产时，它无法偿还对 B 的债务，导致 B 的资产负债表受损也跟着破产，接着传导给 C。文献证明，高度连接的网络（高连通图，对应正曲率 $\kappa_{OR} > 0$）在面对小冲击时可以分摊风险（Risk-sharing）；但在面对大冲击时，高度连接反而会让所有人一起死（Robust-yet-fragile）。而那些连接不同社团的“核心银行”或“桥梁（Bridge）”（对应负曲率 $\kappa_{OR} < 0$），就是传染的关键通道。
顶刊文献：
Allen & Gale (2000). Financial contagion. Journal of Political Economy (JPE). (Contagion开山之作，定义了完全网络和环状网络对传染的不同影响，Citation 6000+)。
Acemoglu, Ozdaglar, & Tahbaz-Salehi (2015). Systemic risk and stability in financial networks. American Economic Review (AER). (用现代图论严格证明了网络的“稳健而脆弱”特性，Citation 3000+)。
Elliott, Golub, & Jackson (2014). Financial networks and contagion. American Economic Review (AER). (详细讨论了交叉持有网络的拓扑结构如何决定级联破产, citation 1000+)。

机制 2--less relevant to our mechanism：防火售卖与流动性螺旋 (Fire Sales and Liquidity Spirals)
具体机制： 
这不是通过债务传染，而是通过价格传染。当机构 A（比如某量化基金）面临亏损触发追加保证金（Margin Call）时，它被迫不计成本地抛售股票（Fire Sale）。这会导致资产价格暴跌。由于资产价格暴跌，其他原本健康的机构 B 的资产也会缩水，导致 B 也面临 Margin Call 并被迫抛售，形成恶性循环的“流动性螺旋”。
顶刊文献：
Brunnermeier & Pedersen (2009). Market liquidity and funding liquidity. Review of Financial Studies (RFS). (解释次贷危机传染机制的流动性螺旋的标准模型,citation 7000+)。

### 和我们paper的关系

我们通过 LLM Agent 模拟了微观个体的行为，并发现：基于信息级联（Bikhchandani et al., 1992）引发的 Herding 导致了图网络中局部正曲率的增加；而危机爆发时，冲击顺着具有负曲率特征的拓扑桥梁，通过资产重叠（Elliott et al., 2014），引发了系统性的 Contagion。具体为以下两方面：

1. Herding 对应高正曲率（$\kappa_{OR} > 0$）： 在图中，如果一群 LLM Agents 形成了局部高度密集连接（$\kappa_{OR} > 0$），代表发生了 Herding。 解释机制： 引用 Bikhchandani (1992) 或 Scharfstein (1990) 说明，Agents 由于信息级联或策略模仿，在局部形成了高度相似的持仓和信息交互。
2. Contagion 对应负曲率桥梁（$\kappa_{OR} < 0$）： 当市场出现局部崩溃时，危机是如何蔓延到整个系统的？这依赖于网络中的瓶颈或桥梁（$\kappa_{OR} < 0$）。 解释机制： 引用 Allen & Gale (2000) 或 Acemoglu (2015) 说明，负曲率的边代表了不同板块/社团之间的脆弱连结。正是通过这些通道（比如同时持有科技股和金融股的基金被迫 Fire Sale），风险才跨板块传染了过去。

## 2. 衡量“市场层面（Market-wide）羊群效应”的measure

### “收益率”流派

指标： CSAD（横截面绝对偏差）, 之前的CSSD, 是衡量整个市场（或某个板块）内，所有股票收益率偏离市场平均收益率的程度。
核心逻辑： 
传统的资产定价理论（如 CAPM）认为，当市场出现大幅波动时，不同股票因为贝塔（Beta）不同，收益率的差异应该拉大。但是如果存在羊群效应，投资者恐慌性地抛售所有股票（盲目跟风），不同股票的收益率差异反而会缩小（大家一起跌停）。CSAD 就是捕捉这种“异常收敛”的。
Paper:
Chang, Cheng, & Khorana (2000). An examination of herd behavior in equity markets. Journal of Financial and Quantitative Analysis (JFQA). (citation 2000+)。

### “交易行为”流派

仅仅看收益率（CSAD）可能包含着“伪羊群效应”（比如宏观利好导致所有股票一起涨，并非投资者互相模仿）。

指标1： LSV 指标 (机构交易羊群指标)
核心逻辑： 
衡量在一个特定时期内，买入（或卖出）同一只股票的机构投资者比例，是否显著高于市场正常的买卖不平衡状态。对应于我们的LLM Agents，能否对应统计发现：大多数 Agent 在同一时间段都在买同一批资产。
Paper:
Lakonishok, Shleifer, and Vishny (1992). The impact of institutional trading on stock prices. Journal of Financial Economics (JFE) (citation 3000+)。

指标2： 序列交易相关性 (Sequential Trade Correlation)
核心逻辑： 
羊群效应本质上是一个“跟随”的动态过程。这个指标衡量的是：这群人今天的交易方向，是否与另一群人昨天的交易方向高度正相关。在我们的gragh里，能否对应：前一天网络中心的 Agent 抛售，第二天外围的 Agent 跟着抛售。
Paper： 
Sias (2004). Institutional herding. Review of Financial Studies (RFS) (citation: 1000+)。

### 和我们paper的关系

第一轨：传统金融学验证（让审稿人信服）
如果关注 Agent 交易出的“价格表现”： 计算每天系统的 CSAD。在网络临近系统崩溃（接近 $\tau_{sing}$）时，应该能观察到 CSAD 显著下降（即收益率高度趋同，羊群效应爆发）。
如果关注 Agent 的“交易动作”： 可以计算 LSV 指标。证明在特定的网络拓扑结构下，Agents 会产生高度的买卖方向一致性。

第二轨：拓扑学视角的 Herding（novel part）
"While traditional finance literature relies on return-based metrics like CSAD (Chang et al., 2000) or trade-based metrics like LSV (Lakonishok et al., 1992) to measure aggregate herding, these metrics fail to capture the underlying network topology of information flow. In this paper, we demonstrate that a high positive Ollivier-Ricci curvature ($\kappa_{OR} > 0$) among LLM agents serves as a highly predictive, micro-structural indicator of herding behavior, preceding the drop in macroeconomic CSAD." (尽管传统文献依赖 CSAD 或 LSV 测度羊群效应，但它们无法捕捉信息流动的底层网络拓扑。本文证明，LLM Agent 之间高度正的里奇曲率，可以作为一个具有高度预测性的、微观结构层面的羊群效应指标，并且它比宏观的 CSAD 下降出现得更早。)