# Original_GeomHerd_Pool.md
**Consolidated source pool for the GeomHerd project — English**
*All material from the five originally-provided sources, restructured into a single navigable file. No content has been dropped; redundant restatements have been folded together where they said the same thing.*

---

## Catalog

- **Part A — Project framing**
  - A.1 The motivating empirical fact (Cividino paradox)
  - A.2 The three operational paradoxes
  - A.3 The five gaps in the literature
  - A.4 The six contributions
  - A.5 Innovation summary table
- **Part B — Literature landscape (consolidated reference inventory)**
  - B.1 Empirical herding measurement
  - B.2 Agent-based models with herding mechanics
  - B.3 LLM agents in financial simulation
  - B.4 Ricci curvature on financial / agent networks
  - B.5 Neural tokenization and foundation models
  - B.6 Zero-sum mindset and behavioral parameterization
  - B.7 Phase transitions, early warning, topological signals
  - B.8 MARL / social dilemmas
  - B.9 Social trading
  - B.10 Open-source codebases
- **Part C — Mathematical framework (full equation set)**
  - C.1 Two-layer data-generating process
  - C.2 ABM formulation (Cividino + Chen + LLM-personas)
  - C.3 Geometric measurement on the agent graph
  - C.4 Pinch points, Ricci flow, singularity time τ_sing
  - C.5 CSAD–curvature bridge (Proposition 1)
  - C.6 Hierarchical tokenization and V_eff
  - C.7 Curvature-conditioned Transformer side-channel
  - C.8 GNRF, PINN (Fokker–Planck), MARL reward
  - C.9 Notation and shorthand
- **Part D — Behavioral Complexity Frontier**
  - D.1 Motivation and conjecture
  - D.2 Five-tier behavioral dimension catalog
  - D.3 BCF experiment design
  - D.4 Connection back to the geometry
- **Part E — Architecture and applications**
  - E.1 Four-layer pipeline
  - E.2 ABM simulator
  - E.3 Geometric measurement
  - E.4 Neural backbone
  - E.5 Application 1 — early warning
  - E.6 Application 2 — curvature-conditioned forecasting
  - E.7 Application 3 — herding-exploiting meta-strategy
  - E.8 Application 4 — platform design for social trading (deferred)
  - E.9 Application 5 — AI monoculture (deferred)
- **Part F — Experiment suite and validation**
  - F.1 The eight numbered experiments (E1–E8)
  - F.2 Headline quantitative results (Table 1)
  - F.3 Validation-strategy rationale
- **Part G — Implementation spine**
  - G.1 Repository layout
  - G.2 Dependencies and key external code
  - G.3 Six core algorithms in pseudocode
  - G.4 Timeline (10-week NeurIPS spine)
- **Part H — Risk register**
- **Part I — Manuscript-level meta**
  - I.1 Style notes (REVTeX original; NeurIPS retarget)
  - I.2 Figure inventory and status
  - I.3 What was oversold in the original draft
- **Part J — Original draft text fragments preserved verbatim**
  - J.1 Original abstract (current `main.tex`)
  - J.2 Original Section I (Introduction)
  - J.3 Original Proposition 1 statement and proof sketch
  - J.4 Author declarations + reproducibility checklist (current draft)
- **Part K — Reviewer-comment record (the user's collaborator's diagnosis)**

---

# Part A — Project framing

## A.1 The motivating empirical fact (Cividino paradox)

The motivating empirical fact, made precise by Cividino, Westphal & Sornette (*Physical Review Research*, 2023), is that **it is the cautious, risk-averse rebalancing of fundamentalists, not their aggression, that transmits contagion in financial markets.**

Mechanism: when noise traders herd into asset A, fundamentalists sell A and buy B, C, D to restore target weights. That rebalancing flow attracts noise traders into B, C, D — and a cascade is born. The critical herding propensity κ_c marks the phase transition between a stable market and a fragile one.

This single mechanism reproduces most of the stylized facts the field cares about: fat-tailed returns (α ≈ 3), volatility clustering, leverage effects, and the asymmetric contagion of sell-offs.

## A.2 The three operational paradoxes

The original draft framed the project around three paradoxes; one is kept as the opening of the paper, two are folded into later sections.

1. **Cautious rebalancing transmits contagion** — kept as the opening of Act I.
2. **Lower individual randomness implies higher market instability.** As agents become more deterministic (stronger imitation, lower exploration, higher zero-sum mindset), the system approaches criticality where small perturbations trigger large collective responses. This is the Ising / O(n) phase transition. → folded into the curvature monotonicity argument of Pillar A.
3. **LLM agents are too rational to herd.** Hansen & Lee (FEDS 2025-090) and Li et al. (arXiv:2602.07023, 2026) document that out-of-the-box LLM agents are 61–97% rational vs. 46–51% for human professionals, and herd 0–9% vs. ~20% for humans. They lack the behavioral richness needed to faithfully reproduce real market phenomena. → folded into the BCF (Part D), motivating Paper 2.

## A.3 The five gaps in the literature

| # | Gap | Why it matters |
|---|---|---|
| **G1** | No Ricci curvature on the **agent interaction graph** (only on stock correlation graphs). | The stock graph is an emergent, downstream shadow. The agent graph — who copies whom, who herds with whom — is the causal structure that generates correlations. Measuring on it should yield earlier and more informative signals. |
| **G2** | No formal connection between **CSAD** (the standard statistical herding measure) and **graph curvature** (the geometric one). | CSAD (Chang–Cheng–Khorana 2000) is the workhorse for 25 years; Gong et al. 2023 augmented it with Laplacian energy. Nobody has shown OR curvature explains or predicts CSAD. |
| **G3** | No **joint tokenization** of agent actions + price series for micro→macro mapping. | Kronos (Shi et al. 2025) tokenizes K-lines. ABMs model agent decisions. Nobody has applied hierarchical discrete tokenization to the joint stream. |
| **G4** | No **principled theory of behavioral complexity scaling**. | Li et al. 2026 showed LLM agents are only partially consistent with behavioral finance. Which dimensions matter most? Is there a kink point where marginal complexity stops improving fidelity? |
| **G5** | No **curvature-aware meta-strategy**. | Curvature has been used retrospectively (Sandhu et al. 2016) and for crash prediction (Masum et al. 2026), but nobody has built a strategy that uses curvature as a live signal to enter/exit positions ahead of cascades. |

## A.4 The six contributions

| C# | Contribution | One-line claim |
|---|---|---|
| **C1** | Geometric herding measurement on the agent graph. | κ̄_OR(G_agent) is monotonically increasing in herding propensity κ, with a sharp transition at κ_c. |
| **C2** | CSAD–curvature bridge (Proposition 1). | CSAD_t ≈ σ_ξ √(2/π) · (1 − κ̄_OR(t))^{1/2}; curvature Granger-causes CSAD by 5–20 model steps. |
| **C3** | Joint price+action+curvature tokenization with vocabulary collapse. | V_eff = exp(H(p)) collapses at the phase transition; serves as a model-free single-asset herding index. |
| **C4** | Behavioral Complexity Frontier (BCF). | F(K) = F_max(1 − exp(−λK)) + ε(K) — there is a kink K* ≈ 6–12 beyond which behavioral richness adds noise. |
| **C5** | Curvature-conditioned forecasting and early warning. | AdaLN-Zero side-channel transformer over (κ̄, V_eff, κ_p) with τ_sing as forecast-horizon early warning. |
| **C6** | Herding-aware meta-strategy. | Curvature-aware MARL agent (PPO with curvature in obs) outperforms curvature-blind near criticality. |

## A.5 Innovation summary

| Aspect | Traditional | GeomHerd | Why better |
|---|---|---|---|
| Herding detection | CSAD regression on returns (post-hoc, aggregate) | OR curvature on agent graph (real-time, edge-level, causal) | Causal, local, predictive |
| Phase transition detection | Parameter sweep in simulation | Neckpinch singularity via Ricci flow + V_eff collapse | Computable early warning with forecast horizon |
| Agent modeling | Fixed persona (2 types) or unbounded LLM | Behavioral Complexity Frontier — principled complexity selection | Optimal fidelity-efficiency tradeoff |
| Forecasting | GARCH, LSTM on returns | Curvature-conditioned token Transformer | Regime-aware, geometric, generative |
| Network topology | Static Laplacian energy scalar | Full Ricci curvature distribution + flow dynamics | Rich, dynamic, hierarchical |
| Application | Academic simulation only | Live paper trading with curvature signals | Real P&L validation (later papers only) |

---

# Part B — Literature landscape (consolidated)

The original document carried three overlapping reference inventories. They have been merged below into one canonical inventory, with stars retained where the original used them.

## B.1 Empirical herding measurement

1. Christie & Huang (1995) — CSSD model.
2. Chang, Cheng & Khorana (2000) — CSAD model. ★★★★★
3. Chiang & Zheng (2010) — international herding contagion.
4. Hwang & Salmon (2001, 2004) — HS beta-dispersion model.
5. Gong, Li, Wang & He (Economic Modelling, 2023) — CSAD + Laplacian-energy-like (LEL). ★★★★★
6. Nguyen & Crane (PLOS ONE, 2025) — community-level herding.
7. ASEAN BiLSTM herding (ScienceDirect 2025) — ML-predicted CSAD.
8. Bikhchandani & Sharma (IMF, 2001) — survey.
9. Dang & Lin (JBF, 2017) — CSAD null bias correction.

## B.2 Agent-based models with herding mechanics

1. Chen, Zheng & Tan (PLOS ONE, 2013) — asymmetric trading + herding ABM. ★★★★★
2. Chen, Tan & Zheng (Sci. Reports, 2015) — multi-level herding (stock/sector/market). ★★★★★
3. Cividino, Westphal & Sornette (Phys. Rev. Research, 2023) — O(n) ABM; the central simulator. ★★★★★
4. Cont & Bouchaud (2000) — random graph herding.
5. Alfarano, Lux & Wagner (2005) — asymmetric herding estimation.
6. Lux–Marchesi (1999) — interacting agents, fat tails.
7. Kaizoji, Leiss, Saichev & Sornette (2015) — super-exponential bubbles.
8. Westphal & Sornette (2020) — dragon-rider arbitrageurs.
9. Sornette (Rep. Prog. Phys., 2014) — physics + financial economics review.
10. Raseta, Silver & Bazarova (IEEE Access, 2025) — multicomponent Ising + bounded rationality.
11. Giorgio (arXiv:2504.19050, 2025) — Bornholdt spin model on S&P 500 with TAP mean-field.
12. Xupeng Chen (arXiv:2604.03272, 2026) — algorithmic herding + 99.5M 13F holdings. ★★★★

## B.3 LLM agents in financial simulation

1. Li et al. (arXiv:2602.07023, 2026) — behavioral consistency + style switching. ★★★★★
2. Hansen & Lee (FEDS WP 2025-090) — LLM herding experiment. ★★★★
3. LLM Trading (arXiv:2502.15800, 2025) — LLM vs. human in experimental finance. ★★★★
4. TradingAgents — Xiao et al. (arXiv:2412.20138, 2025).
5. QuantAgents (EMNLP 2025 Findings) — four-agent A-stock framework.
6. Mehta (arXiv:2602.11619, 2026) — LLM behavioral inconsistency measurement.
7. IMF (2024, 2025) — AI in securities markets.
8. Financial Stability Board (2024) — AI model monoculture.

## B.4 Ricci curvature on financial / agent networks

1. Sandhu, Georgiou & Tannenbaum (*Sci. Adv.*, 2016) — foundation paper. ★★★★★
2. Samal et al. (*Royal Soc. Open Sci.*, 2021) — four-curvature comparison on S&P 500 / Nikkei. ★★★★★
3. Srinivasan (arXiv:2510.15942, 2025) — Ricci-flow surgery on NASDAQ. ★★★★★
4. Masum et al. (*IEEE Access*, 2026) — Neuro Ricci Flow; closest competitor. ★★★★★
5. Sánchez García & Gherghe (arXiv:2405.07134, 2024) — extended Sandhu, ex-post.
6. Gosztolai & Arnaudon (*Nature Comms*, 2021) — multi-scale dynamical curvature.
7. Ni et al. (*Sci. Reports*, 2019) — Ricci-flow community detection.
8. Ollivier (2009) — Ricci curvature of Markov chains.
9. Jost & Liu (2014) — curvature-dimension inequalities.
10. Lin, Lu & Yau (2011) — discrete curvature limits.
11. Bai, Lin & Lu (*Amer. J. Math*, 2024) — ORC flow existence/uniqueness on weighted graphs.
12. Gaban et al. (*Axioms*, 2026) — Turkish market dimensional collapse, +258% curvature amplification.

**Curvature-in-ML lineage (added in research enrichment):**

13. Topping, Di Giovanni, Chamberlain, Dong, Bronstein (ICLR 2022, Outstanding Paper) — over-squashing via balanced Forman curvature. **ML canon.**
14. Nguyen et al. (ICML 2023) — BORF; ORC = canonical curvature for over-smoothing/squashing diagnosis.
15. Yu et al. (ICLR 2025) — PIORF (physics-informed Ollivier-Ricci flow on mesh GNNs).
16. Chen et al. (ICLR 2025) — Graph Neural Ricci Flow (GNRF).
17. Wang et al. (AAAI 2026, arXiv:2508.02600) — Adaptive Riemannian GNN (ARGNN).
18. Grover et al. (ICLR 2025) — CUSP / Spectro-Riemannian GNN.
19. Fesser & Weber (LoG 2023/2024) — augmented Forman-Ricci AFR-3/AFR-4, linear-time.
20. Hevapathige et al. (KDD 2025) — learnable Bakry-Émery curvature in GNNs.
21. Ye et al. (ICLR 2020) — CurvGN, first ORC message-passing.
22. van der Hoorn, Lippner, Trugenberger, Krioukov (Discrete & Computational Geometry, 2023) — Ollivier curvature on random geometric graphs converges to manifold Ricci.
23. Hehl et al. (arXiv:2509.22362, 2025) — neural feature geometry as discrete Ricci flow.
24. Devriendt & Lambiotte (arXiv:2201.06385, 2022) — resistance curvature.
25. Tori, Holst, Ginis (2024) — honest counter-evidence: GNN-rewiring gains partly hyperparameter-driven.

## B.5 Neural tokenization and foundation models

1. Kronos — Shi et al. (arXiv:2508.02739, AAAI 2026); 14.7k★. ★★★★★
2. van den Oord, Vinyals, Kavukcuoglu (NeurIPS 2017) — VQ-VAE.
3. Razavi et al. (NeurIPS 2019) — VQ-VAE-2 (hierarchical, EMA).
4. Esser et al. (CVPR 2021) — VQ-GAN.
5. Mentzer et al. (ICLR 2024, arXiv:2309.15505) — FSQ, "VQ-VAE made simple". **★ key.**
6. Yu et al. (ICLR 2024) — MAGVIT-v2 / LFQ; entropy-regularized implicit codebook.
7. Zhao, Xiong, Krähenbühl (ICLR 2025, arXiv:2406.07548) — BSQ; uses the phrase "effective vocabulary." **★ key.**
8. Lee et al. (CVPR 2022) — RQ-VAE (residual VQ).
9. Dhariwal et al. (2020) — Jukebox; random-restart codebook fix.
10. Łańcucki et al. (IJCNN 2020) — perplexity as codebook health metric.
11. Roy et al. (2018) — original "index collapse" in VQ.
12. Zheng & Vedaldi (ICCV 2023) — CVQ-VAE / online clustered codebook.
13. Zhu et al. (ICCV 2025) — SimVQ; representation collapse fix via single linear layer.
14. Takida et al. (ICML 2022 / TMLR 2024) — SQ-VAE / HQ-VAE.
15. TOTEM (TMLR 2024) — discrete > continuous for time series.
16. Huh et al. (ICML 2023) — straight-through estimator pathologies in VQ.
17. Fifty et al. (2024) — rotation-trick STE replacement.
18. Chen, Deng et al. — Graph Neural Ricci Flow ICLR 2025 (already in B.4 #16).
19. Raissi et al. (J. Comput. Phys., 2019) — PINNs.
20. DSN-PINNs (arXiv:2510.09422, 2025) — Fokker–Planck for GBM on Chinese A-shares.
21. Peebles & Xie (2023) — AdaLN-Zero.
22. PIORF — Yu et al. ICLR 2025 (also B.4 #15).

## B.6 Zero-sum mindset / behavioral

1. Andrews-Fearon & Götz (JPSP 2024) — cross-national ZSM evidence. ★★★★★
2. Davidai & Tepper (Nature Reviews Psychology, 2023) — ZSM trigger channels. ★★★★
3. Hughes et al. (NeurIPS 2018) — inequity aversion in MARL.
4. PNAS 2025 — evolutionary dynamics of ZSM.
5. Różycka-Tran et al. (2015) — zero-sum belief as social axiom.

## B.7 Phase transitions, early warning, topological signals

1. Scheffer et al. (*Nature*, 2009) — early-warning signals for critical transitions. **canon.**
2. Dakos et al. (*PLOS ONE*, 2012) — methodological catalog + R toolbox.
3. Boettiger & Hastings (*J. R. Soc. Interface*, 2012) — ROC + likelihood-ratio for EWS.
4. Bury et al. (*PNAS*, 2021) — deep-learning EWS classifier.
5. Carpenter & Brock (2006) — rising variance as EWS.
6. Kéfi et al. (2014) — spatial early warning signals.
7. Wissel (1984) — characteristic return time.
8. Kuehn (2011) — stochastic fast-slow framework.
9. Liu et al. (*PRX*, 2024) — GIN-GRU for tipping in networked systems.
10. Masuda et al. (*Nat. Comm.*, 2024) — multi-node EWS aggregation.
11. Cole, Loges, Shiu (*PRB*, 2021) — TDA as order parameter.
12. Akingbade et al. (CNSNS, 2024) — mechanism for why TDA leads.
13. Gidea & Katz (*Physica A*, 2018) — TDA persistence-landscape norms before crashes.
14. Guritanu et al. (Computers, 2025) — practical TDA bubble detection.
15. H-LPPLS (arXiv:2510.10878, 2025) — LPPLS + NLP hype indices.
16. Filimonov & Sornette (2013) — LPPLS confidence indicator.
17. TDA-LPPLS (Comm. Nonlinear Sci., 2024) — formal proof TDA detects bubbles.
18. Adams & MacKay (2007) — Bayesian Online Changepoint Detection.
19. Saatçi, Turner, Rasmussen (ICML 2010) — GP change-point models.
20. Truong et al. (2020) — offline CPD review.
21. Aminikhanghahi & Cook (2017) — CPD survey.
22. Page (1954); Lorden (1971); Lucas & Saccucci (1990) — CUSUM, EWMA.
23. Wu & Keogh (2023) — TS-anomaly benchmark critique.
24. Liu & Paparrizos (NeurIPS 2024) — TSB-AD benchmark.
25. Kaplan et al. (2020) — neural scaling laws (BCF analogy).
26. Mei, Montanari, Nguyen (*PNAS*, 2018) — mean-field NN limit; **template for our Proposition 1.**
27. Hertz & Tyrcha (2025) — glassy dynamics + critical slowing down in deep RNNs.
28. Hennick & Corlouer (arXiv:2603.29805, 2026) — spectral early warnings of phase transitions in DL.
29. Trugenberger (2017) — combinatorial quantum gravity; Ricci-as-order-parameter precedent.
30. Bahri, Kadmon, Pennington, Schoenholz, Sohl-Dickstein, Ganguli (Annual Review CMP, 2020) — stat-mech of deep learning umbrella.

## B.8 MARL / social dilemmas

1. Leibo et al. (AAMAS 2017) — sequential social dilemmas.
2. Hughes et al. (NeurIPS 2018) — inequity aversion (also in B.6).
3. Reciprocators (NeurIPS 2024) — RL intrinsic reciprocity.
4. Ren (IJCAI 2024) — selective interaction + long-term experience.
5. Evolutionary MARL (arXiv:2411.10459 / Chaos 2025) — public-goods games.
6. GovSim (Piatti et al., NeurIPS 2024) — LLM strategic interaction.
7. StockMARL (ICAIF 2025) — heterogeneous MAS.
8. Dou et al. (2025) — RL collusion vs. herding distinction.
9. Yang et al. (ICML 2018) — Mean-Field MARL.
10. Tessera et al. (AAMAS 2026 / preprint 2025) — Probing Dec-POMDP Reasoning; **diagnostic-suite framing precedent.**
11. ZSC-Eval (Wang et al., NeurIPS 2024) — evaluation toolkit terminology.
12. JaxMARL (Rutherford et al., NeurIPS 2024 D&B) — evaluation-crisis precedent.
13. BenchMARL (Bettini et al., NeurIPS 2024) — reproducibility-crisis precedent.
14. DEBATE (Chuang et al., NeurIPS 2025 D&B) — premature convergence vocabulary.
15. Zhu et al. (2025) — Herd behavior in LLM multi-agent systems.
16. MeltingPot 2.0 (Agapiou et al.); MeltingPot Contest (Trivedi et al., NeurIPS 2024).
17. Concordia (Vezhnevets et al., 2023); Generative Agents (Park et al., UIST 2023); SOTOPIA (Zhou et al., ICLR 2024); AgentBench (Liu et al., ICLR 2024).
18. Hu, Xie, Liang, Chang (ICML 2022) — policy diagnosis via role diversity; **single-quantity diagnostic precedent.**

## B.9 Social trading

1. Heimer & Simon (SSRN 2022) — herding on social trading platforms.
2. Pelster & Hofmann (JBF 2018) — disposition effect in social trading.

## B.10 Open-source codebases

| Component | Repo | Use |
|---|---|---|
| ORC + Ricci flow | `saibalmars/GraphRicciCurvature` | Core curvature pipeline (NetworkX + POT + multiprocessing). |
| K-line tokenizer | `shiyu-coder/Kronos` (14.7k★) | Tokenizer backbone + baseline. |
| VQ-VAE toolkit | `lucidrains/vector-quantize-pytorch` (3.2k★) | Custom tokenizer (FSQ, BSQ, LFQ, residual VQ). |
| Curvature GNN | `yuyudeep/piorf` | Curvature-aware mesh GNN. |
| PINN solver | `lululxvi/deepxde` (4k★) | Fokker–Planck inverse problem. |
| LPPLS | `Boulder-Investment-Technologies/lppls` | Bubble baseline. |
| Multi-agent LLM | `TauricResearch/TradingAgents` (8.7k★) | LLM agent baseline. |
| Financial networks | `asamallab/StockMarkNetIndicator`, `asamallab/FinNetIndicators` | MST + Forman-Ricci, PMFG + centrality. |
| Multi-scale curvature | `agosztolai/geometric_clustering` | Multi-scale dynamical curvature. |
| OT library | `PythonOT/POT` | Sinkhorn distances, Wasserstein. |
| Vicsek model | `Stanvk/vicsek`, `francescoturci.net` minimal | Cross-domain generality experiment. |
| MARL benchmarks | MeltingPot 2.0, SocialJax, JaxMARL | Cross-domain generality (MARL side). |
| Multi-seed reporting | `agarwl/rliable` | IQM, BCa CIs, performance profiles. |

---

# Part C — Mathematical framework (full equation set)

## C.1 Two-layer data-generating process

The data-generating process is structured in two layers, exactly to motivate the agent-graph reframe:

- **Layer 1** is the **agent graph** G^A_t = (V^A, E^A_t, w^A_t). Vertices are agents; edge weights encode strength of behavioral coupling — imitation, co-trading, opinion alignment under the O(n) Hamiltonian.
- **Layer 2** is the **stock graph** G^S_t obtained from a sliding-window return-correlation matrix.

Layer 2 is a deterministic functional of Layer 1 plus exogenous noise: a herding cluster of agents trading the same basket induces correlated returns in that basket, hence positive entries in G^S_t.

Because Layer 2 is a coarse-grained projection of Layer 1, a curvature signal that exists in Layer 1 (a) appears in Layer 2 only after price impact has materialized, (b) is diluted by aggregation, (c) does not identify which subset of agents is responsible. The agent graph keeps all three.

## C.2 ABM formulation

### C.2.1 Price formation

$$r_k(t) = \ln P_k(t) - \ln P_k(t-1) = \frac{D_k(t)}{\lambda_k N}, \quad D_k = N_{\text{buy},k} - N_{\text{sell},k}.$$

### C.2.2 Fundamentalist demand (CARA + portfolio rebalancing)

$$q_k^{\text{fund}}(t) = \frac{F_k(t) - P_k(t)}{\gamma_i \sigma_k^2(t)}, \quad \text{rebalance when } |w_k - w_k^*| > \delta.$$

### C.2.3 O(n) noise-trader Hamiltonian

$$H(\sigma) = -\kappa \sum_{\langle i,j\rangle \in E(G)} \sigma_i \cdot \sigma_j - \sum_i h_i \cdot \sigma_i,$$
$$h_{i,k} = \alpha_{\text{mom}} r_k(t-1) + \alpha_{\text{fund}} (F_k - P_k)/P_k,$$
$$P(\sigma_i \to \sigma_i') = \min\!\bigl(1, e^{-\beta \Delta H_i}\bigr).$$
$$q_k^{\text{noise}}(t) = Q_i\, \sigma_{i,k}(t)\, |\sigma_{i,k}(t)|^{\eta-1}.$$

### C.2.4 Asymmetric trading (Chen et al. 2013)

$$P_{\text{trade},i}(t) = \begin{cases} P^{\text{bull}}_{\text{trade}} & r_{\text{market}}(t-1) > 0 \\ P^{\text{bear}}_{\text{trade}} & r_{\text{market}}(t-1) \le 0 \end{cases}, \quad A_{\text{trade}} = P^{\text{bull}}/P^{\text{bear}}.$$

### C.2.5 Multi-level herding (Chen, Tan & Zheng 2015)

$$\sigma_i^{\text{eff}}(t) = w_{\text{stock}} \sigma_i^{\text{stock}} + w_{\text{sector}} \sigma_i^{\text{sector}} + w_{\text{market}} \sigma_i^{\text{market}}.$$

### C.2.6 Mean-field critical point

For the O(n) model on the mean-field limit:

$$\kappa_c = \frac{n}{\beta N}.$$

Landau potential near criticality: V(φ) = a₂φ² + a₄φ⁴, with a₂ ∝ (T − T_c).

### C.2.7 ZSM-shaped MARL reward

$$R_i(t) = r_{\text{port},i}(t) - z_i \max(0, \bar r_{\text{others}}(t) - r_{\text{port},i}(t)) + \lambda_{\text{curv}} \mathbb{1}[\kappa_{OR}^{\text{loc}}(i,t) > \kappa_{\text{warn}} \wedge \text{exited}].$$

## C.3 Geometric measurement on the agent graph

### C.3.1 α-lazy random walk neighborhood measure

$$\mu_x(v) = \begin{cases} \alpha & v = x \\ (1-\alpha) w(x,v)/W_x & v \in N(x) \\ 0 & \text{else} \end{cases}.$$

### C.3.2 Ollivier–Ricci curvature

$$\kappa_{OR}(u, v) = 1 - \frac{W_1(\mu_u, \mu_v)}{d(u, v)}.$$

W₁ solved by Sinkhorn (Cuturi 2013) for tractability; exact LP fallback for small graphs.

### C.3.3 Three qualitative facts

- Edges interior to a tightly aligned community: κ_OR > 0 (intra-cluster).
- Edges bridging two communities: κ_OR < 0 (bridge).
- Bottleneck edges that produce GNN over-squashing: κ_OR ≪ 0.

### C.3.4 Mean curvature

$$\bar\kappa_{OR}(t) = \frac{1}{|E_t|}\sum_{(u,v)\in E_t} \kappa_{OR}(u, v; t).$$

## C.4 Pinch points, Ricci flow, singularity time τ_sing

### C.4.1 Discrete Ricci flow

$$w^{(s+1)}(x,y) = w^{(s)}(x,y)\,(1 - \varepsilon \, \kappa_{OR}^{(s)}(x,y)).$$

Positively curved edges contract; negatively curved edges stretch; zero-curvature edges with anomalously high weight are *neckpinch candidates*.

### C.4.2 Pinch-point definition

An edge (u, v) is a pinch point at time t iff:

1. κ_OR(u, v; t) ≤ κ⁻ (lower-tercile threshold),
2. u and v lie in distinct positive-curvature components of size ≥ η|V| (η = 0.05 by default).

### C.4.3 Pinch-point trajectory

$$\kappa_{\mathrm{p}}(t) = \min_{e \in \mathcal{P}_t} \kappa_{OR}(e; t).$$

### C.4.4 Singularity time τ_sing

$$\tau_{\text{sing}} = \min\{ t \geq t_0 : \kappa_{\mathrm{p}}(t) \leq -\kappa^{*} \},$$

with κ* calibrated as the 99th percentile of pre-stress |κ_p|. Operationally, τ_sing is the timestamp at which the herding cluster has formed a structurally fragile bridge to the rest of the network.

In the validation runs τ_sing leads volatility spikes by 8–24 model steps; multi-seed distribution is the M5/E6 deliverable.

### C.4.5 Surgery set

$$E_{\text{surgery}} = \{(u,v) : |\kappa_{OR}^{(s)}| < \varepsilon_{\text{neck}} \wedge w^{(s)} > \mu_w + 2\sigma_w\}.$$

Replace absolute thresholds with z-scores measured against the per-iteration distribution to make τ_sing flow-step-independent.

## C.5 CSAD–curvature bridge (Proposition 1)

### C.5.1 Assumptions

- **Assumption 1 (O(n) mean field).** Agent positions evolve under the O(n) Hamiltonian; the order parameter M(t) = ‖(1/N) Σ_i s_i(t)‖ admits a 1/N expansion.
- **Assumption 2 (Linear price impact).** r_{i,t} = β_i M(t) + ξ_{i,t}, with ξ_{i,t} idiosyncratic, mean zero, variance σ_ξ², independent across i.

### C.5.2 Statement

$$\boxed{\;\mathrm{CSAD}_t = \sigma_\xi \sqrt{\frac{2}{\pi}}\,\bigl(1 - \bar\kappa_{OR}(t)\bigr)^{1/2} + \mathcal{O}\!\bigl(N^{-1/2}\bigr),\;}$$
valid for κ̄_OR ∈ [−1, 1) and away from κ_c.

### C.5.3 Augmented Chang–Cheng–Khorana regression

$$\mathrm{CSAD}_t = \alpha + \gamma_1 |R_{m,t}| + \gamma_2 R_{m,t}^2 + \gamma_3 \bar\kappa_{OR}(t) + \varepsilon_t.$$

Expected: γ₃ < 0, significant; γ₂ recovered with the canonical herding sign.

### C.5.4 Empirical leading-indicator claim

Cross-correlation lag ℓ* ≈ −20 model steps in validation runs (Granger-test curvature → CSAD at lags 1, 5, 10, 20).

### C.5.5 Critical-point breakdown (Remark)

Equation breaks down at κ → κ_c: dispersion does not vanish (it diverges through critical fluctuations) while κ̄_OR saturates. The two regimes are distinguishable by their divergence rates.

## C.6 Hierarchical tokenization and V_eff

### C.6.1 Two-level VQ

- **Level 1.** Edge-feature vectors (κ_e, w_e, deg_u, deg_v) → codebook K₁ = 64.
- **Level 2.** Connected components of level-1 token graph pooled into (κ̄_c, |V_c|, |E_c|, ρ_c) (ρ_c = bridge fraction) → codebook K₂ = 16.

### C.6.2 Effective vocabulary

$$V_{\text{eff}}(t) = \exp\!\Bigl(-\sum_{k=1}^{K_2} p_k(t)\log p_k(t)\Bigr).$$

V_eff = K when all codes used uniformly; V_eff = 1 when one dominates.

### C.6.3 Action tokenizer (joint sequence)

s_t = (frac_buy, frac_sell, buy_cluster_size, mean_curvature_buyers, herding_index) → action codebook K_a.

### C.6.4 Joint sequence

T = (c₁, f₁, a₁, c₂, f₂, a₂, …)

### C.6.5 VQ-VAE loss

$$L_{\text{tok}} = L_{\text{recon}} + \beta_1 \|sg[z] - e\|^2 + \beta_2 \|z - sg[e]\|^2 + \beta_3 L_{\text{hierarchy}}.$$

Alternatives: BSQ (binarize via sign(z_norm), implicit codebook 2^L); FSQ; LFQ; SimVQ.

### C.6.6 Why V_eff is meaningful as a signal (mechanistic argument)

H(p) is upper-bounded by the entropy of the realized return path, which by Pinsker / log-Sobolev arguments is bounded by the variance shrinkage induced by alignment — i.e. by 1 − m² ≈ 1 − κ̄_OR. So dV_eff/dκ should diverge at κ_c in the same way the susceptibility diverges in mean-field theory.

## C.7 Curvature-conditioned Transformer side-channel

Decoder-only, 6 layers, 8 heads, d_model = 256. Context length 512. Side-channel via AdaLN-Zero conditioning on g_t = (κ̄_t, V_eff_t, κ_p_t):

$$\text{embed}_t = E[\text{token}_t] + PE(t) + \text{Linear}_{\text{geo}}(g_t).$$

Side-channel is zero-initialized so the model recovers the pure return-volume baseline at step zero.

## C.8 GNRF, PINN, MARL

### C.8.1 GNRF node ODE (Chen et al. ICLR 2025)

$$\frac{dX_i}{d\tau} = \sum_{j \in N(i)} \tilde\kappa(i,j,\tau)(X_j(\tau) - X_i(\tau)) + f_\theta(X_i(\tau), g_i(\tau)).$$

Bilaterally bounded Dirichlet energy prevents over-smoothing/sharpening.

### C.8.2 Mean-field Fokker–Planck (PINN)

$$\frac{\partial \rho}{\partial t} = -\sum_k \frac{\partial}{\partial P_k}[\mu_k \rho] + \frac{1}{2}\sum_k \frac{\partial^2}{\partial P_k^2}[\sigma_k^2 \rho] - \nabla_m\!\cdot\![F(m,\kappa)\rho] + \frac{1}{2}\mathrm{Tr}[D_m \nabla_m^2 \rho].$$

L_PINN = λ_data L_data + λ_PDE L_PDE + λ_bc L_bc + λ_phys L_phys.

Inverse problem: jointly optimize (θ, κ) — recovers herding propensity from observed prices.

### C.8.3 BCF scaling law

$$F(K) = F_{\max}(1 - e^{-\lambda K}) + \varepsilon(K), \quad K^* = \arg\max_K [F(K) - cK].$$

## C.9 Notation and shorthand

| Symbol | Meaning |
|---|---|
| N | Number of agents |
| n | Number of assets |
| G^A_t / G^S_t | Agent graph / stock graph |
| κ | Herding propensity / coupling |
| κ_c | Mean-field critical coupling |
| κ_OR(e) | Ollivier–Ricci curvature of edge e |
| κ̄_OR | Mean curvature on graph |
| κ_p | Edge-min curvature over pinch set |
| τ_sing | First passage time of κ_p ≤ −κ* |
| s | Saturation parameter κ/κ_c |
| V_eff | Effective level-2 token count |
| F_t | Aggregate fragility score |
| K | Behavioral-persona dimensionality |
| K* | Optimal complexity (BCF kink) |
| W₁ | 1-Wasserstein distance |

---

# Part D — Behavioral Complexity Frontier

## D.1 Motivation and conjecture

The recent explosion of LLM-agent financial simulations has produced a paradox: models that are "too rational" (Hansen & Lee 2025) coexist with models whose behavioral consistency is only "partial" (Li et al. 2026). The field lacks a principled framework for: *how many behavioral dimensions must be modeled for faithful market simulation?*

**Definition.** F(K) = 1 − d(S_K, S_empirical), where S_K is the stylized-fact vector at complexity K, S_empirical the corresponding vector from a benchmark index basket, and d a normalized Euclidean (or Wasserstein) distance.

**Scaling-law conjecture.**
$$F(K) = F_{\max}(1 - e^{-\lambda K}) + \varepsilon(K),\quad K^* = \arg\max_K[F(K) - cK].$$

The exponential-saturation form is posited (not derived from first principles); reviewers will push for justification. Defense: each new behavioral dimension explains a fraction λ of the residual unexplained variance — sequential information gain familiar from PCA / decision-tree splits. ε(K) grows roughly linearly under a constant-noise-per-dimension assumption. Report alternative families (power-law, log).

## D.2 Five-tier behavioral dimension catalog

| Tier | K | Dimensions |
|---|---|---|
| **1 — Core** | 2–4 | Risk aversion (CARA γ_i), herding propensity κ_i, loss aversion λ_loss, fundamental vs. technical style. |
| **2 — Standard behavioral finance** | 5–8 | Disposition effect, overconfidence, anchoring, recency bias. |
| **3 — Social/psychological** | 9–16 | Zero-sum mindset z_i, wealth differentiation, social status seeking, narrative sensitivity, regret aversion. |
| **4 — Fine-grained** | 17–32 | Ambiguity aversion, mental accounting, attention bias, mood effects, confirmation bias. |
| **5 — Exhaustive** | 33–128 | Endowment effect, status quo, home bias, familiarity, representativeness, availability, framing, sunk cost, gambler's fallacy, money illusion, … |

## D.3 BCF experiment

Sweep K ∈ {2, 4, 6, 8, 12, 16, 24, 32, 64, 128} × 100 ABM trials. N = 500, n = 4, T = 5000. LLM personas via structured prompts; classical agents via utility-function modifications. Stylized-fact vector S_K against six benchmarks (S&P 500, Nikkei, FTSE, DAX, Hang Seng, Shanghai — Chen 2013 calibration). Fit F(K), identify K* with bootstrap CI. Ablation at K > K*: drop each dimension → fidelity drop ranking.

Expected K* ≈ 6–12. Either outcome publishable.

## D.4 Connection back to the geometry (closure claim)

BCF is presented as a *calibration tool* for the geometry, not a parallel arc:

1. As K → K*, simulated κ̄_OR^{(sim)}, V_eff^{(sim)}, τ_sing^{(sim)} converge to empirical counterparts on benchmark data.
2. CSAD–curvature R² is maximized near K*. Falsifiable: bridge tightest at the right richness.
3. For real markets at empirical K_emp, a population of LLM agents at K_LLM ≪ K_emp will under-herd in normal regimes but may produce different synchronized failure modes in stress regimes — quantitative handle on AI monoculture risk.

---

# Part E — Architecture and applications

## E.1 Four-layer pipeline

```
Layer 1: ABM Simulator Engine
  ↓ (prices, agent actions, interaction graphs)
Layer 2: Geometric Measurement Pipeline
  ↓ (curvature distributions, cluster decomposition, τ_sing, d_int)
Layer 3: Neural Tokenization + Forecasting
  ↓ (token sequences, V_eff, curvature-conditioned predictions)
Layer 4: Applications
  ├── Early Warning System (τ_sing + V_eff + curvature trend)
  ├── Curvature-Aware MARL Trading Agent
  ├── Herding-Exploiting Meta-Strategy
  └── Behavioral Complexity Frontier Analysis
```

## E.2 ABM simulator

- JAX-vectorized for GPU parallelism.
- Supports N ∈ {100, 500, 2000, 10000}, n ∈ {1, 4, 10}.
- Agent classes: fundamentalists (CARA + rebalancing), noise traders (O(n) Metropolis + asymmetric trading), opportunistic herders (Li-style style switching), market makers (inventory-based).
- Dynamic social network: Watts–Strogatz init; edge weights w(i,j)_t = (1−η) w(i,j)_{t−1} + η ⟨σ_i, σ_j⟩ EWMA on the social-network support.
- Behavioral complexity integration: each agent carries persona p_i ∈ ℝ^K.

## E.3 Geometric measurement (per window)

1. Construct G_t (co-trading + social network).
2. Edge-wise OR curvature via GraphRicciCurvature (Sinkhorn for speed).
3. Run Ricci flow (20–50 iterations); track neckpinch formation; surgery → clusters.
4. Compute aggregates: κ̄, Var_κ, C, d_int (MLE intrinsic dimension), τ_sing.
5. Optional Forman-Ricci / AFR-3 fast approximation for large N.

## E.4 Neural backbone

- 3A. Tokenizer: hierarchical VQ-VAE / BSQ on price + agent action summaries.
- 3B. Transformer: 6 layers × 8 heads × d_model 256; context 512; AdaLN-Zero side-channel on (κ̄, V_eff, κ_p).
- 3C. GNRF: continuous-depth GNN on agent graph; node features (σ_i, wealth, ZSM, κ_local, degree).
- 3D. PINN: DeepXDE Fokker–Planck forward + inverse.

## E.5 Application 1 — early warning

Fragility score F_t = w_1 g_1(τ_sing) + w_2 g_2(V_eff) + w_3 g_3(dκ̄/dt). Calibrate weights by logistic regression against historical cascade events (or by a small Transformer head, end-to-end differentiable). Benchmark against VIX, CSAD, LPPLS, TDA. Targets: lead 5–50 trading days. Validation: S&P 500 1998–2025 with 2000 / 2008 / 2010 / 2020 / 2023.

## E.6 Application 2 — curvature-conditioned forecasting

Curvature-conditioned Transformer outputs probabilistic price forecasts, conditioning on geometric state. Better prediction during regime transitions; counterfactual generation under hypothetical κ̄; uncertainty quantification calibrated to proximity to phase transition. Metrics: RankIC, MAE, directional accuracy, calibration.

## E.7 Application 3 — herding-exploiting meta-strategy

Dragon-rider strategy formalized with geometric signals:

1. Subcritical regime → standard mean-reversion / factor strategies.
2. Approaching critical (τ_sing declining) → identify largest herding cluster, ride its direction (ride the bubble), set exit on τ_sing < threshold or V_eff < threshold.
3. Cascade onset → exit, go long volatility.
4. Post-cascade → contrarian positions in oversold assets.

Live validation: paper trading on US equities via Interactive Brokers API, 6 months. Track Sharpe, max drawdown, cascade-avoidance rate.

## E.8 Application 4 — platform design for social trading (deferred)

Use BCF + curvature monitoring to inform interventions on social trading platforms. Reduce leaderboard visibility (lower wealth differentiation), copy-trading friction (slow propagation), curvature warnings (lower κ). Connection to ZSM. Kept as one-paragraph broader-impact note in the paper rather than first-class application; cannot run policy experiments without platform partnership.

## E.9 Application 5 — AI monoculture (deferred)

Construct agent graph where agents = trading algorithms; compute curvature → detect algorithmic herding. Use τ_sing to predict algorithmic cascades. BCF reveals how to diversify behavioral parameters to reduce monoculture risk. Folded into D.4.

---

# Part F — Experiment suite and validation

## F.1 The eight numbered experiments (E1–E8)

| # | Goal | Acts served | Gap kind |
|---|---|---|---|
| **E1** | Phase-transition characterization. All observables (κ̄, Var_κ, V_eff, d_int, C, cascade freq, γ₂) inflect at κ_c. | II.2, II.4 | [C] |
| **E2** | CSAD–curvature bridge. CSAD ≈ σ_ξ √(1 − κ̄_OR), R² > 0.8; Granger lead 5–20 steps; beat Gong et al. 2023 LEL. | II.3 | [M+C] |
| **E3** | Early-warning benchmark. AUC for cascade prediction at 10/20/50 horizons against (Sandhu stock-graph, LPPLS, VIX, CSAD). | II.5, IV.2 | [C] |
| **E4** | Forecasting. Curvature-conditioned Transformer beats (Kronos, price+action no-geo, GARCH, LSTM) on RankIC, MAE, dir-accuracy. | IV.1 | [C] |
| **E5** | Behavioral Complexity Frontier. F(K) curve, K*, dimension-drop ablation. | III.2, III.3 | [T+C] |
| **E6** | MARL ablation. Curvature-aware (B) > curvature-blind (A) in near-critical/supercritical regimes. | IV.3 | [C] |
| **E7** | Real-data validation. Sandhu reproduction; 13F-graph leads stock-graph; augmented CSAD beats LEL; V_eff drops at five crises; PINN-inferred κ matches. | Act V | [C] |
| **E8** | Vocabulary collapse. V_eff(κ) curve with sharp drop at κ_c. | II.4 | [M+C] |

(Plus E9 meta-strategy and E10 singularity timing in the original document, deferred.)

## F.2 Headline quantitative results (Table 1 from `main.tex`)

| Quantity | Value | Source |
|---|---|---|
| κ_OR intra-cluster (mean) | +0.29 | E2 |
| κ_OR bridges (mean) | −0.88 | E2 |
| Effect size \|d\| herd vs. fragmented | > 2 | E2 |
| κ̄_OR near-critical | +0.136 | E3 |
| CSAD lead ℓ* | −20 steps | E4 |
| γ₂ in CCK regression | < 0 | E4 |
| Codebook size K₂* (BIC) | 8 | E5 |
| POC strategy excess return† | +0.151 | E7 |
| POC Sharpe† | 0.51 | E7 |

†Single-seed proof of concept; not a tradeable claim.

## F.3 Validation strategy rationale

ABM simulation supplies ground truth (controllable κ, known phase transition); validation uses real markets on two parallel tracks: (a) crypto perpetuals (BTC/ETH/SOL via Coinglass + Nansen + Binance, covering LUNA 2022 and FTX 2022); (b) US equities (S&P 500 + NASDAQ-100, covering 2008 GFC, 2010 Flash Crash, 2020 COVID, 2023 SVB contagion). The ABM↔real cross-check is the main credibility argument.

---

# Part G — Implementation spine

## G.1 Repository layout

```
geom-herd/
├── README.md
├── requirements.txt
├── configs/                     # Hydra configs
│   ├── base.yaml
│   ├── abm/                     # ABM parameters per regime, persona definitions
│   ├── geometry/                # OR / Forman, flow ε, surgery thresholds
│   ├── tokenizer/               # VQ-VAE vs. BSQ, codebook size, hierarchy
│   ├── neural/                  # Transformer / GNRF / PINN
│   ├── bcf/                     # K-sweep schedule
│   └── experiments/             # Per-experiment overrides
├── geom_herd/
│   ├── abm/
│   │   ├── engine.py
│   │   ├── agents/
│   │   │   ├── fundamentalist.py
│   │   │   ├── noise_trader.py  # O(n) Metropolis + asymmetric trading
│   │   │   ├── opportunist.py
│   │   │   ├── market_maker.py
│   │   │   └── persona.py       # K-dimensional persona vector
│   │   ├── market.py
│   │   ├── graph.py             # Watts-Strogatz init, EWMA edge updates
│   │   └── calibration.py       # 6-index calibration
│   ├── geometry/
│   │   ├── curvature.py         # OR (GraphRicciCurvature) + Forman + AFR-3
│   │   ├── ricci_flow.py        # Discrete flow + neckpinch surgery + τ_sing
│   │   ├── dimension.py         # MLE intrinsic dimension
│   │   ├── csad_bridge.py       # Bridge regression + Granger tests
│   │   └── metrics.py
│   ├── tokenizer/
│   │   ├── hierarchical_vq.py
│   │   ├── action_tokenizer.py
│   │   ├── joint_sequence.py
│   │   └── vocab_collapse.py    # V_eff
│   ├── neural/
│   │   ├── transformer.py       # AdaLN-Zero curvature-conditioned predictor
│   │   ├── gnrf.py
│   │   ├── pinn.py
│   │   └── marl.py              # PPO with curvature obs
│   ├── strategy/
│   │   ├── meta_strategy.py
│   │   ├── early_warning.py
│   │   └── live_trading.py      # Interactive Brokers paper-trading
│   ├── bcf/
│   │   ├── complexity_sweep.py
│   │   ├── fidelity_metrics.py
│   │   └── scaling_law.py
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

## G.2 Dependencies

- **Core.** numpy ≥ 1.24, scipy ≥ 1.11, jax[cuda] ≥ 0.4.20, networkx ≥ 3.0.
- **Geometry.** GraphRicciCurvature ≥ 0.5.3, scikit-learn ≥ 1.3, POT (Python Optimal Transport).
- **Neural.** torch ≥ 2.1, vector-quantize-pytorch ≥ 1.14, torchdiffeq ≥ 0.2.3, transformers ≥ 4.35, deepxde ≥ 1.10.
- **RL.** stable-baselines3 ≥ 2.2, gymnasium ≥ 0.29.
- **Financial.** qlib (Kronos fine-tuning), lppls.
- **Infra.** hydra-core ≥ 1.3, wandb ≥ 0.16, pandas ≥ 2.0, matplotlib ≥ 3.8.
- **Multi-seed reporting.** rliable.

## G.3 Six core algorithms in pseudocode

```
Algorithm 1 — ABM Simulation Engine
Input: N, n, T, κ, β, persona vectors {p_i}_{i=1..N}
Output: P[T,n], A[T,N,n], G[T]
1. INIT P[0] ← F (fundamental); G[0] ← Watts-Strogatz; assign personas
2. for t = 1..T:
    a. compute market state (returns, regime indicator)
    b. fundamentalists: CARA-utility decisions + portfolio rebalancing
    c. noise traders: O(n) Metropolis + asymmetric trading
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
4. κ̄, Var_κ from snapshot; d_int via MLE on price-state cloud
5. τ_sing = first iteration s with neckpinch (z-thresholded κ ≈ 0, w heavy)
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
1. for each K: configure K dims; run 100 ABM trials → measure stylized facts S_K
2. F(K) = 1 − d(S_K, S_empirical)
3. fit F(K) = F_max(1 − exp(−λK)) + ε(K)
4. K* = argmax_K [F(K) − c·K]
5. for K > K*, drop each dimension → measure fidelity drop

Algorithm 5 — Curvature-Conditioned Transformer Training
Input: token sequences {(c_t, f_t, a_t)}, geometry features {g_t}
Output: trained autoregressive model
1. embed_t = E[token_t] + PE(t) + Linear_geo(g_t)
2. causal Transformer forward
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

## G.4 Timeline (10-week NeurIPS spine, original)

| Week | Phase | Deliverable |
|---|---|---|
| 1–3 | ABM engine + 6-index calibration | Validated ABM reproducing stylized facts |
| 2–4 | Geometric pipeline | OR + Forman, Ricci flow, surgery, τ_sing |
| 3–4 | CSAD bridge | E2 — empirical validation |
| 3–5 | Tokenizer + V_eff | Hierarchical VQ + BSQ; vocab-collapse |
| 4–6 | BCF sweep | E5 — F(K), K* |
| 4–7 | Neural backbone | Transformer + GNRF + PINN trained |
| 5–7 | MARL | Curvature-aware policies, ablation |
| 5–8 | Full experiment suite | All 10 with ablations |
| 7–9 | Real-data pipeline | E7 |
| 8–10 | Paper writing | Camera-ready manuscript |
| 10+ | Live trading | Paper-trading deployment (post-submission) |

---

# Part H — Risk register (consolidated)

| Risk | Severity | Mitigation |
|---|---|---|
| Masum et al. (2026) Neuro Ricci Flow too similar | Medium | Differentiate: ABM micro-foundation; agent vs. stock graph; tokenization + MARL + BCF absent there. |
| Phase transition too smooth to detect geometrically | High | Use Forman/AFR-3 alongside OR (Samal 2021 found Forman more sensitive on financial graphs); increase N. Run E1 early. |
| CSAD–curvature bridge R² insufficient | Medium | Frame as strong empirical regularity; show it improves over Gong et al. LEL even if not at 0.8. |
| BCF scaling law noisy | Medium | 100+ trials per K; bootstrap CI; alternative families reported. |
| Kronos BSQ vs. standard VQ-VAE choice | Low | Test both. BSQ scales better; VQ-VAE more interpretable. |
| GNRF doesn't scale to ABM-size graphs | Medium | Use PIORF rewiring or Forman fallback for large N. |
| ABM simulator too slow | Low–Medium | JAX GPU vectorization; mean-field approximation for N > 10000. |
| Reviewers want real-data results | High | E7 + E9 directly address; calibrate ABM to real markets. |
| Live trading generates losses | Low | Paper trading only; backtested first; position-sizing limits. |
| Li et al. (2026) comparison | High | Show BCF subsumes their 4-dim analysis. |
| Gong et al. (2023) LEL comparison | Medium | Show OR dominates LEL in augmented CSAD. |
| Vocabulary collapse theorem not provable analytically | Medium | Empirical 30×100 grid; mean-field heuristic. |
| **Agent graph not observable on real data** | **High** | **Three-proxy approach (13F, order-book, social-trading); PINN inverse problem; V_eff as model-free fallback.** |
| **τ_sing threshold instability under flow** | **Medium** | **Z-scores measured against per-iteration distribution; ε-sensitivity sweep.** |
| **BCF functional-form defensibility** | **Medium** | **Report multiple families.** |
| **(NeurIPS-specific) "this is a finance paper in NeurIPS clothing"** | **High (added)** | **Diagnostic-toolkit framing; cite GNN-curvature canon up front; cross-domain Vicsek experiment.** |
| **(NeurIPS-specific) Single-trace τ_sing figure** | **High (added)** | **Multi-seed required; rliable BCa CIs; ROC vs. baselines.** |

---

# Part I — Manuscript-level meta

## I.1 Style notes

- The original `main.tex` uses **REVTeX 4-1** with `aip,reprint,floatfix`, two-column AIP format, numerical superscript citations.
- **For NeurIPS retarget, this must change to NeurIPS 2026 single-column style.**
- No em-dash flourishes used as parenthetical asides.
- No front-loaded numbered contribution list; contributions appear inline.
- Tables 1 and B (notation) consolidate every numeric and symbolic claim.
- Honest scope statement separates solid claims from preliminary; preliminary entries marked with †.

## I.2 Figure inventory

| Filename | Producing experiment | Status | Paper-1 disposition |
|---|---|---|---|
| `agent_graph_curvature.png` | E2 | Done (panels exist) | KEEP — Fig. 1 / D2 |
| `curvature_validation.png` | E2 | Done | KEEP — Fig. 2 |
| `csad_curvature_bridge.png` | E4 | Done (5 panels) | PARTIAL — keep (a)(b)(e); demote (c)(d) to supplementary |
| `veff_collapse.png` | E3 | Done | KEEP — Fig. 4 |
| `pinch_point_evolution.png` | E6 | In progress (50-seed) | KEEP — Fig. 5 (must be multi-seed before submission) |
| `chen2013_validation.png` | E1 | Done | SUPP — calibration sanity check |
| `on_critical.png` | E2 / E3 | Done | SUPP |
| `proof_of_concept.png` | E7 | Done (single seed) | DROP from P1; → P3 |
| `end_to_end_pipeline.png` | E7 / E8 | In progress | DROP from P1; → P3 |
| **NEW** `cross_simulator_generality.png` | D6 (Vicsek) | TODO | ADD (Tier 2) |
| **NEW** `codebook_utilization_diagram.png` | D3 pedagogical | TODO | ADD |

## I.3 What was oversold in the original draft

- "100% recall" or any equivalent precision-recall claim about τ_sing should be qualified to "high recall under specific threshold settings; precision varies; full ROC reported."
- "Live trading with curvature signals" — phrase as paper trading. The original document uses "live" loosely.
- "First formal connection" — true for II.3, but only relative to the specific Gong et al. 2023 / Sandhu et al. 2016 lineage.
- "Solves AI monoculture" — solves no such thing; *quantifies* one mechanism of it.

---

# Part J — Original draft text fragments preserved verbatim

## J.1 Original abstract

> Herding in financial markets is well documented but hard to measure in real time. Standard return-dispersion estimators recover herding signatures only ex post and provide no information about which network sub-structures generate the cluster. We build the geometry on the agent interaction graph rather than the asset graph and read herding off the resulting curvature field. The actionable feature is the pinch point: an edge with strongly negative Ollivier–Ricci curvature whose endpoints lie inside large positive-curvature components. We track the time τ_sing at which pinch-point curvature drops below an adaptive threshold and use it as an early-warning index. Three calibrated agent-based models reproduce canonical stylized facts and provide ground truth. On the agent graph the mean curvature discriminates herding and fragmented regimes with effect size |d|>2. Under O(n) mean-field assumptions we derive an analytical bridge from agent-graph mean curvature to CSAD. The cross-correlation of the two series shows the curvature signal leading CSAD by ~20 steps. A hierarchical tokenizer compresses the curvature field into a low-dimensional state V_eff used as a side-channel for a small forecasting head. The framework is reproducible across eight numbered experiments.

## J.2 Original Section I (Introduction) opening

> Herding behavior in financial markets is widely accepted as a real phenomenon. A large empirical literature has documented herding episodes across markets and asset classes, and agent-based models reproduce the same regimes from microfoundations. Two operational gaps remain.

(Full text in `main.tex`, kept verbatim there; this opening is the one being replaced for the NeurIPS retarget.)

## J.3 Proposition 1 — statement and proof sketch

**Proposition 1 (Curvature–CSAD relation).** Under Assumptions 1 and 2,

CSAD_t = σ_ξ √(2/π) · (1 − κ̄_OR(t))^{1/2} + O(N^{−1/2})

in the regime κ̄_OR(t) ∈ [−1, 1), away from the critical point κ → κ_c.

**Proof sketch.** Under Assumption 1 the order parameter M(t) satisfies M(t) = tanh(κM(t)/T) + O(N^{−1/2}) in the equilibrium limit. The cross-sectional variance under Assumption 2 is Var_i(r_{i,t}) = Var_i(β_i)·M(t)² + σ_ξ². For half-normal |r_{i,t} − r̄_t| this gives CSAD_t = σ_ξ√(2/π)·(1 − M(t)²/M_max²)^{1/2} to leading order. The agent-graph mean curvature in the same equilibrium computes to κ̄_OR = M(t)²/M_max² + O(N^{−1/2}) on the lazy random walk with α = 1/2, by direct evaluation of W₁(m_u, m_v) on aligned spin pairs. Substituting yields the bridge. Breakdown at criticality follows because M(t)²/M_max² → 1 while critical fluctuations make the finite-N correction in σ_ξ non-negligible.

## J.4 Author declarations + reproducibility checklist (current draft)

**Conflict of interest.** None to disclose.
**Author contributions.** Anonymous (anonymous review).
**Data availability.** Code, ABM configuration files, and figure-generation scripts will be released under a permissive license at the repository linked in the camera-ready version. A frozen container hash and per-experiment configuration manifests included in supplementary.

**Reproducibility checklist (REVTeX original).**

1. Claims trace to numbered experiments and Table 1.
2. Theory: Proposition 1 with explicit assumptions; sketch in Appendix A.
3. Code/data released; container hash provided.
4. Compute: single GPU, minutes to a few hours; no hyperparameter tuning beyond reported values.
5. Statistical significance: E2 reports effect size across 200 seeds; E7 single-seed and labeled accordingly; multi-seed replication is the open task.
6. Ethics / dual use: framework is a fragility detector; standard market-impact considerations.
7. License: permissive open-source at camera-ready time.
8. LLM use: assistant for prose editing only; technical content human-authored.

(For NeurIPS retarget, swap to the official NeurIPS 2026 reproducibility checklist format.)

---

# Part K — Reviewer-comment record (the user's collaborator's diagnosis)

The user's collaborator delivered a sharp diagnosis that drives the entire reframe. Recorded here verbatim in summary so it does not get lost as the documents grow.

> "This paper currently reads as financial alpha + physics theorem, not ML. The first three points (curvature as structural alpha; price crashes as downstream of structural geometry; vocabulary collapse as risk-control) all read as **non-CS contributions**. Two-out-of-four reviewers will desk-reject."
>
> "If we want to actually clear NeurIPS, we have to **reframe the entire thing as agent simulation diagnostics**. Highlight that we are *running multi-agent simulators* and finding *better coordination indicators* on them. The title, the phrasing, even the abstract have to change. Equations like 'κ_OR ≈ +0.29' will lose readers immediately."
>
> "Acceptable structure: (1) explain what herding is and why traditional finance can't see it; (2) given current LLM-architecture development, we are running agentic simulations and finding better indicators in them; (3) only then introduce the three pillars, framed in agent-simulation language. The whole tone has to shift toward ML."

This diagnosis is the spine of the 3-paper split: P1 is exactly the *agent-simulation diagnostic toolkit* paper that survives the NeurIPS desk-screen, P2 is the BCF / behavioral-complexity paper, P3 is the curvature-conditioned forecasting paper.

---
*End of Pool. Companion file: `Original_GeomHerd_Pool_ZH.md`.*
