# geom-herd-traders

**GeomHerd** — quantifying herding-induced trading decisions in multi-agent markets using **graph Ricci curvature**, **phase-transition geometry**, and **neural tokenization**.

> From herding propensity to singularity: a geometric and neural pipeline to detect, measure, and forecast how herding shapes every trading decision in a multi-agent secondary market.

---

## Manuscript and repository

**Manuscript title**

> Measuring the Unmeasurable: Geometric Quantification of Herding Effects on Multi-Agent Trading Decisions via Ricci Curvature, Phase Transition Detection, and Neural Tokenization

**Short title (headers)**

> Geometric Quantification of Herding in Multi-Agent Markets

| Item | Detail |
|------|--------|
| This repository | `geom-herd-traders` |
| Planned / paper code layout | `geom-herd` (see tree below) |
| Tagline | *From herding propensity to singularity — a geometric + neural pipeline that detects, measures, and forecasts the impact of herding on every trading decision in a multi-agent secondary market.* |

**Submission framing.** The material below doubles as an executable blueprint targeting venues such as **NeurIPS**; an extended submission-oriented write-up is preserved in [NeurIPS research plan (extended)](#neurips-research-plan-extended).

---

## Table of contents

- [Manuscript and repository](#manuscript-and-repository)
- [Research narrative](#research-narrative)
- [Mathematical framework (overview)](#mathematical-framework-overview)
- [Implementation overview](#implementation-overview)
- [Risk mitigation](#risk-mitigation)
- [Methodology: modules 1–8](#methodology-modules-18)
- [Equation quick reference](#equation-quick-reference)
- [References](#references)
- [NeurIPS research plan (extended)](#neurips-research-plan-extended)
- [License](#license)

---

## Research narrative

### 1. What We Want to Prove

**Core thesis.** In secondary (equity) markets populated by heterogeneous agents, individual trading decisions are systematically distorted by herding — the tendency to imitate peers rather than act on private information. We aim to:

1. **Detect** the presence and onset of herding using intrinsic geometric signals (Ollivier-Ricci curvature) on the agent interaction graph — not just on the stock correlation graph (which is an emergent, downstream object).
2. **Measure** the magnitude and asymmetry of the herding effect on each agent's trading decision, connecting microscopic asymmetry (different buy/sell probabilities in bull vs. bear markets, per Chen et al.) to mesoscopic graph curvature and macroscopic return dispersion (CSAD).
3. **Quantify** the critical threshold κ_c (herding propensity) at which the system transitions from stable to fragile, manifested simultaneously as a curvature singularity (neckpinch), a vocabulary collapse in the tokenized price series, and a dimensional drop in the price manifold.
4. **Forecast** the consequences — either predicting future price series via curvature-conditioned autoregressive generation, or iteratively evolving the Ricci flow to detect the singularity pinch point before the market cascade materialises.

### 2. Why This Matters

Traditional herding detection (CSSD, CSAD models of Christie & Huang 1995, Chang et al. 2000) measures herding statistically — it regresses cross-sectional return dispersion against squared market returns and checks for a negative γ₂ coefficient. This is a post-hoc, aggregate, linear test. It cannot:

- Tell you *which agents* are herding or *when* herding begins to form
- Predict *where* the next cascade will originate
- Distinguish between herding that is harmless (subcritical) and herding that will cascade (supercritical)
- Provide an early-warning *before* the effect appears in returns

Our geometric approach measures herding at the structural level — in the topology of who-follows-whom — rather than in the statistical shadow it casts on returns. Curvature gives edge-level, real-time, causal information. A recent paper (Li et al., 2023, Economic Modelling) showed that adding a Laplacian-energy-like topological measure to CSAD significantly improves herding detection, confirming that network structure matters. We go much further: we use the full Ricci curvature and its flow dynamics, not just a single topological scalar.

### 3. What Exists — Literature Landscape

#### 3.1 Empirical herding measurement

- **Christie & Huang (1995)**: CSSD model — herding during extreme returns.
- **Chang, Cheng & Khorana (2000)**: CSAD model — nonlinear (quadratic) relationship between return dispersion and market return. Negative γ₂ indicates herding. The standard tool for 25 years.
- **Chiang & Zheng (2010)**: Extended CSAD to international markets, showing herding contagion across borders.
- **Hwang & Salmon (2001, 2004)**: HS model — uses cross-sectional dispersion of CAPM betas as herding indicator. Captures time-varying herding intensity.
- **Li, Wang & He (2023, Economic Modelling)**: Modified CSAD with Laplacian-energy-like network topological measure. Showed tighter network structure → more herding. First to connect network topology to CSAD. **Key precursor to our work.**
- **Nguyen & Crane (2025, PLOS ONE)**: Herding at community (subset) level across stocks, ETFs, crypto — first to examine herding within network communities.
- **ASEAN BiLSTM study (2025, ScienceDirect)**: Used BiLSTM to predict future CSAD values from historical patterns — first ML-based herding forecasting.

#### 3.2 ABM with herding mechanics

- **Chen, Zheng & Tan (PLOS ONE, 2013)**: ABM with asymmetric trading (P_trade^bull ≠ P_trade^bear) and asymmetric herding (D^bull ≠ D^bear). Reproduced leverage/anti-leverage effects across 6 markets. Key parameters calibrated from data.
- **Chen, Tan & Zheng (Sci. Reports, 2015)**: Multi-level herding (stock/sector/market). Reproduced sector structure and volatility clustering.
- **Cividino, Westphal & Sornette (Phys. Rev. Research, 2023)**: O(n) vector model for multi-asset herding. Three regimes (subcritical/critical/supercritical). The cascade mechanism: cautious fundamentalist rebalancing transmits contagion.
- **Cont & Bouchaud (Macroecon. Dynamics, 2000)**: Random graph model — cluster-size distribution → return distribution.
- **Alfarano, Lux & Wagner (Comput. Econ., 2005)**: Estimation of asymmetric herding model with closed-form return distribution.
- **Hansen & Lee (Fed FEDS, 2025)**: LLM agents make more rational decisions than humans in herding experiments, relying more on private information. But model monoculture may create new synchronised herding.

#### 3.3 Ricci curvature on financial networks

- **Sandhu, Georgiou & Tannenbaum (Science Advances, 2016)**: OR curvature spikes during crises. Foundation paper.
- **Srinivasan (arXiv:2510.15942, 2025)**: Ricci flow + neckpinch surgery on NASDAQ-100. Hierarchical sector clusters from geometric flow.
- **Samal et al. (Royal Soc. Open Sci., 2021)**: Four Ricci curvatures compared. Forman-Ricci correlates highest with volatility indices.
- **Masum et al. (IEEE Access, 2026)**: Neuro Ricci Flow — Neural ODE learning Ricci flow dynamics for flash crash prediction. 100% recall. **Most directly competing work.** Limitation: no agent-based micro-foundation; no explanation of *why* curvature changes (we explain: it's herding).

#### 3.4 Neural tokenization and foundation models for finance

- **Kronos (Shi et al., arXiv:2508.02739, 2025)**: K-line VQ-VAE tokenizer + autoregressive Transformer. +93% RankIC. Open-source.
- **GNRF (Chen et al., ICLR 2025)**: Curvature-aware continuous-depth GNN. Feature evolution guided by Ricci curvature.
- **ARGNN (arXiv:2508.02600, 2026)**: Adaptive Riemannian GNN with learned metric field.
- **PIORF (Yu et al., ICLR 2025)**: Physics-informed OR flow for mesh GNN rewiring.
- **Baptista et al. (Scientific Reports, 2024)**: DNN training as Ricci flow — more negative Ricci coefficient → better generalisation.
- **Hehl et al. (arXiv:2509.22362, 2025)**: Neural feature geometry evolves as discrete Ricci flow (rigorous, local version).

#### 3.5 Multi-agent financial systems with LLMs

- **TradingAgents (Xiao et al., arXiv:2412.20138, 2025)**: Multi-agent LLM trading framework with game-theoretic collaboration.
- **QuantAgents (EMNLP 2025)**: Four-agent financial system with meetings and multi-modal signals.
- **Dou et al. (2025)**: RL algorithms collusion vs. herding — distinct mechanisms.

### 4. The Gap — What Nobody Has Done

| Gap | Why it matters |
|---|---|
| No Ricci curvature on the **agent interaction graph** (only on stock correlation graph) | Stock correlation graph is an emergent shadow; agent graph is the causal structure |
| No connection between **CSAD herding measure** and **graph curvature** | CSAD is the standard metric; showing curvature explains/predicts CSAD bridges two literatures |
| No **tokenization of agent actions** jointly with price series | Missing the micro→macro link |
| No **geometric phase transition formalization** linking κ_c to curvature singularity, vocabulary collapse, and dimensional drop simultaneously | Each observed in isolation; unification is the theory |
| No **curvature-aware RL agents** that can detect and exit herding clusters | Agents are curvature-blind in all existing ABMs |
| No **forecasting** of herding onset via Ricci flow iteration toward singularity | Ricci flow has been used retrospectively, never prospectively |
| The **Li et al. (2023) network-augmented CSAD** uses only static Laplacian energy, not the full dynamic Ricci flow | We provide the natural geometric extension of their insight |

### 5. Our Proposal — Five Contributions

**C1. Geometric herding measurement.** We show that Ollivier-Ricci curvature on the agent interaction graph is a real-time, edge-level measure of herding intensity, and that it predicts CSAD before CSAD itself moves. We formalise: κ̄_OR(G_agent) is monotonically increasing in herding propensity κ, with a sharp transition at κ_c.

**C2. Bridge between CSAD and curvature.** We derive an analytical relationship: under mean-field assumptions, CSAD_t ≈ f(κ̄_OR(t), Var_κ(t)), where f is a decreasing function of mean curvature. This means curvature *explains* cross-sectional return dispersion geometrically.

**C3. Joint tokenization for micro→macro mapping.** Kronos-style VQ-VAE on both price K-lines and agent action summaries. The effective vocabulary V_eff collapses at the phase transition — a measurable, information-theoretic signature of herding.

**C4. Ricci flow as prospective early warning.** Instead of computing curvature at one snapshot, we *iterate* the Ricci flow forward and measure how quickly neckpinch singularities form. Faster singularity formation → closer to the critical point. This gives a forecast horizon: "at current herding intensity, a cascade is N flow-iterations away."

**C5. Curvature-conditioned forecasting.** An autoregressive Transformer trained on token sequences with curvature side-channel produces better price forecasts and can generate counterfactual scenarios: "what would prices look like if herding doubled?"

### 6. Innovation Summary

| What | Traditional approach | Our approach | Why better |
|---|---|---|---|
| Herding detection | CSAD regression on returns | OR curvature on agent graph | Causal, edge-level, real-time |
| Phase transition | Parameter sweep in simulation | Neckpinch singularity detection via Ricci flow | Computable early warning |
| Forecasting | GARCH, LSTM on returns | Curvature-conditioned token Transformer | Regime-aware, geometric |
| Network topology | Laplacian energy (static scalar) | Full Ricci curvature distribution + flow dynamics | Rich, dynamic, hierarchical |
| Agent awareness | Curvature-blind | Curvature as RL observation | Agents can exit herding clusters |

---

## Mathematical framework (overview)

### ABM formulation (see Module 1)

*[Full mathematical derivation as in the Methodology document, Module 1: O(n) Hamiltonian, Metropolis transition, asymmetric trading/herding, multi-level herding, mean-field critical point κ_c = n/(βN), cascade mechanism via fundamentalist rebalancing.]*

### Geometric measurement (see Module 2)

*[Full derivation as in Methodology Module 2: probability measures, Wasserstein distance, OR curvature, Ricci flow, neckpinch surgery. Extended with:]*

**New: CSAD-curvature bridge.** Define CSAD_t = (1/N) Σ_i |r_{i,t} - r_{m,t}|. Under the ABM, when agents herd (high κ), their returns become correlated, so CSAD decreases. Meanwhile, OR curvature on the agent graph increases (tighter clusters). In mean-field:

```
CSAD_t ≈ σ_ε × √(1 - κ̄_OR(t))
```

where σ_ε is the idiosyncratic noise level. This monotonically decreasing relationship means curvature and CSAD are mirror images — but curvature is measurable *before* the returns realise.

**New: Ricci flow speed as early warning.** Define the singularity formation time:

```
τ_sing(t) = inf{s > 0 : ∃(x,y) with κ_OR^{(s)}(x,y) = 0 and w^{(s)}(x,y) > μ_w + 2σ_w}
```

starting from graph G_t. A decreasing τ_sing over successive windows signals approaching criticality.

### Tokenization and vocabulary collapse (see Module 3)

*[Full VQ-VAE formulation as in Methodology Module 3. Extended with:]*

**New: V_eff as herding index.** We propose V_eff(t) as a complementary herding measure:

```
V_eff(t) = exp(H(p_t))   where H(p) = -Σ_k p_k log p_k
```

When V_eff drops sharply (fewer distinct tokens needed to describe market behavior), herding is intense. Unlike CSAD (which requires cross-sectional return data), V_eff works on a single asset's price series — it detects herding via the *homogenisation of price patterns*.

### Neural backbone (see Modules 4–6)

*[Full formulations as in Methodology Modules 4-6: autoregressive Transformer with geometry conditioning, GNRF on agent graph, PINN for mean-field SDE.]*

### MARL with curvature awareness (see Module 7)

*[Full formulation as in Methodology Module 7.]*

---

## Implementation overview

### Planned repository layout

```
geom-herd/
├── README.md
├── requirements.txt
├── configs/                    # Hydra configs
│   ├── base.yaml
│   ├── abm/                    # ABM parameter configs
│   ├── geometry/               # Curvature pipeline configs
│   ├── tokenizer/              # VQ-VAE configs
│   ├── neural/                 # Transformer/GNRF/PINN configs
│   └── experiments/            # Experiment sweep configs
├── geom_herd/
│   ├── abm/
│   │   ├── engine.py           # Main simulation loop (Algorithm 1)
│   │   ├── agents/
│   │   │   ├── fundamentalist.py
│   │   │   ├── noise_trader.py  # O(n) vector + asymmetric trading
│   │   │   ├── opportunist.py
│   │   │   └── market_maker.py
│   │   ├── market.py           # Price formation + clearing
│   │   ├── graph.py            # Dynamic social network
│   │   └── calibration.py      # Empirical parameter estimation
│   ├── geometry/
│   │   ├── curvature.py        # OR curvature computation
│   │   ├── ricci_flow.py       # Flow + surgery + singularity timing
│   │   ├── dimension.py        # Intrinsic dimension (MLE)
│   │   ├── csad_bridge.py      # CSAD ↔ curvature relationship
│   │   └── metrics.py          # Aggregate fragility metrics
│   ├── tokenizer/
│   │   ├── hierarchical_vq.py  # Price VQ-VAE (coarse + fine)
│   │   ├── action_tokenizer.py # Agent action summary tokenizer
│   │   ├── joint_sequence.py   # Interleaved token builder
│   │   └── vocab_collapse.py   # V_eff measurement
│   ├── neural/
│   │   ├── transformer.py      # Autoregressive predictor
│   │   ├── gnrf.py             # Graph Neural Ricci Flow
│   │   ├── pinn.py             # Mean-field SDE solver
│   │   └── marl.py             # Curvature-aware PPO
│   └── utils/
│       ├── data.py             # Data loaders
│       ├── visualization.py    # Plotting
│       └── evaluation.py       # Metrics (RankIC, AUC, etc.)
├── experiments/
│   ├── 01_phase_transition.py
│   ├── 02_csad_curvature_bridge.py
│   ├── 03_early_warning.py
│   ├── 04_forecasting.py
│   ├── 05_marl_ablation.py
│   ├── 06_real_data.py
│   └── 07_vocab_collapse.py
├── notebooks/
│   ├── demo_abm.ipynb
│   ├── demo_curvature.ipynb
│   └── demo_tokenizer.ipynb
├── scripts/
│   ├── train_tokenizer.sh
│   ├── train_transformer.sh
│   └── run_sweep.sh
└── tests/
    ├── test_abm.py
    ├── test_curvature.py
    └── test_tokenizer.py
```

### Dependencies

```
# Core scientific
numpy>=1.24
scipy>=1.11
jax[cuda]>=0.4.20           # GPU-vectorised ABM
networkx>=3.0

# Geometry
GraphRicciCurvature>=0.5.3   # OR/Forman curvature + Ricci flow + community detection
scikit-learn>=1.3            # Nearest neighbours for intrinsic dimension

# Neural
torch>=2.1
vector-quantize-pytorch>=1.14  # VQ-VAE (lucidrains)
torchdiffeq>=0.2.3           # Neural ODE for GNRF
transformers>=4.35
deepxde>=1.10                # PINN framework

# RL
stable-baselines3>=2.2       # PPO for MARL
gymnasium>=0.29

# Infrastructure
hydra-core>=1.3              # Config management
wandb>=0.16                  # Experiment tracking
pandas>=2.0
matplotlib>=3.8
seaborn>=0.13
```

### Pseudocode (algorithms 8–9)

*[Algorithms 1-7 as in the Methodology document, plus:]*

```
ALGORITHM 8: CSAD-Curvature Bridge Validation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  ABM simulations at various κ values
Output: Empirical relationship between CSAD and κ̄_OR

1.  FOR each κ in {0.3, 0.4, ..., 3.0}:
    FOR trial = 1 to 100:
      P, A, G ← ABM.simulate(κ, T=5000, N=500, n=4)

      // Compute CSAD (standard herding measure)
      For each t:
        CSAD(t) ← (1/n) Σ_k |r_k(t) - r̄(t)|
      CSAD_mean ← mean(CSAD)

      // Compute curvature (our measure)
      κ̄_OR ← mean curvature of G[-1]

      Store (κ, CSAD_mean, κ̄_OR)

2.  FIT regression: CSAD = a × (1 - κ̄_OR)^b + c
    Test: R² > 0.8 validates the bridge

3.  TIMING TEST:
    For sliding windows (t, t+W):
      Compute κ̄_OR at time t
      Compute CSAD at time t+Δ (Δ = 1, 5, 10, 20)
      Granger-test: does κ̄_OR predict CSAD?
    Expected: curvature leads CSAD by 5-20 steps
```

```
ALGORITHM 9: Singularity Timing Forecast
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  Current agent graph G_t
Output: Estimated time-to-singularity τ_sing

1.  G_flow ← copy(G_t)

2.  FOR s = 1 to S_max:
      Compute OR curvature on G_flow
      Update weights: w(e) ← w(e) × (1 - ε × κ_OR(e))

      // Check for neckpinch
      E_neck ← edges with |κ| < ε_neck AND w > μ_w + 2σ_w
      IF E_neck is non-empty:
        τ_sing ← s
        RETURN τ_sing

3.  RETURN S_max  (no singularity detected — safe regime)

// Interpretation:
// τ_sing < 10: CRITICAL — cascade imminent
// τ_sing ∈ [10, 30]: WARNING — approaching phase transition
// τ_sing > 30: SAFE — subcritical regime
```

### Experiment suite

| # | Experiment | Goal | Key metric |
|---|---|---|---|
| 1 | Phase transition sweep | Show all observables transition at κ_c | Inflection point alignment |
| 2 | CSAD-curvature bridge | Validate that curvature explains CSAD | R², Granger causality p-value |
| 3 | Early warning benchmark | Compare curvature vs CSAD vs LPPLS vs volatility | AUC at 10/20/50 step lead |
| 4 | Forecasting | Price prediction with/without curvature conditioning | RankIC, MAE, directional accuracy |
| 5 | MARL ablation | Curvature-aware vs curvature-blind agents | Sharpe, cascade participation rate |
| 6 | Real data validation | Apply to S&P 500, NASDAQ, Shanghai | Reproduce Sandhu et al. + improve |
| 7 | Vocabulary collapse | Measure V_eff(κ) curve | Sharpness of transition |
| 8 | Singularity timing | Predict cascade onset via τ_sing | Precision/recall at different horizons |

### Milestone timeline

| Week | Phase | Deliverable |
|---|---|---|
| 1-3 | ABM engine + calibration | Validated ABM reproducing stylized facts + Chen et al. leverage effects |
| 2-4 | Geometric pipeline | Curvature computation + Ricci flow + surgery on agent graph |
| 3-4 | CSAD bridge | Experiment 2: empirical validation of curvature-CSAD relationship |
| 3-5 | Tokenizer | Trained VQ-VAE + V_eff measurements |
| 4-7 | Neural backbone | Transformer + GNRF + PINN trained |
| 5-7 | MARL | Curvature-aware agent policies |
| 5-8 | Full experiment suite | All 8 experiments complete with ablations |
| 7-9 | Real data | S&P 500 + NASDAQ validation |
| 8-10 | Paper | Camera-ready manuscript |

---

## Risk mitigation

| Risk | Mitigation |
|---|---|
| Masum et al. (2026) too similar | We have ABM micro-foundation (they don't); we explain *why* curvature changes; we have tokenization + MARL |
| Phase transition too smooth | Use Forman-Ricci (faster, more sensitive per Samal et al.) alongside OR; increase N |
| CSAD-curvature bridge not tight | Frame as strong empirical regularity rather than theorem; show R² > 0.8 |
| Reviewers want real data | Experiment 6 dedicated; calibrate ABM to real markets; reproduce Sandhu et al. |
| GNRF doesn't scale | Use PIORF rewiring (cheaper) or Forman curvature (O(E) vs O(E×BFS)) |
| Li et al. (2023) comparison | Show our Ricci curvature dominates their Laplacian energy in CSAD improvement |
---

## Methodology: modules 1–8

The following sections contain full mathematical deductions, pseudocode, and coding plans (single source of truth for implementation detail).

## Module 1: ABM Simulator Engine

### 1.1 Mathematical Formulation

**Market clearing and price formation.** Consider N agents trading n risky assets. At each discrete time step t, the log-return of asset k is determined by excess demand:

```
r_k(t) = ln P_k(t) - ln P_k(t-1) = (1/λ_k) × D_k(t) / N
```

where λ_k is a market depth (liquidity) parameter for asset k, and the excess demand D_k(t) = N_{buy,k}(t) - N_{sell,k}(t).

**Agent taxonomy and decision rules.**

**(a) Fundamentalists.** Agent i with CARA utility U(W) = -exp(-γ_i W) maximises expected utility of next-period wealth. Given perceived fundamental value F_k(t) for asset k, the optimal demand for asset k is:

```
q_k^{fund}(t) = (F_k(t) - P_k(t)) / (γ_i × σ_k²(t))
```

where γ_i is absolute risk aversion and σ_k²(t) is the estimated variance of asset k's return. Fundamentalists rebalance portfolios toward target weights w_k* = F_k / Σ_j F_j. The rebalancing trigger fires when |w_k(t) - w_k*| > δ (a tolerance parameter).

**Derivation of the cascade mechanism** (from Cividino et al.): When noise traders herd into asset k, P_k rises, so w_k(t) > w_k*. The fundamentalist sells asset k and buys assets j ≠ k in proportion to the imbalance:

```
Δq_j^{rebal}(t) = (W_i(t) / P_j(t)) × (w_j* - w_j(t))
```

This additional buying pressure on assets j pushes their prices up, which in turn causes noise traders watching those assets to enter. The cascade condition: the aggregate rebalancing flow Σ_i Δq_j^{rebal} must exceed a threshold to trigger momentum following in noise traders watching asset j.

**(b) Noise traders — O(n) vector model.** Each noise trader i maintains an opinion vector σ_i ∈ S^{n-1} (unit sphere in ℝⁿ), representing relative investment preference across n assets. The energy function (Hamiltonian):

```
H({σ}) = -κ Σ_{⟨i,j⟩∈E(G)} σ_i · σ_j  -  Σ_i h_i · σ_i
```

where κ ≥ 0 is the herding propensity (coupling constant), G is the social interaction graph, and h_i is a local external field incorporating momentum signal and fundamental anchor:

```
h_i,k = α_mom × r_k(t-1) + α_fund × (F_k - P_k) / P_k
```

**Transition probabilities (rejection-free, Cividino).** At each step, noise trader i proposes a new opinion σ_i' drawn uniformly on S^{n-1}. The acceptance probability uses a Metropolis-like rule but made rejection-free via the Bortz-Kalos-Lebowitz (BKL) algorithm:

```
P(σ_i → σ_i') = min(1, exp(-β ΔH_i))
```

where ΔH_i = H(σ_i') - H(σ_i) = -κ Σ_{j∈N(i)} (σ_i' - σ_i) · σ_j - (h_i · (σ_i' - σ_i)).

For efficiency, define the local field felt by agent i:

```
m_i = κ Σ_{j∈N(i)} σ_j + h_i
```

Then ΔH_i = -m_i · (σ_i' - σ_i), and the acceptance depends only on the projection of the proposal onto the local field direction.

**Investment decision from opinion.** Agent i's demand for asset k:

```
q_k^{noise}(t) = Q_i × σ_{i,k}(t) × |σ_{i,k}(t)|^{η-1}
```

where Q_i is a scale factor (proportional to wealth or position limit) and η > 1 amplifies strong opinions.

**(c) Asymmetric trading (Chen et al.).** The probability that agent i trades at time t depends on the market regime:

```
P_trade,i(t) = P_trade^{bull}  if  r_market(t-1) > 0
             = P_trade^{bear}  if  r_market(t-1) ≤ 0
```

where r_market = (1/n) Σ_k r_k is the equally weighted market return. The asymmetry ratio:

```
A_trade = P_trade^{bull} / P_trade^{bear}
```

is calibrated from empirical data. Similarly, the herding degree D is asymmetric:

```
D^{bull} ≠ D^{bear},   A_herd = D^{bull} / D^{bear}
```

**(d) Multi-level herding.** Following Chen et al. (2015), agent i's effective opinion incorporates three levels:

```
σ_i^{eff}(t) = w_stock × σ_i^{stock}(t) + w_sector × σ_i^{sector}(t) + w_market × σ_i^{market}(t)
```

where σ_i^{stock} is the individual stock-level opinion (from the O(n) model above), σ_i^{sector} is the average opinion in agent i's sector group, and σ_i^{market} is the market-wide average opinion. The weights sum to 1 and control the relative influence of each herding level.

**(e) Mean-field critical point derivation.** In the mean-field approximation (fully connected graph, z = N-1 ≈ N), the average magnetization m = ⟨σ_i⟩ satisfies the self-consistency equation:

```
m = ∫_{S^{n-1}} σ × exp(β × κ × N × m · σ) dσ  /  ∫_{S^{n-1}} exp(β × κ × N × m · σ) dσ
```

By symmetry, m = m × ê for some unit vector ê, and |m| satisfies:

```
|m| = I_{n/2}(β κ N |m|) / I_{n/2-1}(β κ N |m|)
```

where I_ν is the modified Bessel function of the first kind. This has a nontrivial solution (|m| > 0, i.e., herding) when:

```
β κ N > n    ⟹    κ_c = n / (β N)
```

For fixed β and large N, this gives κ_c → 0, meaning even weak herding can cause phase transition in large markets. The practical implication: monitor κ̂(t) (estimated herding propensity) relative to κ_c.


### 1.2 Pseudocode

```
ALGORITHM 1: ABM Simulation Engine
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input: N agents, n assets, T timesteps, params (κ, β, γ, α_mom, α_fund, δ, η, ...)
Output: Price series P[T,n], Agent actions A[T,N,n], Graph snapshots G[T]

1.  INITIALISE:
    P[0] ← fundamental values F
    G[0] ← Watts-Strogatz small-world graph (N nodes, degree k₀, rewiring prob p₀)
    For each agent i:
      type[i] ← sample from {Fund, Noise, Opp, MM} with probs (p_f, p_n, p_o, p_m)
      σ_i[0] ← uniform sample on S^{n-1}       // for noise traders
      wealth[i] ← initial endowment
      z_i ← ZSM index ~ Beta(α_z, β_z)

2.  FOR t = 1 to T:

    2a. COMPUTE market state:
        r_market ← mean(log(P[t-1]) - log(P[t-2]))   // skip at t=1
        regime ← "bull" if r_market > 0 else "bear"
        F[t] ← update fundamental values (mean-reverting OU process)

    2b. FUNDAMENTALIST decisions:
        For each fundamentalist i:
          w_k(t) ← portfolio weights
          If max_k |w_k - w_k*| > δ:
            q_k[i,t] ← rebalancing demand (Eq from 1.1a)
          Else:
            q_k[i,t] ← (F_k - P_k[t-1]) / (γ_i σ_k²)

    2c. NOISE TRADER decisions (O(n) model):
        For each noise trader i:
          m_i ← κ × Σ_{j∈N_G(i)} σ_j + h_i(t)      // local field
          σ_i' ← propose new opinion on S^{n-1}
          ΔH ← -m_i · (σ_i' - σ_i[t-1])
          If uniform() < min(1, exp(-β × ΔH)):
            σ_i[t] ← σ_i'
          Else:
            σ_i[t] ← σ_i[t-1]

          // Asymmetric trading
          p_trade ← P_trade^{regime}
          If uniform() < p_trade:
            q_k[i,t] ← Q_i × σ_{i,k}[t] × |σ_{i,k}[t]|^{η-1}
          Else:
            q_k[i,t] ← 0

    2d. MARKET CLEARING:
        D_k[t] ← Σ_i q_k[i,t]                        // excess demand
        r_k[t] ← D_k[t] / (λ_k × N)
        P_k[t] ← P_k[t-1] × exp(r_k[t])

    2e. UPDATE GRAPH:
        For each pair (i,j) that co-traded (same direction, same asset):
          G[t].increase_weight(i, j, Δw)
        With probability p_rewire:
          Rewire low-weight edges randomly

    2f. RECORD:
        A[t] ← agent decisions
        G_snapshot[t] ← copy of G[t]

3.  RETURN P, A, G_snapshots
```


### 1.3 Coding Plan

**Directory structure:**

```
geom_abm/
├── abm/
│   ├── __init__.py
│   ├── engine.py          # Main simulation loop (Alg 1)
│   ├── agents/
│   │   ├── base.py        # Abstract Agent class
│   │   ├── fundamentalist.py
│   │   ├── noise_trader.py  # O(n) vector model
│   │   ├── opportunist.py
│   │   └── market_maker.py
│   ├── market.py          # Price formation, clearing
│   ├── graph.py           # Dynamic social network
│   └── calibration.py     # Parameter estimation from real data
├── geometry/
│   ├── __init__.py
│   ├── curvature.py       # OR curvature wrapper
│   ├── ricci_flow.py      # Flow + surgery
│   ├── dimension.py       # Intrinsic dimension estimator
│   └── metrics.py         # Aggregate geometric metrics
├── tokenizer/
│   ├── __init__.py
│   ├── vq_vae.py          # Hierarchical VQ-VAE
│   ├── action_tokenizer.py
│   └── joint_tokenizer.py
├── neural/
│   ├── __init__.py
│   ├── transformer.py     # Autoregressive predictor
│   ├── gnrf.py            # Graph Neural Ricci Flow
│   ├── pinn.py            # Mean-field SDE solver
│   └── marl.py            # Curvature-aware RL agents
├── experiments/
│   ├── phase_transition.py
│   ├── early_warning.py
│   ├── forecasting.py
│   ├── marl_ablation.py
│   └── real_data.py
├── configs/
│   ├── base.yaml
│   ├── sp500.yaml
│   └── nasdaq.yaml
└── requirements.txt
```

**Core dependencies:**

```
# requirements.txt
numpy>=1.24
jax[cuda]>=0.4.20        # GPU-vectorised ABM
networkx>=3.0
GraphRicciCurvature>=0.5  # OR curvature + Ricci flow
torch>=2.1
vector-quantize-pytorch   # VQ-VAE (lucidrains)
transformers>=4.35
deepxde>=1.10             # PINN
stable-baselines3>=2.0    # MARL
hydra-core>=1.3           # Config management
wandb                     # Experiment tracking
```

**Key implementation details for `noise_trader.py`:**

```python
import jax
import jax.numpy as jnp
from jax import random

def sample_sphere(key, n):
    """Sample uniformly from S^{n-1}."""
    x = random.normal(key, shape=(n,))
    return x / jnp.linalg.norm(x)

def compute_local_field(sigma_i, neighbors_sigma, kappa, h_i):
    """m_i = κ Σ_j σ_j + h_i"""
    return kappa * jnp.sum(neighbors_sigma, axis=0) + h_i

def metropolis_step(key, sigma_old, local_field, beta):
    """Rejection-free O(n) spin update."""
    k1, k2 = random.split(key)
    sigma_new = sample_sphere(k1, sigma_old.shape[0])
    delta_H = -jnp.dot(local_field, sigma_new - sigma_old)
    accept_prob = jnp.minimum(1.0, jnp.exp(-beta * delta_H))
    accept = random.uniform(k2) < accept_prob
    return jnp.where(accept, sigma_new, sigma_old)

# Vectorise across all noise traders using jax.vmap
batch_metropolis = jax.vmap(metropolis_step, in_axes=(0, 0, 0, None))
```

---

## Module 2: Geometric Measurement Pipeline

### 2.1 Mathematical Deduction — Ollivier-Ricci Curvature Computation

**Step 1: Construct probability measures.** For node x in weighted graph G = (V, E, w), define the α-lazy random walk measure:

```
μ_x(v) = { α                           if v = x
          { (1-α) × w(x,v) / W_x       if v ∈ N(x)
          { 0                           otherwise
```

where W_x = Σ_{u∈N(x)} w(x,u) is the total edge weight from x, and α ∈ [0,1] is the laziness (typically 0.5).

**Step 2: Wasserstein distance.** The W₁ distance between μ_x and μ_y is the optimal transport cost:

```
W₁(μ_x, μ_y) = min_{π∈Π(μ_x,μ_y)} Σ_{u,v} π(u,v) × d(u,v)
```

where Π(μ_x, μ_y) is the set of joint distributions with marginals μ_x, μ_y, and d(u,v) is the shortest path distance in G. This is a linear program solvable via the network simplex or Sinkhorn algorithm.

**Step 3: Curvature.** The Ollivier-Ricci curvature of edge (x,y):

```
κ_OR(x,y) = 1 - W₁(μ_x, μ_y) / d(x,y)
```

**Interpretation for our ABM:**
- κ_OR(i,j) > 0: agents i,j are in a tight herding cluster (their neighborhoods overlap significantly → cheap transport)
- κ_OR(i,j) < 0: agents i,j are bridge nodes between different clusters
- κ_OR(i,j) ≈ 0: transitional geometry (potential neckpinch site)

**Step 4: Ricci flow iteration.** Update edge weights to smooth curvature:

```
w^{(s+1)}(x,y) = w^{(s)}(x,y) × (1 - ε × κ_OR^{(s)}(x,y))
```

After each iteration, recompute all curvatures (they change because the metric changed). Converges when max_e |κ_OR^{(s+1)}(e) - κ_OR^{(s)}(e)| < δ_conv.

**Step 5: Neckpinch detection and surgery.** After S iterations, identify surgery candidates:

```
E_surgery = { (x,y) ∈ E : |κ_OR(x,y)| < ε_neck  AND  w(x,y) > μ_w + 2σ_w }
```

where μ_w, σ_w are the mean and std of edge weights. Remove edges in E_surgery to decompose G into connected components. Each component is a herding cluster.

**Step 6: Aggregate fragility metrics.**

```
κ̄(t) = (1/|E|) Σ_{(x,y)∈E} κ_OR(x,y)         // mean curvature
Var_κ(t) = (1/|E|) Σ_{(x,y)∈E} (κ_OR(x,y) - κ̄)²   // curvature dispersion
C(t) = number of clusters after surgery
d_int(t) = MLE intrinsic dimension estimator       // Facco et al. (2017)
```

**Theorem (curvature-phase transition link, to be proven):** Let G(κ) be the agent interaction graph generated by the O(n) ABM at herding propensity κ. Then:

```
κ̄_OR(G(κ)) is monotonically increasing in κ, with:
  lim_{κ→0} κ̄_OR = κ̄_OR(Erdős-Rényi)     // baseline random graph
  lim_{κ→∞} κ̄_OR → 1 - 1/N                 // nearly complete clustering
```

and the derivative dκ̄_OR/dκ has a maximum at κ = κ_c (the phase transition), detectable as an inflection point.


### 2.2 Pseudocode

```
ALGORITHM 2: Geometric Measurement Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  Agent graph G_t, stock correlation matrix C_t
Output: Curvature metrics, cluster decomposition, dimension

1.  CURVATURE COMPUTATION:
    For each edge (x,y) in G_t:
      μ_x ← build_lazy_measure(G_t, x, α=0.5)
      μ_y ← build_lazy_measure(G_t, y, α=0.5)
      d_xy ← shortest_path(G_t, x, y)
      W1 ← wasserstein_1(μ_x, μ_y, distance_matrix)
      κ_OR(x,y) ← 1 - W1 / d_xy

2.  RICCI FLOW WITH SURGERY:
    G_flow ← copy(G_t)
    For s = 1 to S_max:
      For each edge (x,y) in G_flow:
        recompute κ_OR(x,y) on G_flow
        w(x,y) ← w(x,y) × (1 - ε × κ_OR(x,y))
      If s mod S_check == 0:
        // Check for neckpinch
        E_neck ← {(x,y) : |κ(x,y)| < ε_neck AND w(x,y) > μ_w + 2σ_w}
        If E_neck is non-empty:
          G_flow.remove_edges(E_neck)
          clusters ← connected_components(G_flow)
          RECORD surgery event at iteration s

3.  AGGREGATE METRICS:
    κ̄ ← mean of all edge curvatures
    Var_κ ← variance of edge curvatures
    C ← number of clusters from surgery
    d_int ← intrinsic_dimension_MLE(price_vectors)

4.  RETURN {κ̄, Var_κ, C, d_int, curvature_distribution, cluster_labels}
```


### 2.3 Coding Plan

```python
# geometry/curvature.py
import networkx as nx
from GraphRicciCurvature.OllivierRicci import OllivierRicci

class CurvaturePipeline:
    def __init__(self, alpha=0.5, method="OTD"):
        self.alpha = alpha
        self.method = method  # "OTD" (exact) or "Sinkhorn" (approx)

    def compute(self, G: nx.Graph) -> nx.Graph:
        """Compute OR curvature for all edges."""
        orc = OllivierRicci(G, alpha=self.alpha, method=self.method)
        orc.compute_ricci_curvature()
        return orc.G

    def ricci_flow_with_surgery(self, G: nx.Graph, iterations=50,
                                 step=0.1, surgery_interval=10,
                                 neck_threshold=0.01, weight_z=2.0):
        """Run Ricci flow and perform surgery at neckpinches."""
        orc = OllivierRicci(G, alpha=self.alpha)
        surgery_events = []

        for s in range(iterations):
            orc.compute_ricci_curvature()
            # Update weights
            for u, v in orc.G.edges():
                kappa = orc.G[u][v].get("ricciCurvature", 0)
                w_old = orc.G[u][v].get("weight", 1.0)
                orc.G[u][v]["weight"] = w_old * (1 - step * kappa)

            if (s + 1) % surgery_interval == 0:
                edges_to_cut = self._detect_neckpinch(
                    orc.G, neck_threshold, weight_z)
                if edges_to_cut:
                    orc.G.remove_edges_from(edges_to_cut)
                    components = list(nx.connected_components(orc.G))
                    surgery_events.append({
                        "iteration": s + 1,
                        "edges_cut": len(edges_to_cut),
                        "clusters": len(components),
                        "cluster_sizes": [len(c) for c in components]
                    })

        return orc.G, surgery_events

    def _detect_neckpinch(self, G, eps_neck, z_score):
        """Identify neckpinch edges: low curvature + high weight."""
        weights = [G[u][v].get("weight", 1.0) for u, v in G.edges()]
        mu_w, sigma_w = np.mean(weights), np.std(weights)
        threshold_w = mu_w + z_score * sigma_w

        candidates = []
        for u, v in G.edges():
            kappa = abs(G[u][v].get("ricciCurvature", 0))
            w = G[u][v].get("weight", 1.0)
            if kappa < eps_neck and w > threshold_w:
                candidates.append((u, v))
        return candidates

    def aggregate_metrics(self, G):
        """Compute summary statistics."""
        curvatures = [G[u][v]["ricciCurvature"] for u, v in G.edges()
                      if "ricciCurvature" in G[u][v]]
        return {
            "mean_curvature": np.mean(curvatures),
            "var_curvature": np.var(curvatures),
            "min_curvature": np.min(curvatures),
            "max_curvature": np.max(curvatures),
            "frac_positive": np.mean(np.array(curvatures) > 0),
        }
```

```python
# geometry/dimension.py
import numpy as np

def intrinsic_dimension_mle(X, k=5):
    """MLE estimator of intrinsic dimension (Facco et al., 2017).

    For each point, compute ratio μ = r₂/r₁ where r₁, r₂ are
    distances to 1st and 2nd nearest neighbours. Then:
        d_hat = N / Σ_i log(μ_i)
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k+1).fit(X)
    distances, _ = nn.kneighbors(X)
    # r1 = distance to 1st neighbour, r2 = distance to 2nd
    r1 = distances[:, 1]
    r2 = distances[:, 2]
    mu = r2 / np.maximum(r1, 1e-10)
    mu = mu[mu > 1.0]  # filter degenerate cases
    d_hat = len(mu) / np.sum(np.log(mu))
    return d_hat
```

---

## Module 3: Hierarchical VQ Tokenizer (Price + Agent Actions)

### 3.1 Mathematical Formulation

**Input representation.** At time t, the raw observation is:

```
x_t = (o_t, h_t, l_t, c_t, v_t)  ∈ ℝ⁵   (OHLCV K-line)
```

and the agent action vector is:

```
a_t = (a_1(t), a_2(t), ..., a_N(t))  ∈ {-1, 0, 1}^N   (sell, hold, buy)
```

**Kronos-style hierarchical VQ-VAE for K-lines.**

Step 1 — Normalisation. Each K-line is normalised relative to its close price:

```
x̃_t = ((o_t - c_t)/c_t, (h_t - c_t)/c_t, (l_t - c_t)/c_t, 0, v_t/v̄)
```

where v̄ is a running average volume.

Step 2 — Encoder. A 1D Transformer encoder maps a window of W normalised K-lines to latent vectors:

```
z_1, z_2, ..., z_W = Encoder(x̃_{t-W+1}, ..., x̃_t)    ∈ ℝ^{W×d}
```

Step 3 — Hierarchical quantisation. Each z_t is split into coarse and fine components:

```
z_t^{coarse} = Linear_coarse(z_t)  ∈ ℝ^{d_c}
z_t^{fine}   = Linear_fine(z_t)    ∈ ℝ^{d_f}
```

Coarse quantisation against codebook E^c = {e_1^c, ..., e_K^c} ⊂ ℝ^{d_c}:

```
c_t = argmin_k ‖z_t^{coarse} - e_k^c‖²
z_t^{c,q} = e_{c_t}^c                    (quantised coarse)
```

Fine quantisation against codebook E^f = {e_1^f, ..., e_M^f} ⊂ ℝ^{d_f}, conditioned on the coarse code:

```
f_t = argmin_m ‖z_t^{fine} - e_m^f‖²
z_t^{f,q} = e_{f_t}^f                    (quantised fine)
```

Step 4 — Decoder. Reconstruct from quantised representations:

```
x̂_t = Decoder(z_t^{c,q} ⊕ z_t^{f,q})
```

where ⊕ denotes concatenation.

Step 5 — Loss function. The total tokeniser loss:

```
L_tok = L_recon + β_1 L_codebook + β_2 L_commit + β_3 L_hierarchy

where:
  L_recon    = ‖x_t - x̂_t‖²                               (reconstruction)
  L_codebook = ‖sg[z^c] - e_{c_t}^c‖² + ‖sg[z^f] - e_{f_t}^f‖²  (codebook pull)
  L_commit   = ‖z^c - sg[e_{c_t}^c]‖² + ‖z^f - sg[e_{f_t}^f]‖²  (commitment)
  L_hierarchy = ‖Decoder(z^{c,q} ⊕ 0) - x_t^{coarse_target}‖²    (coarse alone
                 must capture trend direction)
```

sg[·] is the stop-gradient operator. β_1 = 1.0, β_2 = 0.25, β_3 = 0.5 (typical).

The straight-through estimator (STE) is used to pass gradients through the argmin:

```
z^{c,q}_STE = z^c + sg[e_{c_t}^c - z^c]     // forward: uses quantised
                                               // backward: gradient flows to z^c
```

**Our extension — Agent action tokeniser.** For the N-agent action vector a_t ∈ {-1,0,1}^N, we encode agent-level statistics rather than individual decisions (since N can be large):

```
s_t = (frac_buy(t), frac_sell(t), buy_cluster_size(t),
       mean_curvature_buyers(t), herding_index(t))  ∈ ℝ^5
```

This summary vector is encoded via a separate VQ head sharing the same codebook dimension d_c:

```
z_t^{action} = Encoder_action(s_{t-W+1}, ..., s_t)
a_t^{token}  = argmin_k ‖z_t^{action} - e_k^{a}‖²     (action codebook E^a)
```

**Joint token sequence.** The interleaved sequence for the autoregressive Transformer:

```
T = (c_1, f_1, a_1^{token}, c_2, f_2, a_2^{token}, ...)
```

**Vocabulary collapse metric.** Define the effective vocabulary at herding propensity κ:

```
V_eff(κ) = exp(H(p))   where  H(p) = -Σ_k p_k log p_k
```

and p_k is the empirical frequency of token k in a simulation at propensity κ. This is the exponential of the Shannon entropy — it equals K (codebook size) when all tokens are equally used, and 1 when a single token dominates.


### 3.2 Pseudocode

```
ALGORITHM 3: Hierarchical VQ-VAE Training
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  K-line sequences {x_t}, agent summary sequences {s_t}
Output: Trained encoder, decoder, codebooks E^c, E^f, E^a

1.  INITIALISE codebooks via k-means on first batch of encoder outputs.

2.  FOR each training epoch:
    FOR each batch of windows (x_{t-W+1:t}, s_{t-W+1:t}):

      // Price tokenisation
      z ← Encoder(normalise(x_{t-W+1:t}))     // [B, W, d]
      z_c ← Linear_coarse(z)                   // [B, W, d_c]
      z_f ← Linear_fine(z)                     // [B, W, d_f]

      c_idx ← argmin over E^c                  // [B, W]
      f_idx ← argmin over E^f                  // [B, W]

      z_cq ← E^c[c_idx]                        // quantised coarse
      z_fq ← E^f[f_idx]                        // quantised fine

      // STE
      z_cq_ste ← z_c + stop_grad(z_cq - z_c)
      z_fq_ste ← z_f + stop_grad(z_fq - z_f)

      x_hat ← Decoder(concat(z_cq_ste, z_fq_ste))

      // Action tokenisation
      z_a ← Encoder_action(s_{t-W+1:t})
      a_idx ← argmin over E^a
      z_aq ← E^a[a_idx]

      // Losses
      L_recon ← MSE(x_hat, x)
      L_codebook ← MSE(stop_grad(z_c), z_cq)
                  + MSE(stop_grad(z_f), z_fq)
                  + MSE(stop_grad(z_a), z_aq)
      L_commit ← 0.25 × (MSE(z_c, stop_grad(z_cq))
                        + MSE(z_f, stop_grad(z_fq))
                        + MSE(z_a, stop_grad(z_aq)))
      L_hier ← MSE(Decoder(concat(z_cq_ste, zeros)), x_coarse_target)

      L_total ← L_recon + L_codebook + L_commit + 0.5 × L_hier
      backprop(L_total)
      update(Encoder, Decoder, Encoder_action, Linear_c, Linear_f)
      EMA_update(E^c, E^f, E^a)     // Exponential moving average codebook update

    // Codebook utilisation check
    IF any codebook entry unused for >100 batches:
      REINITIALISE dead codes from random encoder outputs
```


### 3.3 Coding Plan

```python
# tokenizer/vq_vae.py
import torch
import torch.nn as nn
from vector_quantize_pytorch import VectorQuantize

class HierarchicalVQ(nn.Module):
    """Two-level VQ: coarse (trend) + fine (magnitude)."""

    def __init__(self, input_dim=5, d_model=128,
                 d_coarse=64, d_fine=64,
                 K_coarse=256, K_fine=512):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True),
            num_layers=4
        )
        self.input_proj = nn.Linear(input_dim, d_model)
        self.coarse_proj = nn.Linear(d_model, d_coarse)
        self.fine_proj = nn.Linear(d_model, d_fine)

        self.vq_coarse = VectorQuantize(
            dim=d_coarse, codebook_size=K_coarse,
            decay=0.99, commitment_weight=0.25, kmeans_init=True
        )
        self.vq_fine = VectorQuantize(
            dim=d_fine, codebook_size=K_fine,
            decay=0.99, commitment_weight=0.25, kmeans_init=True
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_coarse + d_fine, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, input_dim)
        )

    def forward(self, x):
        """x: [B, W, 5] normalised K-lines."""
        z = self.encoder(self.input_proj(x))       # [B, W, d_model]
        z_c = self.coarse_proj(z)                   # [B, W, d_coarse]
        z_f = self.fine_proj(z)                     # [B, W, d_fine]

        z_cq, c_idx, loss_c = self.vq_coarse(z_c)  # quantised coarse
        z_fq, f_idx, loss_f = self.vq_fine(z_f)     # quantised fine

        x_hat = self.decoder(torch.cat([z_cq, z_fq], dim=-1))

        return x_hat, c_idx, f_idx, loss_c + loss_f

    def tokenise(self, x):
        """Inference: return token indices only."""
        with torch.no_grad():
            z = self.encoder(self.input_proj(x))
            z_c = self.coarse_proj(z)
            z_f = self.fine_proj(z)
            _, c_idx, _ = self.vq_coarse(z_c)
            _, f_idx, _ = self.vq_fine(z_f)
        return c_idx, f_idx

    def effective_vocab(self, token_indices):
        """Compute V_eff = exp(H(p)) from token usage."""
        counts = torch.bincount(token_indices.flatten(),
                                minlength=self.vq_coarse.codebook_size)
        p = counts.float() / counts.sum()
        p = p[p > 0]
        H = -(p * torch.log(p)).sum()
        return torch.exp(H).item()
```

```python
# tokenizer/action_tokenizer.py
class ActionSummaryTokenizer(nn.Module):
    """Tokenise agent action summaries."""

    def __init__(self, summary_dim=5, d_action=32, K_action=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(summary_dim, 64), nn.GELU(),
            nn.Linear(64, d_action)
        )
        self.vq = VectorQuantize(
            dim=d_action, codebook_size=K_action,
            decay=0.99, commitment_weight=0.25
        )

    def forward(self, s):
        """s: [B, W, summary_dim]."""
        z = self.encoder(s)
        z_q, a_idx, loss = self.vq(z)
        return z_q, a_idx, loss
```

---

## Module 4: Autoregressive Transformer on Joint Token Sequences

### 4.1 Formulation

The joint token sequence at each timestep has three tokens: (c_t, f_t, a_t). Over T timesteps, the sequence length is 3T. The autoregressive model factorises:

```
p(T) = Π_{t=1}^{T} p(c_t | T_{<t}) × p(f_t | c_t, T_{<t}) × p(a_t | c_t, f_t, T_{<t})
```

Each conditional is a softmax over the respective codebook size:

```
p(c_t | context) = softmax(W_c × h_t^{(c)} + b_c)    ∈ ℝ^{K_coarse}
p(f_t | context) = softmax(W_f × h_t^{(f)} + b_f)    ∈ ℝ^{K_fine}
p(a_t | context) = softmax(W_a × h_t^{(a)} + b_a)    ∈ ℝ^{K_action}
```

where h_t^{(·)} are hidden states from a causal Transformer decoder.

**Curvature conditioning.** At each timestep, we inject the geometric metrics as a continuous side-channel:

```
g_t = (κ̄_t, Var_κ_t, C_t, d_int_t)  ∈ ℝ⁴
```

The input embedding for each token position becomes:

```
embed_t = E[token_t] + PE(position_t) + Linear_geo(g_t)
```

**Training loss.** Standard cross-entropy on next-token prediction:

```
L_AR = -(1/3T) Σ_t [log p(c_t | ...) + log p(f_t | ...) + log p(a_t | ...)]
```


### 4.2 Pseudocode

```
ALGORITHM 4: Joint Token Transformer Training
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  Token sequences {(c_t, f_t, a_t)}, geometry features {g_t}
Output: Trained autoregressive model

1.  CONSTRUCT input embeddings:
    For each token in sequence:
      If token type is coarse:  emb ← E_coarse[c_t] + PE(3t) + Geo(g_t)
      If token type is fine:    emb ← E_fine[f_t]   + PE(3t+1) + Geo(g_t)
      If token type is action:  emb ← E_action[a_t] + PE(3t+2) + Geo(g_t)

2.  CAUSAL TRANSFORMER forward pass:
    h_1, h_2, ..., h_3T ← TransformerDecoder(emb_1, ..., emb_3T)

3.  PREDICTION heads:
    For each position i:
      If next token should be coarse:
        logits ← W_c × h_i,  loss += CrossEntropy(logits, c_{target})
      If fine:
        logits ← W_f × h_i,  loss += CrossEntropy(logits, f_{target})
      If action:
        logits ← W_a × h_i,  loss += CrossEntropy(logits, a_{target})

4.  BACKPROP and update
```


---

## Module 5: Graph Neural Ricci Flow (GNRF) on Agent Graph

### 5.1 Formulation

Following Chen et al. (ICLR 2025), GNRF treats GNN layers as a continuous-time ODE whose dynamics are guided by curvature.

**Node feature ODE.** Let X(τ) ∈ ℝ^{N×d} be node features at flow time τ. The GNRF ODE:

```
dX_i/dτ = Σ_{j∈N(i)} κ̃(i,j,τ) × (X_j(τ) - X_i(τ)) + f_θ(X_i(τ), g_i(τ))
```

where κ̃(i,j,τ) is a learned curvature-like quantity:

```
κ̃(i,j,τ) = MLP_κ(X_i(τ) ⊕ X_j(τ) ⊕ e_{ij})
```

and f_θ is a node-wise nonlinear transformation, g_i(τ) = (κ̄_local(i), degree(i)) are geometric features.

**Key theoretical property** (Chen et al.): Under this ODE, the graph Dirichlet energy:

```
E_D(τ) = Σ_{(i,j)∈E} ‖X_i(τ) - X_j(τ)‖²
```

is bilaterally bounded:

```
E_D(0) × exp(-2λ_max τ) ≤ E_D(τ) ≤ E_D(0) × exp(-2λ_min τ)
```

This prevents both over-smoothing (E_D → 0) and over-sharpening (E_D → ∞).

**Application to our ABM.** Node features for agent i:

```
X_i(0) = (σ_i ∈ ℝⁿ, wealth_i, ZSM_i, κ_OR_local(i), degree(i))
```

Edge features: e_{ij} = (w_{ij}, κ_OR(i,j), co_trade_count(i,j)).

**Output.** After T_flow integration steps:
- Node-level: predict next action q_i(t+1) via MLP on X_i(T_flow)
- Graph-level: predict regime (subcritical/critical/supercritical) via readout on X(T_flow)


### 5.2 Pseudocode

```
ALGORITHM 5: GNRF Forward Pass
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input: Agent graph G_t with node features X_0, edge features e
Output: Updated features X_T, node predictions, graph prediction

1.  X(0) ← X_0

2.  SOLVE ODE (Neural ODE solver, e.g., dopri5):
    For τ = 0 to T_flow:
      For each node i:
        curvature_msg ← Σ_{j∈N(i)} MLP_κ(X_i ⊕ X_j ⊕ e_{ij}) × (X_j - X_i)
        node_transform ← MLP_f(X_i ⊕ [κ_local(i), degree(i)])
        dX_i/dτ ← curvature_msg + node_transform
      X(τ + dτ) ← X(τ) + dτ × dX/dτ

3.  NODE predictions:
    For each agent i:
      p(action_i) ← softmax(MLP_action(X_i(T_flow)))

4.  GRAPH prediction (regime classification):
    x_global ← mean_pool(X(T_flow)) ⊕ [κ̄, Var_κ, C]
    p(regime) ← softmax(MLP_regime(x_global))

5.  RETURN predictions, X(T_flow)
```


### 5.3 Coding Plan

```python
# neural/gnrf.py
import torch
import torch.nn as nn
from torchdiffeq import odeint

class GNRFDynamics(nn.Module):
    """ODE function for Graph Neural Ricci Flow."""

    def __init__(self, node_dim, edge_dim, hidden_dim=128):
        super().__init__()
        self.curvature_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, 1)
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + 2, hidden_dim),  # +2 for geo features
            nn.GELU(), nn.Linear(hidden_dim, node_dim)
        )

    def forward(self, t, X, edge_index, edge_attr, geo_features):
        src, dst = edge_index
        # Curvature-weighted message
        pair_feat = torch.cat([X[src], X[dst], edge_attr], dim=-1)
        kappa = self.curvature_mlp(pair_feat).squeeze(-1)  # [E]
        msg = kappa.unsqueeze(-1) * (X[dst] - X[src])      # [E, d]
        # Aggregate
        agg = torch.zeros_like(X)
        agg.index_add_(0, src, msg)
        # Node transform
        node_input = torch.cat([X, geo_features], dim=-1)
        dX = agg + self.node_mlp(node_input)
        return dX


class GNRF(nn.Module):
    def __init__(self, node_dim, edge_dim, n_actions, n_regimes=3):
        super().__init__()
        self.dynamics = GNRFDynamics(node_dim, edge_dim)
        self.action_head = nn.Linear(node_dim, n_actions)
        self.regime_head = nn.Sequential(
            nn.Linear(node_dim + 3, 64), nn.GELU(),
            nn.Linear(64, n_regimes)
        )

    def forward(self, X0, edge_index, edge_attr, geo_features,
                global_geo, t_span=torch.linspace(0, 1, 10)):
        # Wrap dynamics for odeint
        def odefunc(t, X):
            return self.dynamics(t, X, edge_index, edge_attr, geo_features)

        X_T = odeint(odefunc, X0, t_span)[-1]  # final state

        # Predictions
        action_logits = self.action_head(X_T)        # [N, n_actions]
        x_global = X_T.mean(dim=0)                   # [d]
        x_global = torch.cat([x_global, global_geo]) # [d+3]
        regime_logits = self.regime_head(x_global)    # [3]

        return action_logits, regime_logits
```

---

## Module 6: PINN for Mean-Field Price SDE

### 6.1 Formulation

At the mean-field limit, the price of asset k follows:

```
dP_k = μ_k(P, κ, m) dt + σ_k(P, κ, m) dW_k
```

where m(t) is the mean opinion (magnetisation) of noise traders. The associated Fokker-Planck PDE for the joint density ρ(P, m, t):

```
∂ρ/∂t = -Σ_k ∂/∂P_k [μ_k ρ] + (1/2) Σ_k ∂²/∂P_k² [σ_k² ρ]
         -∇_m · [F(m, κ) ρ] + (1/2) Tr[D_m ∇_m² ρ]
```

where F(m, κ) is the mean-field drift of the magnetisation (derived from the O(n) self-consistency equation) and D_m is the diffusion coefficient for m.

**PINN architecture.** Approximate ρ by a neural network ρ_θ(P, m, t). The PINN loss:

```
L_PINN = λ_data L_data + λ_PDE L_PDE + λ_bc L_boundary + λ_phys L_physics

where:
  L_data = (1/N_d) Σ_i ‖ρ_θ(P_i, m_i, t_i) - ρ̂_i‖²    // match ABM histograms
  L_PDE  = (1/N_c) Σ_j ‖∂ρ_θ/∂t + ∇·(μρ_θ) - (1/2)∇²(σ²ρ_θ)‖²  // PDE residual
  L_boundary = ‖ρ_θ(P → ∞, ·, ·)‖²                       // density vanishes at ∞
  L_physics  = ‖∫ ρ_θ dP dm - 1‖²                         // normalisation
             + ‖∫ P_k ρ_θ dP dm - ⟨P_k⟩_ABM‖²            // match ABM moments
```

**Inverse problem.** To infer κ from observed price data: make κ a learnable parameter in ρ_θ and jointly optimise:

```
θ*, κ* = argmin L_PINN(θ, κ)
```


### 6.2 Coding Plan

```python
# neural/pinn.py
import deepxde as dde
import numpy as np

def build_pinn(n_assets=2, kappa_init=1.0):
    """Build PINN for the mean-field Fokker-Planck equation."""

    # Learnable parameter
    kappa = dde.Variable(kappa_init)

    def fokker_planck_residual(x, rho):
        """PDE residual for ∂ρ/∂t = -∇·(μρ) + (1/2)∇²(σ²ρ).
        x: (P_1, ..., P_n, m, t) collocation points
        rho: neural network output (density)
        """
        # Automatic differentiation
        drho_dt = dde.grad.jacobian(rho, x, i=0, j=-1)  # ∂ρ/∂t

        residual = drho_dt
        for k in range(n_assets):
            P_k = x[:, k:k+1]
            m = x[:, n_assets:n_assets+1]

            # Drift: μ_k depends on κ, P_k, m
            mu_k = kappa * m * (1 - P_k)  # simplified mean-field drift
            sigma_k_sq = 0.1 + 0.05 * kappa * m**2  # volatility

            drho_dPk = dde.grad.jacobian(rho, x, i=0, j=k)
            d2rho_dPk2 = dde.grad.hessian(rho, x, component=0, i=k, j=k)

            residual += dde.grad.jacobian(mu_k * rho, x, i=0, j=k)
            residual -= 0.5 * d2rho_dPk2 * sigma_k_sq

        return residual

    # Domain: P ∈ [0, 10]^n, m ∈ [-1, 1], t ∈ [0, T]
    geom = dde.geometry.Hypercube(
        [0]*n_assets + [-1, 0],
        [10]*n_assets + [1, 10]
    )

    # PDE + boundary conditions
    data = dde.data.PDE(
        geom, fokker_planck_residual,
        [], num_domain=5000, num_boundary=1000
    )

    net = dde.nn.FNN([n_assets + 2, 128, 128, 128, 1], "tanh", "Glorot normal")
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3, external_trainable_variables=[kappa])

    return model, kappa
```

---

## Module 7: Curvature-Aware MARL

### 7.1 Formulation

**State space.** Agent i observes:

```
o_i(t) = (P(t), portfolio_i(t), σ_i(t), κ_OR_local(i,t), degree(i,t), C(t))
```

where κ_OR_local(i,t) = (1/|N(i)|) Σ_{j∈N(i)} κ_OR(i,j) is the average curvature around agent i.

**Action space.** Discrete: a_i(t) ∈ {strong_sell, sell, hold, buy, strong_buy} per asset.

**Reward.** ZSM-shaped reward:

```
R_i(t) = r_portfolio_i(t)  -  z_i × max(0, r_avg_others(t) - r_portfolio_i(t))
                              ↑ competitive penalty
         + λ_curv × 𝟙[κ_OR_local(i,t) > κ_warn AND exited_position]
                              ↑ bonus for exiting herding clusters before crash
```

**Training.** Centralised-critic, decentralised-actor:
- Critic V(s) receives global state (all prices, curvature metrics, graph summary)
- Actor π_i(a|o_i) receives only local observation
- PPO update with shared parameters across agents of the same type


### 7.2 Pseudocode

```
ALGORITHM 7: Curvature-Aware MARL Training
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1.  INITIALISE PPO actor-critic networks
    Actor: π_θ(a | o_i) — shared across agents of same type
    Critic: V_φ(s_global) — centralised

2.  FOR each episode:
    Reset ABM, initialise agents

    FOR t = 1 to T_episode:
      // Step 1: Observe
      For each RL agent i:
        o_i ← (P, portfolio_i, σ_i, κ_local_i, degree_i, C)

      // Step 2: Act
      For each RL agent i:
        a_i ~ π_θ(· | o_i)

      // Step 3: Environment step (ABM + geometry)
      Execute actions in ABM → get new P, agent states
      Compute curvature on updated graph → κ_local, C

      // Step 4: Reward
      For each RL agent i:
        r_portfolio ← portfolio return
        r_others ← average return of other agents
        R_i ← r_portfolio - z_i × max(0, r_others - r_portfolio)
        If κ_local_i > κ_warn AND took exit action:
          R_i += λ_curv  // early exit bonus

      // Step 5: Store transition
      Store (o_i, a_i, R_i, o_i') for all i

    // Step 6: PPO update
    Compute advantages using GAE with critic V_φ
    Update actor θ via clipped PPO objective
    Update critic φ via MSE on value estimates

3.  EVALUATE:
    Compare curvature-aware agents (full o_i) vs
    curvature-blind agents (o_i without κ_local, C)
```


---

## Module 8: Experiment Pipeline

### 8.1 Phase Transition Sweep

```python
# experiments/phase_transition.py
def run_phase_transition_sweep():
    """Sweep κ and measure all observables at each value."""
    kappa_values = np.linspace(0.3, 3.0, 30)
    n_trials = 100

    results = {}
    for kappa in kappa_values:
        trial_metrics = []
        for trial in range(n_trials):
            # 1. Run ABM
            P, A, G = abm.simulate(kappa=kappa, T=5000, N=500, n=4)

            # 2. Geometric measurement
            curv_metrics = geometry.compute(G[-1])  # final graph
            surgery_results = geometry.ricci_flow_with_surgery(G[-1])

            # 3. Tokenise and measure V_eff
            c_idx, f_idx = tokenizer.tokenise(P)
            v_eff = tokenizer.effective_vocab(c_idx)

            # 4. Intrinsic dimension
            d_int = intrinsic_dimension_mle(P[-500:])  # last 500 steps

            # 5. Cascade count
            cascades = count_cascades(P, threshold=3.0)  # 3σ moves

            trial_metrics.append({
                "mean_curv": curv_metrics["mean_curvature"],
                "var_curv": curv_metrics["var_curvature"],
                "n_clusters": surgery_results[-1]["clusters"] if surgery_results else 1,
                "v_eff": v_eff,
                "d_int": d_int,
                "n_cascades": cascades,
            })

        results[kappa] = aggregate(trial_metrics)  # mean ± std

    # Plot all metrics vs κ, marking κ_c
    plot_phase_transition(results, kappa_c_theoretical)
```


### 8.2 Full Training Pipeline

```
MASTER PIPELINE
━━━━━━━━━━━━━━

Phase 1: Data generation
  → Run ABM at 30 κ values × 100 trials × 5000 steps
  → Store: prices, actions, graphs (compressed)
  → Total: ~15M timesteps

Phase 2: Geometry computation
  → For each trial: compute curvature time series
  → Run Ricci flow + surgery
  → Compute intrinsic dimension series
  → Parallelise across trials (embarrassingly parallel)

Phase 3: Tokeniser training
  → Train hierarchical VQ-VAE on all price series
  → Train action tokeniser on action summaries
  → Measure V_eff(κ) curve → test collapse conjecture
  → Epochs: 100, batch size: 256, lr: 3e-4 with cosine schedule

Phase 4: Transformer training
  → Construct joint token sequences with geometry features
  → Train autoregressive Transformer
  → Architecture: 6 layers, 8 heads, d_model=256
  → Context length: 512 (≈170 timesteps × 3 tokens)
  → Epochs: 50, batch size: 64

Phase 5: GNRF training
  → Train on agent graph snapshots with action labels
  → Architecture: T_flow=1.0, 10 ODE steps, node_dim=32
  → Epochs: 100, batch size: 32 graphs

Phase 6: PINN training
  → Train on ABM-generated (price, magnetisation) histograms
  → Inverse mode: estimate κ from test trajectories
  → 50k Adam steps + 20k L-BFGS steps

Phase 7: MARL training
  → Train PPO agents in live ABM environment
  → 1M total environment steps
  → Compare curvature-aware vs curvature-blind

Phase 8: Evaluation
  → Run all experiments from Section 8.1
  → Real-data validation on S&P 500 / NASDAQ
  → Ablation studies
  → Generate figures and tables
```

---

## Equation quick reference

The first table collects the **key equations card** used across the narrative. The second restates a subset with **citation pointers** (same project; retained for convenience).

### Primary equation card

| # | Concept | Equation |
|---|---|---|
| 1 | Price formation | r_k = D_k / (λ_k N) |
| 2 | O(n) Hamiltonian | H = -κ Σ σ_i·σ_j - Σ h_i·σ_i |
| 3 | Mean-field κ_c | κ_c = n / (β N) |
| 4 | Asymmetric trading | P_trade = P^{bull} 𝟙(r>0) + P^{bear} 𝟙(r≤0) |
| 5 | OR curvature | κ_OR(x,y) = 1 - W₁(μ_x,μ_y) / d(x,y) |
| 6 | Ricci flow | w^{s+1} = w^s(1 - ε κ_OR^s) |
| 7 | CSAD definition | CSAD_t = (1/N) Σ_i |r_{i,t} - r_{m,t}| |
| 8 | CSAD-curvature bridge | CSAD ≈ σ_ε √(1 - κ̄_OR) |
| 9 | Singularity time | τ_sing = inf{s: ∃e with κ(e)≈0, w(e)>>μ} |
| 10 | VQ-VAE loss | L = L_recon + ‖sg[z]-e‖² + β‖z-sg[e]‖² |
| 11 | Effective vocabulary | V_eff = exp(-Σ p_k log p_k) |
| 12 | GNRF ODE | dX_i/dτ = Σ_j κ̃(X_j-X_i) + f_θ(X_i) |
| 13 | ZSM reward | R_i = r_i - z_i max(0, r̄-r_i) + λ exit_bonus |
| 14 | Fokker-Planck | ∂ρ/∂t = -∇·(μρ) + ½∇²(σ²ρ) |



### Equation card with citation column

| Concept | Equation | Reference |
|---------|----------|-----------|
| Price formation | r_k = D_k / (λ_k N) | Chen et al. 2013 |
| O(n) Hamiltonian | H = -κ Σ σ_i·σ_j - Σ h_i·σ_i | Cividino et al. 2023 |
| Mean-field κ_c | κ_c = n / (β N) | Our derivation |
| OR curvature | κ_OR(x,y) = 1 - W₁(μ_x,μ_y)/d(x,y) | Ollivier 2009 |
| Ricci flow | w^{s+1} = w^s(1 - ε κ_OR^s) | Ni et al. 2019 |
| VQ-VAE loss | L = L_recon + ‖sg[z]-e‖² + β‖z-sg[e]‖² | van den Oord 2017 |
| Effective vocab | V_eff = exp(-Σ p_k log p_k) | Our definition |
| GNRF ODE | dX_i/dτ = Σ_j κ̃(X_j-X_i) + f_θ(X_i) | Chen et al. 2025 |
| ZSM reward | R_i = r_i - z_i max(0, r̄-r_i) | Our proposal |
| Fokker-Planck | ∂ρ/∂t = -∇·(μρ) + ½∇²(σ²ρ) | Standard |

---

## References

Numbered bibliography (below) is the master list. **Methodology-keyed tables** (papers and open-source repos mapped to each component) appear under **§4. Reference inventory — by section / methodology** in the [extended NeurIPS plan](#neurips-research-plan-extended).

### Complete reference list (by category)

**Herding detection (empirical):**
1. Christie & Huang (1995) — CSSD model
2. Chang, Cheng & Khorana (2000) — CSAD model (foundational)
3. Chiang & Zheng (2010) — International herding contagion
4. Hwang & Salmon (2001, 2004) — HS model (beta dispersion)
5. Li, Wang & He (2023, Economic Modelling) — CSAD + Laplacian energy network measure ★★★★★
6. Nguyen & Crane (2025, PLOS ONE) — Community-level herding
7. ASEAN BiLSTM herding (2025, ScienceDirect) — ML-predicted CSAD
8. Bikhchandani & Sharma (2001, IMF) — Seminal herding survey

**Agent-based models:**
9. Chen, Zheng & Tan (2013, PLOS ONE) — Asymmetric trading + herding ABM ★★★★★
10. Chen, Tan & Zheng (2015, Sci. Reports) — Multi-level herding ★★★★★
11. Cividino, Westphal & Sornette (2023, Phys. Rev. Research) — O(n) Ising ABM ★★★★★
12. Kaizoji, Leiss, Saichev & Sornette (2015) — Super-exponential bubbles
13. Westphal & Sornette (2020) — Dragon rider arbitrageurs
14. Cont & Bouchaud (2000) — Random graph herding
15. Alfarano, Lux & Wagner (2005) — Asymmetric herding estimation
16. Sornette (2014, Rep. Prog. Phys.) — Physics + financial economics review

**Ricci curvature / geometry:**
17. Sandhu, Georgiou & Tannenbaum (2016, Science Advances) — OR curvature as fragility ★★★★★
18. Srinivasan (2025, arXiv:2510.15942) — Ricci flow surgery on NASDAQ ★★★★★
19. Samal et al. (2021, Royal Soc. Open Sci.) — Four curvatures compared
20. Sánchez García & Gherghe (2024, arXiv:2405.07134) — Extended Sandhu to NASDAQ
21. Masum et al. (2026, IEEE Access) — Neuro Ricci Flow ★★★★★
22. Gosztolai & Arnaudon (2021, Nature Comms) — Multi-scale dynamical curvature
23. Ni et al. (2019, Scientific Reports) — Ricci flow for community detection
24. Jost & Liu (2014) — Curvature-dimension inequalities on graphs
25. Ollivier (2009) — Ricci curvature of Markov chains

**Neural / tokenization:**
26. Kronos: Shi et al. (2025, arXiv:2508.02739) — K-line tokenizer + Transformer ★★★★★
27. GNRF: Chen et al. (2025, ICLR) — Curvature-aware GNN ★★★★★
28. ARGNN (2026, arXiv:2508.02600) — Adaptive Riemannian GNN
29. PIORF: Yu et al. (2025, ICLR) — Physics-informed OR flow
30. CUSP (2025, ICLR) — Spectro-Riemannian GNN
31. Baptista et al. (2024, Scientific Reports) — Deep learning as Ricci flow
32. Hehl et al. (2025, arXiv:2509.22362) — Neural feature geometry as Ricci flow
33. van den Oord et al. (2017, NeurIPS) — VQ-VAE
34. Raissi et al. (2019, J. Comput. Phys.) — PINNs

**Multi-agent AI in finance:**
35. Hansen & Lee (2025, Fed FEDS) — LLM agents + herding ★★★★
36. TradingAgents: Xiao et al. (2025, arXiv:2412.20138) — Multi-agent LLM trading
37. QuantAgents (2025, EMNLP Findings) — Four-agent financial system
38. Dou et al. (2025) — RL collusion vs. herding distinction
39. IMF (2024, 2025) — AI in securities markets, herding risks
40. Financial Stability Board (2024) — AI model monoculture concerns

**Open-source codebases:**
41. `github.com/shiyu-coder/Kronos` — K-line tokenizer + models
42. `github.com/saibalmars/GraphRicciCurvature` — OR/Forman curvature
43. `github.com/agosztolai/geometric_clustering` — Multi-scale curvature
44. `github.com/asamallab/FinNetIndicators` — Financial network measures
45. `github.com/asamallab/StockMarkNetIndicator` — Market instability curvature
46. `github.com/mathLab/PINA` — Modular PINN framework
47. `github.com/lululxvi/deepxde` — PINN library
48. `github.com/lucidrains/vector-quantize-pytorch` — VQ-VAE
49. `github.com/sabato96/lppls` — Bubble detection
50. `github.com/TauricResearch/TradingAgents` — Multi-agent trading

---

## NeurIPS research plan (extended)

> **NeurIPS Research Plan:** Geometric Neural Framework for Herding Dynamics in Agent-Based Financial Markets

The following subsections preserve the **full** standalone NeurIPS-oriented plan from the original README (storyline, formulations, phased implementation, reference tables, risk assessment with severity, and summary timeline). Some points overlap the [Research narrative](#research-narrative) and [Methodology: modules 1–8](#methodology-modules-18); all wording is kept so nothing is dropped.

## 1. STORYLINE — Problem → Gap → Proposal → Innovation

### 1.1 The Problem

Financial markets exhibit cascading instabilities — bubbles, flash crashes, systemic contagion — that emerge from the collective behavior of heterogeneous agents. At the micro level, individual traders make asymmetric decisions in bull vs. bear regimes and herd at multiple scales (stock, sector, market). At the macro level, these interactions produce phenomena that no single agent intends: spontaneous bubbles, volatility clustering, fat-tailed returns, and — critically — systemic cascades where a shock in one asset propagates across the entire market through the rebalancing behavior of rational fundamentalists.

The central paradox, established by Cividino, Westphal & Sornette (2023): it is the **cautious, risk-averse rebalancing** of fundamentalists — not their aggression — that transmits contagion. When noise traders herd into Asset A, fundamentalists sell A and buy B, C, D to rebalance. This pushes other asset prices up, attracting noise traders there, creating a cascade. The critical herding propensity κ_c marks the phase transition between stable and systemically fragile regimes.

A related paradox from the Ising/O(n) framework: **lower individual randomness implies higher market instability**. As agents become more deterministic (stronger imitation, lower exploration, higher zero-sum mindset), the system approaches criticality where small perturbations trigger large collective responses.

From Chen et al. (2013, 2015): the leverage and anti-leverage effects in financial returns emerge from two microscopic mechanisms — **asymmetric trading** (different buy/sell probabilities in bull vs. bear) and **asymmetric herding** (different group formation probabilities). Degree of asymmetry correlates with average trading volume; herding degree discreteness correlates inversely with asymmetry, and herding is associated with volatility.

### 1.2 What Exists — Past Methodologies and Their Contributions

**Physics-based ABM approaches:**

- *Cividino et al. (Phys. Rev. Research, 2023)*: Extended single-asset Ising ABMs to n>1 assets via the O(n) vector model. Identified three regimes: subcritical (κ < κ_c, no bubbles), critical (κ ≈ κ_c, asynchronous bubbles), supercritical (κ > κ_c, systemic cascades). Contribution: formalized the herding phase transition with rejection-free transition probabilities. Limitation: no geometric or neural measurement of the transition; κ_c is found via simulation sweep, not predicted.

- *Chen et al. (PLOS ONE, 2013; Sci. Reports, 2015)*: ABM with asymmetric trading and multi-level herding (stock/sector/market). Key parameters calibrated from empirical market data rather than statistical fitting. Contribution: reproduced leverage/anti-leverage effects, fat tails, volatility clustering, sector structure. Limitation: no connection to geometric structure of the agent interaction graph; no forecasting capability.

- *Kaizoji, Leiss, Saichev & Sornette (2015)*: ABM with fundamentalists and noise traders producing super-exponential bubbles. Foundation for the Cividino extension.

**Geometric / curvature approaches:**

- *Sandhu, Georgiou & Tannenbaum (Science Advances, 2016)*: Ollivier-Ricci curvature as market fragility indicator. Average graph curvature spikes during crises. Contribution: first application of discrete Ricci curvature to financial networks. Limitation: applied only to stock correlation graphs, not agent interaction networks; static measurement, no flow-based decomposition.

- *Srinivasan (arXiv:2510.15942, 2025)*: Ricci flow with neckpinch surgery on NASDAQ-100 correlation graph. Surgery at zero-curvature links reveals hierarchical sector clusters. Contribution: first surgery algorithm for financial graphs. Limitation: post-hoc analysis of historical data; no integration with agent models; no predictive component.

- *Samal et al. (Royal Soc. Open Science, 2021)*: Compared four discrete Ricci curvature notions (Ollivier, Forman, Menger, Haantjes) as market instability indicators on S&P-500 and Nikkei-225 over 32 years. Contribution: systematic evaluation. Finding: Forman-Ricci curvature correlates highest with traditional volatility/risk measures.

- *Masum et al. (IEEE Access, 2026)*: **Neuro Ricci Flow** — a Neural ODE framework learning Ricci flow dynamics on financial manifolds combining returns and ESG momentum. Uses curvature singularities as crash precursors. Contribution: first integration of Neural ODE + Ricci flow for financial prediction. Limitation: no agent-based micro-foundation; treats the market as a black-box manifold without modeling the generating process.

**Neural / tokenization approaches:**

- *Kronos (Shi et al., arXiv:2508.02739, 2025)*: Foundation model for K-line data. Two-stage hierarchical tokenizer (coarse + fine subtokens via VQ-VAE) + autoregressive Transformer. Pre-trained on 12B+ K-line records from 45 exchanges. Results: +93% RankIC in price forecasting, 9% lower MAE in volatility. Contribution: proved discretize-then-generate paradigm for financial data. Open-source code and models available. Limitation: no connection to agent behavior or market microstructure; purely empirical, no causal model.

- *GNRF (Chen et al., ICLR 2025)*: Graph Neural Ricci Flow — curvature-aware continuous-depth GNN. Evolves node features via discrete Ricci curvature in linear time. Contribution: showed curvature-driven feature evolution improves GNN representations. Not applied to financial data.

- *ARGNN (arXiv:2508.02600, 2026)*: Adaptive Riemannian GNN learning node-adaptive metric fields with Ricci-flow-inspired regularization. Goes beyond GNRF by not fixing the underlying geometry. Not applied to finance.

- *Baptista et al. (Scientific Reports, 2024)* and *Hehl et al. (arXiv:2509.22362, 2025)*: Showed DNNs performing classification execute transformations analogous to Ricci flow — curvature smoothing layer by layer. More negative "Ricci coefficient" correlates with better generalization. Contribution: theoretical bridge between DL training and Ricci flow.

### 1.3 What Is Missing — The Gap

No existing work connects all three threads simultaneously:

1. **No one has applied geometric measurement (Ricci curvature/flow) to the agent interaction graph inside an ABM.** Sandhu and Srinivasan applied it to stock correlation graphs (an emergent, macro-level object). The agent graph — who copies whom, who herds with whom — is the causal structure that *generates* the correlation graph. Measuring curvature at the agent level should provide earlier and more informative signals.

2. **No one has tokenized agent action sequences and jointly modeled them with price sequences.** Kronos tokenizes K-lines. Chen et al. model agent actions. No one has applied Kronos-style hierarchical tokenization to the multi-channel (price + agent decisions) stream to learn micro→macro mappings.

3. **The geometric phase transition (κ → κ_c → curvature singularity → vocabulary collapse → dimensional drop) is conjectured but not formalized or measured.** Each of these phenomena has been observed in isolation. No work has proven (analytically or via rigorous simulation) that they are manifestations of the same underlying phase transition.

4. **No curvature-aware MARL agents exist.** Agents in existing ABMs are curvature-blind. Feeding local graph curvature as an observation could enable agents to detect and respond to herding formation.

5. **The Chen et al. asymmetric herding parameters have never been connected to geometric observables.** The degree of asymmetry D and herding probability P_trade could in principle be read off from curvature distributions.

### 1.4 Our Proposal — What We Aim to Contribute

We propose a **four-layer framework** that weaves geometric measurement, neural tokenization, and physics-based modeling into a unified pipeline for understanding and predicting herding-driven market dynamics:

**Contribution 1 — Geometric characterization of the herding phase transition:** We show that as the O(n) herding propensity κ crosses κ_c, the Ollivier-Ricci curvature of the agent interaction graph undergoes a measurable transition: curvature concentrates, neckpinch singularities form in the Ricci flow, and the effective dimensionality of the price manifold drops. We formalize this as a geometric phase transition and provide computable early-warning indicators.

**Contribution 2 — Joint tokenization of price + agent action sequences:** We extend Kronos-style hierarchical VQ tokenization to ABM-generated multi-channel data (price series + individual agent buy/sell/hold decisions). A Transformer trained on these joint token sequences learns the micro→macro mapping: which patterns of agent-level "words" produce which market-level "sentences."

**Contribution 3 — Curvature-aware GNRF for agent graph dynamics:** We deploy GNRF (or ARGNN) on the dynamic agent interaction graph, where edge weights encode imitation strength and the GNN's message-passing is informed by edge-level Ollivier-Ricci curvature. This enables regime-aware prediction: agents in high-curvature (herding) regions are processed differently from isolated agents.

**Contribution 4 — Curvature-augmented MARL with ZSM reward shaping:** We augment RL agents with local graph curvature as an observation signal, enabling "geometric self-awareness" — agents in positively curved (tight cluster) neighborhoods know they are in herding regimes and can adapt.

**Contribution 5 — The randomness-instability paradox, formalized:** We prove (via mean-field analysis and simulation) that reducing individual agent randomness increases systemic fragility as measured by curvature, dimensional collapse, cascade frequency, and tokenized vocabulary entropy.

### 1.5 Innovation Summary

| Innovation | Why novel | NeurIPS relevance |
|---|---|---|
| Ricci flow on agent graph (not stock graph) | Causal vs. correlational measurement | Geometric ML |
| Joint price + action tokenization | Multi-channel sequence modeling | Foundation models |
| Geometric phase transition formalization | Connects Ising physics to graph geometry to DL | Theory |
| Curvature-aware MARL agents | Geometric signal as RL observation | RL + geometry |
| Vocabulary collapse theorem | Links tokenizer entropy to herding propensity | Information theory |

---
## 2. FORMULATIONS — Key Mathematical Building Blocks

### 2.1 The ABM: Agent Decision Dynamics (Chen et al. Framework)

At each time step t, there are N agents, each with state s_i(t) ∈ {buy, sell, hold}. The price of asset k is determined by excess demand:

```
r_k(t) = ln P_k(t) - ln P_k(t-1) = (1/λ) × [N_buy,k(t) - N_sell,k(t)] / N
```

where λ is a liquidity parameter. Agent i's trading probability is asymmetric:

```
P_trade,i(bull) ≠ P_trade,i(bear)
```

The herding mechanism at stock level: agent i follows the majority opinion in its group g(i) with probability proportional to group size and herding degree D:

```
P_herd,i = |n_majority(g(i))| / |g(i)| × D(t)
```

where D(t) itself is asymmetric: D_bull ≠ D_bear. Multi-level herding extends this to sector and market levels with additional coupling parameters.

**Key Chen et al. finding**: The return-volatility correlation function L(τ) = ⟨r(t)·|r(t+τ)|⟩ / √(⟨r²⟩⟨r²(t+τ)⟩) reproduces empirical leverage (L<0 for S&P 500, Nikkei, FTSE, DAX, Hang Seng) and anti-leverage (L>0 for Shanghai) effects.

### 2.2 O(n) Vector Model for Noise Trader Herding (Cividino et al.)

For n risky assets, each noise trader i has an opinion vector σ_i ∈ ℝⁿ representing investment preference across assets. The Hamiltonian:

```
H = -κ Σ_{⟨i,j⟩} σ_i · σ_j - h · Σ_i σ_i
```

where κ is the herding propensity (coupling constant), h is the external field (fundamental value signal), and the sum is over neighboring agents on the social network.

**Transition probabilities** (rejection-free, Cividino et al.):

```
P(σ_i → σ'_i) = min(1, exp(-β ΔH_i))
```

**Three regimes:**
- κ < κ_c: Subcritical, no bubbles, decorrelated opinions
- κ ≈ κ_c: Critical, cross-sectionally asynchronous bubbles
- κ > κ_c: Supercritical, systemic cascade via fundamentalist rebalancing

**Mean-field critical point**: κ_c = 1/(z × β) where z is the coordination number (average degree) and β = 1/T is inverse temperature. At mean-field level, the order parameter (average magnetization) undergoes a pitchfork bifurcation at κ_c.

### 2.3 Ollivier-Ricci Curvature on Graphs

For a weighted graph G = (V, E, w), the Ollivier-Ricci curvature of edge (x, y) is:

```
κ_OR(x, y) = 1 - W₁(μ_x, μ_y) / d(x, y)
```

where W₁ is the Wasserstein-1 distance (earth mover's distance) between probability measures μ_x, μ_y defined on the neighborhoods of x and y, and d(x,y) is the graph distance.

The probability measures are defined as:

```
μ_x(v) = α × 𝟙(v=x) + (1-α) × w(x,v) / Σ_{u~x} w(x,u)
```

where α ∈ [0,1] is a laziness parameter (typically 0.5).

**Properties relevant to our framework:**
- κ_OR > 0: edge within a tight cluster (herding group)
- κ_OR < 0: bridge edge between clusters
- κ_OR ≈ 0: locally flat geometry (transition zone)
- Average curvature tracks market fragility (Sandhu et al.)

### 2.4 Discrete Ricci Flow and Surgery

The discrete Ricci flow updates edge weights iteratively:

```
w_{t+1}(x, y) = w_t(x, y) × (1 - ε × κ_OR(x, y))
```

where ε is the step size. This stretches negatively curved edges and shrinks positively curved ones, analogous to Hamilton's Ricci flow on manifolds.

**Neckpinch surgery** (Srinivasan 2025): After sufficient iterations, some edges develop zero curvature and large weights — these are the neckpinches. Surgery is performed by cutting at edges where:

```
κ_OR(x, y) ≈ 0  AND  w(x, y) >> median(w)
```

This decomposes the graph into connected components (communities/herding clusters).

### 2.5 Kronos-Style Hierarchical Tokenization

Each K-line observation x_t = (open, high, low, close, volume, amount) is encoded via a VQ-VAE into a pair of discrete tokens (c_t, f_t):

```
z_t = Encoder(x_t) ∈ ℝ^d
c_t = argmin_k ‖z_t^coarse - e_k^coarse‖²    (coarse codebook)
f_t = argmin_k ‖z_t^fine - e_k^fine‖²          (fine codebook)
```

The reconstruction loss is hierarchical:

```
L = L_reconstruct + β₁ ‖sg[z] - e‖² + β₂ ‖z - sg[e]‖²
```

where the coarse subtoken captures trend direction and the fine subtoken captures magnitude.

**Our extension**: Tokenize agent action sequences alongside price. For agent i at time t, the action a_i(t) = (direction, quantity) is tokenized via a separate VQ-VAE head sharing the same latent space. The joint token sequence is:

```
T = (c₁, f₁, a₁¹, a₁², ..., a₁ᴺ, c₂, f₂, a₂¹, ...)
```

### 2.6 PINN for Mean-Field Price SDE

At the mean-field limit (N → ∞), the ABM converges to a McKean-Vlasov SDE:

```
dP_t = μ(P_t, m_t, κ) dt + σ(P_t, m_t, κ) dW_t
```

where m_t is the distribution of agent states. A PINN can enforce:

- **Forward problem**: Given (κ, agent-type distribution, initial conditions), solve for price distribution
- **Inverse problem**: Given observed price data, infer κ and the agent-type distribution
- **Constraints**: No-arbitrage, market clearing, positivity of prices

The PINN loss function:

```
L_PINN = L_data + λ₁ L_PDE + λ₂ L_boundary + λ₃ L_constraint
```

where L_PDE enforces the Fokker-Planck equation associated with the McKean-Vlasov SDE.

### 2.7 Proposed Theorem: Vocabulary Collapse at Phase Transition

**Conjecture**: Let V_eff(κ) be the effective vocabulary size (number of distinct tokens used with probability > ε) of a Kronos-style tokenizer applied to price series generated by the O(n)-ABM. Then:

1. V_eff(κ) is monotonically decreasing in κ for κ near κ_c
2. dV_eff/dκ diverges at κ = κ_c (sharp transition)
3. V_eff(κ > κ_c) ~ (κ - κ_c)^{-γ} for some critical exponent γ

**Proof sketch**: In the subcritical regime, agent opinions are decorrelated, producing diverse price patterns requiring many distinct tokens. At criticality, long-range correlations emerge, all returns become correlated, and the effective price manifold collapses to a lower-dimensional subspace — hence fewer distinct tokens suffice.

---
## 3. IMPLEMENTATION PLAN — Executable Phases

### Phase 1: ABM Simulator (Weeks 1–3)

**Objective**: Build a modular, calibratable ABM combining the Chen et al. and Cividino et al. frameworks.

**Architecture**:
- Core engine in Python (NumPy/JAX for vectorized simulation)
- Agent types: Fundamentalists (CARA utility), Noise traders (O(n) vector with multi-level herding), Opportunistic herders (strategy-switching), Market makers (inventory-based)
- Dynamic social network G_t: small-world graph with rewiring proportional to past co-trading
- Output streams: multi-asset price series, individual agent decision logs, G_t snapshots

**Key parameters to sweep**: κ (herding propensity), β (inverse temperature / rationality), z_i (ZSM index), n (number of assets), N (number of agents).

**Validation**: Reproduce (a) leverage/anti-leverage effects across 6 markets (Chen et al. Fig. 6), (b) three Cividino regimes, (c) standard stylized facts (fat tails α≈3, volatility clustering, Hurst exponent ~0.7).

**Available code to build on**:
- Chen et al. model structure from their paper (must re-implement in Python)
- LPPLS bubble detection: `github.com/sabato96/lppls` (R) — for validation
- No public code for Cividino et al., but formulas are fully specified in their Phys. Rev. Research paper

### Phase 2: Geometric Measurement Module (Weeks 2–4)

**Objective**: Compute Ollivier-Ricci curvature and Ricci flow with surgery on both the stock correlation graph and the agent interaction graph.

**Implementation**:
- Use `GraphRicciCurvature` library (`pip install GraphRicciCurvature`): computes OR curvature, Forman curvature, Ricci flow, and community detection on NetworkX graphs
  - GitHub: `github.com/saibalmars/GraphRicciCurvature`
  - Supports surgery callbacks in Ricci flow
- For multi-scale curvature: `github.com/agosztolai/geometric_clustering` (Gosztolai & Arnaudon, Nature Comms 2021)
- Financial network indicators template: `github.com/asamallab/StockMarkNetIndicator` and `github.com/asamallab/FinNetIndicators`

**Pipeline**:
1. At each time window, construct weighted correlation graph (stock-level) and interaction graph (agent-level)
2. Compute OR curvature for all edges → curvature distribution histogram
3. Run Ricci flow (20-50 iterations) → track neckpinch formation
4. Perform surgery at zero-curvature/high-weight edges → extract cluster hierarchy
5. Compute aggregate metrics: mean curvature, curvature variance, number of clusters, intrinsic dimension

**Experiments**:
- Track curvature as a function of κ through the phase transition
- Compare curvature on agent graph vs. stock correlation graph for lead-lag in crisis detection
- Replicate Sandhu et al. crisis-detection results on S&P 500 data as baseline

### Phase 3: Tokenization Engine (Weeks 3–5)

**Objective**: Implement hierarchical VQ tokenization for price + agent action sequences.

**Implementation**:
- Adapt Kronos tokenizer from `github.com/shiyu-coder/Kronos`
  - Pre-trained models on HuggingFace: `NeoQuasar/Kronos-small`, `NeoQuasar/Kronos-base`
  - Tokenizer models: `NeoQuasar/Kronos-Tokenizer-2k`, etc.
  - Fine-tuning pipeline included (uses Qlib for data preparation)
- Add agent action tokenizer: separate VQ-VAE head for (direction, quantity) pairs
- Joint codebook training: shared latent space for price + action tokens

**Experiments**:
- Measure effective vocabulary V_eff as function of κ → test vocabulary collapse conjecture
- Compare tokenizer reconstruction error across regimes
- Evaluate zero-shot vs. fine-tuned forecasting on ABM-generated data

### Phase 4: Neural Backbone Integration (Weeks 4–7)

**Objective**: Build and train the combined learning architecture.

**Component 4A — Transformer for joint token prediction**:
- Decoder-only architecture (following Kronos design)
- Input: interleaved price tokens + agent action tokens + curvature features
- Output: next-token prediction for both price and agent actions
- Training: autoregressive on ABM-simulated data across κ range

**Component 4B — GNRF / ARGNN on agent graph**:
- Start with GNRF (Chen et al., ICLR 2025) architecture: continuous-depth GNN evolving features via curvature
- Agent graph as input: nodes = agents, edges = interaction weights, node features = (position, inventory, ZSM index, local curvature)
- Output: node-level predictions (next action) + graph-level predictions (regime classification)
- Reference: PIORF (ICLR 2025) for physics-informed curvature-based rewiring

**Component 4C — PINN for mean-field SDE**:
- Use `DeepXDE` library (`github.com/lululxvi/deepxde`) or `PINA` (`github.com/mathLab/PINA`)
- Solve Fokker-Planck PDE associated with the McKean-Vlasov limit
- Forward mode: predict price distribution from ABM parameters
- Inverse mode: infer κ from observed price distributions
- Reference implementation: Raissi et al. PINNs (`github.com/maziarraissi/PINNs`)

**Component 4D — MARL with curvature observation**:
- Agents receive: (market state, portfolio, local OR curvature, ZSM index)
- Reward: return − z_i × relative-loss penalty (ZSM-shaped)
- Training: PPO or SAC with centralized critic, decentralized actors
- Key experiment: compare curvature-aware vs. curvature-blind agents

### Phase 5: Experiments and Ablations (Weeks 5–8)

**Experiment 1 — Phase transition characterization**:
- Sweep κ from 0.5κ_c to 2κ_c in 20 steps, 100 simulations each
- At each κ, measure: mean OR curvature, curvature variance, V_eff, intrinsic dimension (MLE estimator), number of Ricci flow clusters, cascade frequency
- Expected result: all metrics transition sharply at κ ≈ κ_c

**Experiment 2 — Early warning benchmark**:
- Generate 1000 ABM trajectories with slowly drifting κ(t) (Ornstein-Uhlenbeck process)
- Compare early warning performance: (a) our curvature-based indicators on agent graph, (b) Sandhu-style curvature on stock graph, (c) LPPLS, (d) standard volatility-based indicators
- Metric: AUC for predicting cascade onset 10, 20, 50 steps ahead

**Experiment 3 — Forecasting benchmark**:
- Train Kronos (baseline) and our extended tokenizer on ABM price series
- Compare: (a) price-only tokens, (b) price + agent action tokens, (c) price + curvature features
- Metric: RankIC, MAE, directional accuracy

**Experiment 4 — MARL ablation**:
- Train agents with/without curvature observation in the same ABM environment
- Compare: portfolio return, Sharpe ratio, cascade participation frequency
- Hypothesis: curvature-aware agents learn to exit herding clusters before cascade

**Experiment 5 — Real data validation**:
- Apply curvature measurement pipeline to real S&P 500 / NASDAQ data
- Replicate and extend Sandhu et al. (2016) and Srinivasan (2025) results
- Test if our ABM-trained model transfers to real market signals

### Phase 6: Paper Writing and Ablation (Weeks 7–10)

- Main paper: 9 pages + references
- Supplementary: full ABM specification, all proofs, extended experiment tables
- Code repository with reproducibility instructions



## 4. REFERENCE INVENTORY — By Section / Methodology

### 4.1 Agent-Based Models of Financial Markets

| Ref | Key contribution | Use in our work |
|---|---|---|
| Chen, Zheng & Tan (PLOS ONE, 2013) | ABM with asymmetric trading and herding; leverage/anti-leverage | Core ABM framework |
| Chen, Tan & Zheng (Sci. Reports, 2015) | Multi-level herding (stock/sector/market); sector structure | Multi-level herding mechanism |
| Cividino, Westphal & Sornette (Phys. Rev. Research, 2023) | O(n) vector model for multi-asset herding; three κ regimes | Phase transition physics |
| Kaizoji, Leiss, Saichev & Sornette (J. Econ. Behav. Organ., 2015) | Fundamentalist-chartist ABM with super-exponential bubbles | Baseline single-asset ABM |
| Westphal & Sornette (J. Econ. Behav. Organ., 2020) | Dragon rider arbitrageurs exploiting bubbles | Extension for strategy-switching agents |
| Sornette (Rep. Prog. Phys., 2014) | Comprehensive review: Ising models + ABMs in finance | Survey / context |
| Alfarano, Lux & Wagner (Comput. Econ., 2005) | Estimation of asymmetric herding model; closed-form distribution | Parameter estimation methods |
| Cont & Bouchaud (Macroecon. Dynamics, 2000) | Random graph model of herding; cluster-size→return-distribution | Theoretical foundation |
| Hansen & Lee (Fed FEDS, 2025) | LLM agents are more rational than humans in herding experiments | LLM-agent extension |

### 4.2 Ricci Curvature and Geometry on Financial Networks

| Ref | Key contribution | Use in our work |
|---|---|---|
| Sandhu, Georgiou & Tannenbaum (Science Advances, 2016) | OR curvature as market fragility; crisis detection on S&P 500 | Foundation for geometric measurement |
| Srinivasan (arXiv:2510.15942, 2025) | Ricci flow + neckpinch surgery on NASDAQ-100 correlation graph | Surgery algorithm for cluster discovery |
| Samal et al. (Royal Soc. Open Sci., 2021) | Four Ricci curvatures compared as market instability indicators | Curvature selection |
| Sánchez García & Gherghe (arXiv:2405.07134, 2024) | Extended Sandhu to NASDAQ 1997-2024; parameter sensitivity | Robustness testing |
| Masum et al. (IEEE Access, 2026) | Neuro Ricci Flow: Neural ODE + curvature for flash crash prediction | Most directly competing recent work |
| Gosztolai & Arnaudon (Nature Comms, 2021) | Multi-scale dynamical OR curvature for community detection | Multi-resolution curvature |
| Ni et al. (Scientific Reports, 2019) | Ricci flow for community detection on networks | Ricci flow algorithm |
| Jost & Liu (2014) | Curvature-dimension inequalities on graphs | Mathematical foundations |

### 4.3 Neural Networks, Tokenization, and Foundation Models

| Ref | Key contribution | Use in our work |
|---|---|---|
| Kronos: Shi et al. (arXiv:2508.02739, 2025) | K-line tokenization + autoregressive Transformer | Tokenization backbone |
| GNRF: Chen et al. (ICLR, 2025) | Graph Neural Ricci Flow: curvature-aware continuous-depth GNN | GNN architecture |
| ARGNN (arXiv:2508.02600, 2026) | Adaptive Riemannian GNN with learned metric field | Advanced GNN option |
| PIORF: Yu et al. (ICLR, 2025) | Physics-informed OR flow for mesh GNN rewiring | Curvature-based rewiring |
| CUSP: Amazon (ICLR, 2025) | Spectro-Riemannian GNN with curvature encoding | Alternative curvature GNN |
| Baptista et al. (Scientific Reports, 2024) | Deep learning as Ricci flow; Ricci coefficient | Training diagnostics |
| Hehl et al. (arXiv:2509.22362, 2025) | Neural feature geometry evolves as discrete Ricci flow | Rigorous local version |
| Raissi et al. (J. Comput. Phys., 2019) | Physics-informed neural networks (PINNs) | PINN methodology |

### 4.4 Open-Source Codebases

| Repository | Purpose | URL |
|---|---|---|
| Kronos | K-line tokenizer + Transformer + fine-tuning | github.com/shiyu-coder/Kronos |
| GraphRicciCurvature | OR/Forman curvature + Ricci flow on NetworkX | github.com/saibalmars/GraphRicciCurvature |
| geometric_clustering | Multi-scale dynamical curvature | github.com/agosztolai/geometric_clustering |
| FinNetIndicators | Financial network fragility measures | github.com/asamallab/FinNetIndicators |
| StockMarkNetIndicator | Market instability curvature code | github.com/asamallab/StockMarkNetIndicator |
| PINA | Modular PINN framework (PyTorch) | github.com/mathLab/PINA |
| DeepXDE | PINN library for PDE solving | github.com/lululxvi/deepxde |
| PINNs (Raissi) | Original PINN implementation | github.com/maziarraissi/PINNs |
| LPPLS | Log-periodic power law singularity for bubble detection | github.com/sabato96/lppls |
| CUSP | Spectro-Riemannian GNN (ICLR 2025) | github.com/amazon-science/cusp |



## 5. RISK ASSESSMENT AND CONTINGENCIES

| Risk | Severity | Mitigation |
|---|---|---|
| Phase transition too smooth to detect geometrically | High | Use Forman-Ricci (faster, shown more sensitive by Samal et al.) alongside Ollivier-Ricci; increase N to sharpen transition |
| Vocabulary collapse theorem not provable analytically | Medium | Demonstrate empirically with rigorous simulation; frame as strong empirical regularity |
| GNRF doesn't scale to ABM-size agent graphs | Medium | Use PIORF rewiring (cheaper) or switch to Forman curvature (O(E) vs O(E × BFS)) |
| ABM simulator too slow for large-scale experiments | Low-Med | Implement in JAX for GPU vectorization; use mean-field approximation for N > 10000 |
| Neuro Ricci Flow (Masum et al. 2026) too similar | Medium | Emphasize our ABM micro-foundation (they have none); our agent graph vs. their stock graph; our tokenization component |
| NeurIPS reviewers want real-data results | High | Phase 5, Experiment 5 is dedicated to this; calibrate ABM to real markets and show transfer |



## 6. TIMELINE SUMMARY

| Week | Milestone | Deliverable |
|---|---|---|
| 1–3 | ABM simulator | Validated ABM reproducing stylized facts |
| 2–4 | Geometric module | Curvature pipeline on agent + stock graphs |
| 3–5 | Tokenization engine | Extended Kronos for price + agent sequences |
| 4–7 | Neural backbone | Trained Transformer + GNRF + PINN |
| 5–8 | Experiments | Full experiment suite with ablations |
| 7–10 | Paper | Camera-ready manuscript |

---

*This document is an executable research plan. Each section can be implemented independently and integrated via the defined interfaces (ABM → curvature pipeline → tokenizer → neural backbone → experiments).*


---

## License

This project is licensed under the [MIT License](LICENSE) (Copyright (c) 2026 Lake).

---

*This README merges the research storyline, executable implementation plan, and full methodology. The [extended NeurIPS plan](#neurips-research-plan-extended) is an archival, submission-oriented copy retained in full so no detail from the prior document is lost.*
