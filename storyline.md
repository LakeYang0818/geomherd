# GeomHerd

**Summary thesis.** Herding in financial markets can be formalized as a *geometric phenomenon on the agent interaction graph*; that geometry causally generates the patterns downstream tools (CSAD regressions, stock-correlation Ricci curvature, tokenized price models, cascade early-warning indicators) observe only as derived structure. GeomHerd specifies the primitive (Ollivier–Ricci curvature on the agent graph), relates it to existing measurements, characterizes the behavioral complexity needed to reproduce it in simulation, and maps it to forecasting and trading objectives.

**Relation to prior work.** GeomHerd builds on six lines: Cividino O(n) ABM (2023) for micro-foundation, `GraphRicciCurvature` for ORC + Ricci flow computation, Kronos (2025) for tokenization backbone, Sandhu (2016) for stock-graph baseline, Chen et al. (2013) for stylized-fact calibration, and LPPLS / TDA for early-warning baselines. The connective contribution applies Ricci-flow geometry on the agent graph (not the stock graph): features extracted under that flow (curvature distribution, neckpinch singularity timing τ_sing, effective vocabulary V_eff, intrinsic dimension d_int) encode more state information than a single scalar statistic.

**Validation strategy: dual data tracks.** ABM simulation supplies ground-truth (controllable κ, known phase transition); validation uses real markets on two parallel tracks: (a) crypto perpetuals (BTC/ETH/SOL via Coinglass + Nansen + Binance, covering LUNA 2022 and FTX 2022); (b) US equities (S&P 500 + NASDAQ-100, covering 2008 GFC, 2010 Flash Crash, 2020 COVID, 2023 SVB contagion). The ABM–real cross-check is the main credibility argument.

**Target.** NeurIPS 2026 main track.

**Reading guide.** The document follows one linear argument. Each step is tagged inline with the work type required:

- **[T] = thinking gap** — conceptual claims to pin down before implementation.
- **[M] = math gap** — formal derivations or theorems to write before claiming results.
- **[C] = code/experiment gap** — items to implement on simulated or real data.

Gaps may be mixed (e.g. **[T+M]** or **[M+C]**). Material off the main spine is collected in appendices.

---

## Table of Contents

- [Act I — The Puzzle: Why Existing Tools Cannot See Herding Until It Is Too Late](#act-i)
- [Act II — The Reframe: Herding as Geometry on the Agent Interaction Graph](#act-ii)
  - [II.1 Why the agent graph and not the stock graph](#ii-1)
  - [II.2 Why Ollivier–Ricci curvature is the right primitive](#ii-2)
  - [II.3 The CSAD bridge — geometric to statistical](#ii-3)
  - [II.4 The vocabulary-collapse bridge — geometric to information-theoretic](#ii-4)
  - [II.5 The Ricci-flow bridge — geometric to temporal (early warning)](#ii-5)
- [Act III — The Micro-Foundation: How Much Behavioral Complexity Is Enough?](#act-iii)
  - [III.1 The agent generative model](#iii-1)
  - [III.2 The Behavioral Complexity Frontier](#iii-2)
  - [III.3 Closing the loop: BCF as calibration for the geometry](#iii-3)
- [Act IV — Operationalization: Forecasting, Warning, Trading](#act-iv)
  - [IV.1 Curvature-conditioned forecasting](#iv-1)
  - [IV.2 Multi-modal early warning](#iv-2)
  - [IV.3 Curvature-aware MARL and the herding-exploiting meta-strategy](#iv-3)
- [Act V — The Real-Data Problem: From Simulated Agent Graphs to Observable Markets](#act-v)
- [Implementation Spine](#implementation-spine) — repository, dependencies, timeline, pseudocode
- [Experiment Suite, Aligned to the Spine](#experiments)
- [Risk Register](#risks)
- [Reference Inventory](#references)
- [Appendix A — Dots that Don't Yet Fit the Spine](#appendix-a)
- [Appendix B — Mathematical Cards](#appendix-b)

---

## Act I — The Puzzle: Why Existing Tools Cannot See Herding Until It Is Too Late

The motivating empirical fact is the one Cividino, Westphal & Sornette (Phys. Rev. Research, 2023) made precise: **it is the cautious rebalancing of fundamentalists, not their aggression, that transmits contagion**. When noise traders herd into asset A, fundamentalists sell A and buy B, C, D to restore target weights. That rebalancing flow attracts noise traders into B, C, D — and a cascade is born. The critical herding propensity κ_c marks the phase transition between a stable market and a fragile one. This single mechanism is enough to reproduce most of the stylized facts we care about: fat-tailed returns (α ≈ 3), volatility clustering, leverage effects, and the asymmetric contagion of sell-offs.

The puzzle is that **none of the standard tools can see the cascade forming**:

- **CSAD-style regressions** (Christie & Huang 1995; Chang, Cheng & Khorana 2000; Chiang & Zheng 2010) measure return dispersion *after returns realize*. Dang & Lin (JBF 2017) further showed the standard quadratic test is biased against detecting herding because the no-herding null is not γ₂ = 0 but γ₂ > 0. Useful but post-hoc.
- **Network-augmented CSAD** (Gong et al., Economic Modelling 2023) adds a Laplacian-energy scalar from a DCC-GARCH correlation network. Better, but it still lives on returns; the network is a *correlation* network, which is itself an output of herding.
- **Ricci curvature on stock correlation graphs** (Sandhu, Georgiou & Tannenbaum, *Science Advances* 2016; Samal et al., *Royal Soc. Open Sci.* 2021; Sánchez García & Gherghe 2024) does spike during crises, but Sánchez García & Gherghe themselves concluded the indicator is *ex post*, not predictive. Sandhu et al. attributed the spike to "the well-known herding effect" but never connected curvature to any herding measure formally.
- **Neuro Ricci Flow** (Masum et al., *IEEE Access* 2026) — closest comparand — learns a Neural ODE for Ricci flow on a financial manifold combining returns and ESG momentum. Reports 100% recall for crash precursors via hyperbolic singularities. **[T]** Limitation: *no agent-based micro-foundation* — geometry on the stock graph predicts crashes without a mechanism for why geometry moves. The framework posits agent-graph herding as cause, stock-graph geometry as effect, with the agent-graph view leading in time.
- **LPPLS** (Sornette et al.; H-LPPLS arXiv:2510.10878 2025) and **TDA bubble detectors** (Comm. Nonlinear Sci. 2024; Guritanu et al. 2025) capture super-exponential price acceleration but are model-fit-based and tend to flag bubbles late.
- **LLM agent simulations** (Li et al. arXiv:2602.07023 2026; Hansen & Lee FEDS 2025-090; arXiv:2502.15800) reach the opposite failure mode: out-of-the-box LLMs are too rational (61–97% rational decisions vs. 46–51% for humans) and herd too little (0–9% vs. ≈20%). They cannot reproduce the bubbles and crashes they are supposed to study without explicit behavioral modification.

The pattern that connects all six failure modes is: **analysis targets the wrong graph or none**. The return-correlation graph is an emergent shadow. The agent interaction graph — who copies whom, who is in whose herding cluster — is the causal object. Curvature on the agent interaction graph identifies contagion formation before returns realize.

**The foregoing summarizes GeomHerd's central thesis.**

---

## Act II — The Reframe: Herding as Geometry on the Agent Interaction Graph

### II.1 Why the agent graph and not the stock graph

**[T]** A clean way to argue this in the paper: model the data-generating process as a two-layer structure. Layer 1 is the agent graph G^A_t = (V^A, E^A_t, w^A_t), where vertices are agents and edge weights encode the strength of *behavioral coupling* (imitation, co-trading, opinion alignment under the O(n) Hamiltonian). Layer 2 is the stock graph G^S_t obtained from a sliding-window return-correlation matrix. Layer 2 is a deterministic functional of Layer 1 plus exogenous noise: a herding cluster of agents trading the same basket induces correlated returns in that basket, hence positive entries in G^S_t.

Because Layer 2 is a coarse-grained projection of Layer 1, a curvature signal that exists in Layer 1 will (a) appear in Layer 2 only after the price impact has materialized, (b) be diluted by aggregation, and (c) not identify *which subset of agents* is responsible. The agent graph keeps all three.

**Two costs of this reframe** must be confronted honestly, because reviewers will:

1. **The agent graph is not directly observable in real markets.** Treat in [Act V](#act-v); in simulation it is the ABM ground-truth object.
2. **Even in simulation, the "agent graph" is not unique.** It combines (a) the static social network (Watts–Strogatz initialization, weight-strengthened by co-trading), (b) the imitation graph implicit in the O(n) Hamiltonian nearest-neighbour sum Σ_⟨i,j⟩ σ_i·σ_j, and (c) co-trading from recent net-order-flow overlap. **[T]** The paper should define which construction is used. Default construction: *behaviorally weighted social graph*, with w^A(i,j) at t equal to the EWMA of inner-product alignment ⟨σ_i(τ), σ_j(τ)⟩ on τ ≤ t restricted to the social-network support — dynamic, smooth, and aligned with O(n) coupling.

### II.2 Why Ollivier–Ricci curvature is the right primitive

Given a weighted graph and an α-lazy random walk measure µ_x, the Ollivier–Ricci (OR) curvature of an edge (x, y) is

$$\kappa_{OR}(x,y) = 1 - \frac{W_1(\mu_x, \mu_y)}{d(x,y)}$$

where W₁ is the Wasserstein-1 distance between the one-step neighbourhood distributions and d(x,y) is the (weighted) shortest-path distance. The interpretation in our setting:

- **κ_OR(i,j) > 0**: agents i and j sit inside a tight herding cluster — their one-hop neighbourhoods overlap heavily.
- **κ_OR(i,j) < 0**: edge (i,j) bridges two clusters; cutting it disconnects the market into camps.
- **κ_OR(i,j) ≈ 0 with anomalously large w(i,j)**: a *neckpinch candidate* — a heavy load-bearing bridge between communities that do not otherwise mix. This is the geometric signature of an unstable cascade-origin edge.

Why curvature beats the alternatives:


| Primitive                                           | What it sees                                                                                  | What it misses                                                |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Degree, clustering coefficient                      | Local connectivity                                                                            | No cluster vs. bridge distinction; no metric content          |
| Spectral / Laplacian energy (LEL, Gong et al. 2023) | Aggregate network tightness                                                                   | Single scalar; no edge-level localization; no flow dynamics   |
| Persistent homology / TDA                           | Topological loops, tipping points                                                             | Coarse; expensive on dynamic graphs; no edge-level signal     |
| **OR curvature**                                    | **Cluster vs. bridge at every edge; admits flow dynamics; directly bounds metric distortion** | More expensive than Laplacian (Sinkhorn approximation needed) |
| Forman–Ricci                                        | Same qualitative information, O(\|E\|)                                                          | Less expressive than OR (Samal et al. 2021)                   |


**[T]** The paper must address multi-scale dynamical curvature (Gosztolai & Arnaudon, *Nature Comms* 2021) and Samal et al. 2021's four-curvature comparison. Samal et al. report Forman as highest-correlation with volatility/risk on stock graphs and cheaper to compute. Defense: Forman suffices on aggregated stock graphs; on the agent graph, OR's W₁ transport distinguishes uniform copying of *j* from hub structure with heterogeneous followers. Experiment design: report OR for analysis and Forman as a large-*N* fast baseline.

**[M]** Target result: the **monotonicity theorem**. Under the O(n) noise-trader Hamiltonian on fixed support graph G^A, population-mean OR curvature κ̄_OR(G^A) is monotonically non-decreasing in herding propensity κ, with a strictly positive derivative jump at κ = κ_c. Sketch: at κ < κ_c, alignment ⟨σ_i, σ_j⟩ is O(1/√N) (paramagnetic), neighbourhoods µ_i, µ_j near uniform on N(i), N(j), and W₁(µ_i, µ_j) ≈ d(i,j). At κ > κ_c, spontaneous symmetry breaking (Cividino et al. 2023; Raseta et al. 2025) yields finite alignment ⟨σ_i, σ_j⟩ → m_∞ > 0, mass concentrates along magnetization, W₁ shrinks, κ_OR rises. The κ_c jump follows Landau analysis V(φ) = a₂φ² + a₄φ⁴ with a₂ ∝ (T − T_c). This supports interpreting curvature as "herding intensity."

### II.3 The CSAD bridge — geometric to statistical

Cross-sectional absolute deviation (Chang–Cheng–Khorana) is the workhorse herding statistic:

$$CSAD_t = \frac{1}{N}\sum_i |r_{i,t} - r_{m,t}|$$

The standard test regresses CSAD_t on |R_m,t| and R²_m,t and looks for a significantly negative quadratic coefficient γ₂.

**[M]** *Derivation sketch (to expand in the paper).* Under the ABM, conditional on allocation vectors {σ_i}, individual return r_{i,t} = Σ_k σ_{i,k}(t) · r_k(t) + ε_{i,t}. Market return r_{m,t} = (1/N) Σ_i r_{i,t}. Substitution yields:

$$CSAD_t = \frac{1}{N}\sum_i \left| (\sigma_i - \bar\sigma)^\top r_t + (\epsilon_i - \bar\epsilon) \right|$$

In the mean-field limit, ⟨(σ_i − σ̄)·(σ_j − σ̄)⟩ = 1 − m² where m = ‖⟨σ̄⟩‖ is the order parameter. The OR curvature of the agent graph in the mean-field limit is, by the monotonicity theorem of II.2, a strictly increasing function f(m²); in the simplest two-state approximation κ̄_OR ≈ m². Substituting and concentrating on the high-volatility regime where the σ-cross-section dominates the noise:

$$CSAD_t \approx \sigma_\epsilon \sqrt{1 - \kappa^{(\text{eff})}_{OR}(t)}$$

This is the bridge formula. **[M]** What needs filling in: (i) the precise definition of κ^{(eff)}_OR (population mean over the dynamic agent graph, with appropriate weighting by trading volume), (ii) the validity range — this holds for n ≥ 2 O(n) opinion vectors, the n=1 Ising case needs a separate calculation, (iii) regime-dependence: in the supercritical phase the formula starts to break because m² approaches 1 and CSAD floors at noise level σ_ε.

**[C]** *Empirical companion experiment.* Run the ABM at 30 values of κ ∈ [0.3, 3.0] × 100 trials each. At each (κ, trial) compute CSAD_mean and κ̄_OR, fit CSAD = a(1 − κ̄_OR)^b + c, target R² > 0.8. Then run the augmented regression

$$CSAD_t = \alpha + \gamma_1 |R_{m,t}| + \gamma_2 R_{m,t}^2 + \gamma_3 \bar\kappa_{OR}(t) + \varepsilon_t$$

against the Gong et al. 2023 Laplacian-energy specification on identical data; show γ₃ < 0 with higher significance and incremental R² over the LEL specification. Granger-test that κ̄_OR leads CSAD by 5–20 timesteps.

This contribution alone closes Gap G2 and makes the paper publishable on its own merits.

### II.4 The vocabulary-collapse bridge — geometric to information-theoretic

Section II.3 relies on the agent graph. A complementary goal is a herding signature computable from *price data alone* (reviewer/regulator settings without an agent graph). Route: discrete tokenization.

Following Kronos (Shi et al., AAAI 2026; GitHub `shiyu-coder/Kronos`, 14.7k★) and TOTEM (TMLR 2024), tokenize each K-line x_t = (o_t, h_t, l_t, c_t, v_t) into a hierarchical pair (c_t, f_t) where c_t is a coarse code (regime-like) and f_t is a fine code (within-regime detail). Standard VQ-VAE loss with straight-through estimator; alternative is Kronos's Binary Spherical Quantization (BSQ) which gives an implicit codebook of size 2^L without learned codebook parameters.

Define the **effective vocabulary**

$$V_{\text{eff}}(\kappa) = \exp(H(p)) = \exp\left(-\sum_k p_k \log p_k\right)$$

over the empirical token distribution p over a window. V_eff equals the codebook size K when tokens are used uniformly and collapses to 1 when one token dominates.

**[T+M]** *The conjecture.* As the herding propensity κ approaches κ_c, V_eff(κ) drops sharply — heavy concentration of probability mass on a small set of "herding tokens." Heuristically: when agents synchronize, joint allocation σ_i ≈ σ̄ for most i, so the per-step return distribution becomes nearly degenerate (a few dominant directions in the n-asset return space), so the optimal codebook concentrates its mass on the few codes that cover those directions. Information-theoretically, the entropy H(p_κ) is upper-bounded by the entropy of the realized return path, which by Pinsker / log-Sobolev arguments is bounded by the variance shrinkage induced by alignment — i.e. by 1 − m² ≈ 1 − κ̄_OR. So we expect dV_eff/dκ to diverge at κ_c in the same way the susceptibility diverges in mean-field theory.

This is a *conjecture*, not a theorem. The math gap to fill:

1. **[M]** Bound H(p) above by a function of m (or equivalently κ̄_OR) that diverges at κ_c.
2. **[M]** Show this bound is approached in the rate-distortion-optimal codebook (i.e. the Kronos-trained codebook, in the limit of large training data).

**[C]** *Empirical companion.* Train a Kronos-style hierarchical VQ-VAE on each ABM regime, measure V_eff(κ), fit a power-law / kink curve, and compare to a baseline that uses only return-volatility V_ret as the herding proxy. Ablation: standard VQ-VAE vs. BSQ, with vs. without the hierarchical (coarse, fine) split.

**Why this matters even if the math gap is hard to close fully:** an empirically measurable, single-asset, model-free herding index that does not need the agent graph. This is the indicator the regulator can run on real S&P 500 data without ever instantiating an ABM.

### II.5 The Ricci-flow bridge — geometric to temporal (early warning)

The discrete (Ollivier-)Ricci flow on a weighted graph is

$$w^{(s+1)}(x,y) = w^{(s)}(x,y) \cdot (1 - \varepsilon \cdot \kappa_{OR}^{(s)}(x,y))$$

Positively curved edges (intra-cluster) contract; negatively curved edges (bridges between clusters) stretch; zero-curvature edges with anomalously high weight are *neckpinch candidates*. Iterating the flow makes them numerically singular. **[T]** Bai, Lin & Lu (Amer. J. Math 2024) proved existence and uniqueness for *normalized continuous-time* OR flow on weighted graphs; here the agent graph co-evolves with the ABM. Run flow on snapshot G^A_t to surface upcoming neckpinches. Global convergence is unnecessary — near-singular structure must appear faster than the market dynamics that realize the cascade.

Define the **singularity timing**

$$\tau_{\text{sing}}(t) = \inf s > 0 : \exists (x,y) \text{ with } |\kappa_{OR}^{(s)}(x,y)| < \varepsilon_{\text{neck}} \text{ and } w^{(s)}(x,y) > \mu_w + 2\sigma_w $$

Interpretation: at the current snapshot G^A_t, how many flow iterations does it take to surface a neckpinch? A short τ_sing means the agent graph is on the verge of fragmenting between two heavily-coupled clusters — i.e. on the verge of a cascade.

**[T]** Two issues to think through carefully before publishing:

1. Threshold ε_neck and heavy-edge condition w > μ_w + 2σ_w are coupled and non-stationary under flow. Define them on *flow-normalized* quantities (e.g. relative to edge weights at iteration s, not at snapshot time). **[M]** Replace absolute thresholds with z-scores from the (κ, w) distribution at each flow step.
2. τ_sing is sensitive to the discretization step ε. Sweep ε ∈ {0.01, 0.05, 0.1, 0.2}; report sensitivity.

**[M]** Stronger target: a **bound on cascade arrival time in market timesteps as a function of τ_sing in flow iterations**. The flow timestep ε corresponds to some effective temperature decrement; the ABM Metropolis dynamics correspond to a parallel "actual" temperature drift. A first-order matching argument should give

$$T_{\text{cascade}} - t \sim C(\varepsilon, \beta, N) \cdot \tau_{\text{sing}}(t)$$

for a known constant. This is the analytical version of the empirical "5–50 trading day lead time" claimed in the operational section. Even a heuristic version of this would carry a lot of weight.

**[C]** Real-world early-warning benchmark: run τ_sing alongside LPPLS (Boulder-Investment-Technologies/lppls), TDA persistence (Guritanu et al. 2025), VIX, and CSAD on S&P 500 (1998–2025), targeting dot-com (2000), GFC (2008), flash crash (2010), COVID (2020), SVB contagion (2023). Measure AUC for cascade prediction at 10/20/50-step horizons. Also reproduce the Sandhu et al. 2016 stock-graph curvature spike — and demonstrate the agent-graph (or its observable proxy from Act V) leads it.

---

## Act III — The Micro-Foundation: How Much Behavioral Complexity Is Enough?

Act II gives us a primitive (κ_OR on the agent graph) and three downstream connections (CSAD, V_eff, τ_sing). All three are derived under the ABM. So the ABM has to be *right*: rich enough to generate empirically realistic herding, simple enough not to overfit. This is where the Behavioral Complexity Frontier enters.

### III.1 The agent generative model

Three literature lineages are merged into one model:

- **Chen, Zheng & Tan (PLOS ONE 2013)** — asymmetric trading and herding intensity (P_trade^bull ≠ P_trade^bear; D^bull ≠ D^bear). Calibrated to S&P 500, Nikkei, FTSE, DAX, Hang Seng, Shanghai. Reproduces leverage and anti-leverage effects. Multi-level extension (Sci. Reports 2015) layers stock/sector/market herding.
- **Cividino, Westphal & Sornette (Phys. Rev. Research 2023)** — O(n) vector Hamiltonian for noise traders coupled to fundamentalists with portfolio rebalancing. Phase transition at κ_c, mean-field κ_c = n/(βN).
- **Li et al. (arXiv:2602.07023, 2026)** — LLM agents with persona-encoded behavioral traits (loss aversion, herding, wealth differentiation, price misalignment). Partial behavioral consistency.

The merged model has four agent classes — fundamentalists (CARA, rebalancing), noise traders (O(n) Metropolis with asymmetric trading), opportunistic herders (style-switching à la Li et al.), market makers (inventory-based) — and a dynamic weighted social graph initialized as Watts–Strogatz, strengthened by co-trading. The full equation set is in [Appendix B](#appendix-b); the operationally important fact is that every agent carries a **persona vector** p_i ∈ ℝ^K encoding K behavioral dimensions. K is the knob.

### III.2 The Behavioral Complexity Frontier

**[T]** *The framing as a scaling law.* Neural scaling laws (Kaplan et al. 2020) replaced informal scaling advice with explicit tradeoff curves for LLMs. Behavioral simulation faces a similar tension: zero-intelligence agents underfit stylized facts; unconstrained LLM personas yield inconsistent behavior (Mehta arXiv:2602.11619 2026). A behavioral-complexity scaling law would state that tradeoff in parametric form.

Define **fidelity**

$$F(K) = 1 - d(S_K, S_{\text{empirical}})$$

where K is the number of behavioral dimensions in the persona vector, S_K is the vector of stylized facts produced by simulation at complexity K (fat-tail exponent α, Hurst exponent H, volatility-clustering ACF, leverage correlation L(τ), CSAD coefficient γ₂, cascade frequency, bubble amplitude), and S_empirical is the corresponding empirical vector from a benchmark index basket. The distance d is normalized Euclidean (or Wasserstein, on distributional facts). Higher F is better; F = 1 is perfect reproduction.

**[M]** *The scaling-law conjecture.*

$$F(K) = F_{\max}\left(1 - e^{-\lambda K}\right) + \varepsilon(K)$$

with ε(K) increasing in K (overspecified personas produce inconsistency noise). The optimal complexity is

$$K^* = \arg\max_K [F(K) - c \cdot K]$$

for a computational-cost parameter c. The argument for the exponential-saturation form: each new behavioral dimension explains a fraction λ of the residual unexplained variance in the stylized-fact vector — a standard sequential-information-gain argument familiar from PCA and decision-tree splits. The noise term ε(K) follows a different mechanism (overspecification → more inconsistent agent decisions → more noise in the simulated stylized facts) and grows roughly linearly in K under a constant-noise-per-dimension assumption.

This functional form is *posited*, not derived from first principles. Reviewers will push: "why exponential saturation and not power-law?" **[T]** Defend the functional choice (or state it explicitly as the minimal two-parameter family capturing diminishing returns) and report empirical fits including alternative families.

**The behavioral dimensions catalog** organizes the candidate dimensions into five tiers:

1. **Tier 1 (K=2–4)** — risk aversion (CARA γ_i), herding propensity κ_i, loss aversion λ_loss, fundamental vs. technical style.
2. **Tier 2 (K=5–8)** — disposition effect, overconfidence, anchoring, recency bias.
3. **Tier 3 (K=9–16)** — zero-sum mindset z_i (Andrews-Fearon & Gotz 2024; Davidai & Tepper 2023), wealth differentiation sensitivity, social status seeking, narrative sensitivity, regret aversion.
4. **Tier 4 (K=17–32)** — ambiguity aversion, mental accounting, attention bias, mood effects, confirmation bias.
5. **Tier 5 (K=33–128)** — full bias encyclopedia: endowment effect, status quo, home bias, familiarity, representativeness, availability, framing, sunk cost, gambler's fallacy, money illusion, …

**[C]** *The BCF experiment.* Sweep K ∈ {2, 4, 6, 8, 12, 16, 24, 32, 64, 128}. At each K, run 100 ABM trials with N=500, n=4, T=5000. For LLM-instantiated agents, encode persona via structured prompts; for classical agents, encode via utility-function modifications and decision-rule modifiers. Measure S_K against six benchmark indices (S&P 500, Nikkei, FTSE, DAX, Hang Seng, Shanghai — inheriting the Chen et al. 2013 calibration set). Fit F(K) and identify K* with bootstrap CI. Ablation: at K > K*, drop each dimension individually to identify the most/least impactful.

Expected K* ≈ 6–12. If we find this, the message is targeted behavioral engineering beats both minimalism and maximalism. If K* turns out higher (say 20–30), the message is: standard ABMs are systematically too simple, and the LLM-agent literature is right to push richer personas. Either outcome is publishable; this is a good experiment.

### III.3 Closing the loop: BCF as calibration for the geometry

The original proposal listed BCF as an independent contribution. The cleaner story is that **BCF tells us what K to use in the ABM that generates the agent graphs that Act II's curvature primitive lives on**. This makes BCF a *calibration tool* for the rest of the framework, not a parallel arc.

The closure has three concrete coupling claims:

1. **[C]** As K rises toward K*, the simulated curvature distribution κ̄_OR^{(sim)}(t), V_eff^{(sim)}(t), τ_sing^{(sim)}(t) converge to their empirical counterparts on benchmark data. Beyond K*, they drift apart again because over-specified personas inject noise.
2. **[C]** The CSAD-curvature R² (Section II.3) is maximized near K*. This is a falsifiable prediction: the bridge is tightest at the right level of behavioral richness.
3. **[T]** *Conceptual payoff for AI monoculture risk.* If real markets are at some empirical K_emp, then a population of LLM trading agents at K_LLM ≪ K_emp (which the Hansen & Lee evidence suggests) will *under-herd* in normal regimes but may produce different, synchronized failure modes in stress regimes. The BCF gives us a quantitative way to talk about this, linking back to the FSB 2024 / IMF 2024-25 monoculture concerns.

---

## Act IV — Operationalization: Forecasting, Warning, Trading

The framework now comprises a primitive (curvature), three bridges (CSAD, V_eff, τ_sing), and calibrated micro-foundations (BCF-selected K). Three deployment modes follow.

### IV.1 Curvature-conditioned forecasting

**Architecture.** A decoder-only Transformer (6 layers, 8 heads, d_model = 256, context length 512 ≈ 170 timesteps × 3 tokens per step) over the joint token sequence

$$T = (c_1, f_1, a_1, c_2, f_2, a_2, \dots)$$

with c_t coarse price token, f_t fine price token, a_t agent-action-summary token. At each step the embedding is augmented with a geometry side-channel

$$\text{embed}*t = E[\text{token}t] + PE(t) + \text{Linear}{\text{geo}}(g_t), \quad g_t = (\bar\kappa_t, \text{Var}*\kappa(t), C(t), d_{\text{int}}(t), \tau_{\text{sing}}(t))$$

The factorization is autoregressive with separate heads for coarse, fine, and action tokens. Cross-entropy loss.

**[C]** *Why this should beat baselines.* Baselines: (a) Kronos (price tokens only, fine-tuned), (b) price + action tokens without geometry, (c) GARCH on returns, (d) LSTM on returns. The mechanism of improvement is regime-awareness: knowing κ̄_t and τ_sing_t lets the model condition its return distribution on the proximity to the phase transition, which standard models don't see.

**[C]** *Counterfactual generation.* With geometry as an explicit input, sample paths under counterfactual κ̄ (e.g. doubled κ̄ over the next 50 steps). GARCH, LSTM, and vanilla Kronos lack this interface; use samples as stress scenarios for the IV.3 meta-strategy.

**Relationship to GNRF and PINN.** **[T]** A point of confusion in the original document was that three forecasting modules (Transformer, GNRF, PINN) were proposed in parallel without a clear relationship. Resolution:

- **Transformer** is the *primary forecaster* over price + action tokens conditioned on geometry. It is what we benchmark against TSFM baselines (Kronos, TimesFM, Chronos).
- **GNRF (Graph Neural Ricci Flow, Chen et al. ICLR 2025; PIORF, Yu et al. ICLR 2025 GitHub `yuyudeep/piorf`)** is a *complementary* node-level predictor on the agent graph, predicting next-step actions per agent and graph-level regime. Its outputs feed into the action-token tokenizer for the Transformer; they are also of independent interest for studying *which agents* will move next. GNRF is the agent-graph analogue of the Transformer's price-graph prediction.
- **PINN (DeepXDE-based)** is for the *inverse problem*: given observed price trajectories, infer the latent herding propensity κ at the mean-field Fokker–Planck level. This is what makes the framework usable on real data without a directly observable agent graph (see Act V).

So: Transformer is the workhorse forecaster, GNRF generates richer agent-level signals that feed it, PINN closes the gap to real data.

### IV.2 Multi-modal early warning

The early warning system is a triplet:

- **τ_sing** trend (Ricci-flow neckpinch timing, IV.5)
- **V_eff** drop rate (vocabulary collapse, II.4)
- **dκ̄/dt** sustained positive (curvature concentration, II.2)

Combined into a single fragility score F_t = w_1 · g_1(τ_sing) + w_2 · g_2(V_eff) + w_3 · g_3(dκ̄/dt), with monotone gauge functions g_i. **[C]** Calibration: weights are learned by logistic regression against historical cascade events; or, more interestingly, by a small Transformer head on the geometry features that outputs a fragility score directly — keeping the framework end-to-end differentiable.

Benchmark against VIX, CSAD alone, LPPLS, TDA-based signals. Targets and metrics are in [Experiments § E3](#experiments).

### IV.3 Curvature-aware MARL and the herding-exploiting meta-strategy

**Why MARL.** The standard ABM gives you noise-trader heuristics. To produce a *trading agent* that exploits herding geometry, we let an RL agent inhabit the ABM as one of its participants and learn the policy. The reward shaping uses the ZSM framework:

$$R_i(t) = r_{\text{portfolio},i}(t) - z_i \cdot \max(0, \bar r_{\text{others}}(t) - r_{\text{portfolio},i}(t)) + \lambda_{\text{curv}} \cdot \mathbb{1}[\kappa_{OR}^{\text{local}}(i,t) > \kappa_{\text{warn}} \wedge \text{exitedposition}]$$

The first term is raw return. The second is the ZSM penalty (Andrews-Fearon & Gotz 2024; Davidai & Tepper 2023; Hughes et al. NeurIPS 2018). The third is the *curvature-awareness bonus* — a small reward for exiting positions whose neighbourhood has just become positively curved. PPO with centralized critic and decentralized actors. Observation: (own portfolio, prices, σ_i, κ_OR^local, degree, C). Action: {strong_sell, sell, hold, buy, strong_buy}.

**[C]** *Ablation that settles the contribution.* Two policies:

- **A** — observation excludes (κ_OR^local, C, τ_sing). Trained with same reward, same architecture.
- **B** — full observation with curvature side-channel.

Train both on identical ABM trajectories. Evaluate on held-out trajectories with regimes in {subcritical, near-critical, supercritical}. Metrics: Sharpe, max drawdown, cascade-participation rate (fraction of cascades the agent gets caught in), portfolio turnover. Hypothesis: B dominates A specifically in near-critical and supercritical regimes; in subcritical it should be roughly equivalent (curvature carries no information when there is no herding to detect).

**The meta-strategy.** A higher-level wrapper that uses the curvature classifier and the trained policy to enact a **"dragon-rider" strategy** (Westphal & Sornette 2020) with geometric signals:

1. Detect regime via curvature classification (subcritical / approaching-critical / supercritical).
2. In subcritical: fall back to standard mean-reversion / factor strategies.
3. In approaching-critical (τ_sing declining): identify the largest herding cluster via Ricci-flow surgery; go with its direction (ride the bubble); set exit triggers τ_sing < τ_threshold or V_eff < V_threshold.
4. At cascade onset: exit all herding-correlated positions; go long volatility.
5. Post-cascade: enter contrarian positions in oversold assets.

**[C]** *Live-validation plan.* (i) Backtest on ABM-generated data across all three regimes. (ii) Backtest on real S&P 500 (2000–2025), with the geometry pipeline using whatever observable proxy for the agent graph we have from Act V. (iii) Six-month paper trading on US equities via Interactive Brokers API. Track: annualized return, Sharpe, max drawdown, cascade-avoidance rate.

**[T]** *Disclosure for the paper:* (i)–(ii) are research backtests with full information; (iii) is a real-money-disabled forward test. The text should not claim live profitability; it should argue reduced cascade exposure versus curvature-blind comparators.

---

## Act V — The Real-Data Problem: From Simulated Agent Graphs to Observable Markets

This section was thin in the original proposal and attracts reviewer scrutiny. The core object — the agent interaction graph — is not directly observable; the paper must specify an operational substitute.

**[T]** *Three observable proxies, ranked by quality and availability.*

1. **13F filings (institutional holdings, US).** Quarterly snapshots of every >$100M institutional holding. Construct an agent graph where vertices are funds and edge weights are co-holding overlap (e.g. cosine similarity between portfolio vectors). Coarse temporal resolution but very high coverage. Xupeng Chen (arXiv:2604.03272 2026) used 99.5M 13F holdings to validate algorithmic-herding tail-loss amplification of 18–54% — this is the reference dataset and we can cite it directly.
2. **Order-book / co-trading proxies (high-frequency).** Edges weighted by lead-lag co-direction of net order flow within short windows. Requires TAQ or Lobster data; finer temporal resolution; agents = brokers/strategies, not investors.
3. **Social trading platform graphs.** eToro and similar publish copy-trading edges directly. Heimer & Simon (SSRN 2022); Pelster & Hofmann (JBF 2018). Smaller scale and specific population, but the agent graph is *literally observable*.

**[C]** *The Real-Data Validation Pipeline.*

- *Step 1 — Sandhu reproduction.* Compute OR curvature on the S&P 500 stock-correlation graph (1998–2025). Reproduce the spike pattern at 2000 / 2008 / 2010 / 2020 / 2023.
- *Step 2 — 13F-derived agent graph.* Build the quarterly fund co-holding graph. Compute κ̄_OR(t). Test whether it leads the stock-graph curvature by 1–4 quarters around the same events.
- *Step 3 — Augmented CSAD on real data.* Run CSAD_t = α + γ_1|R_m| + γ_2 R²_m + γ_3 κ̄_OR(t) + ε_t against the Gong et al. 2023 LEL specification. Show γ_3 < 0 with higher significance and incremental R² over LEL.
- *Step 4 — V_eff from Kronos on price data only.* Run a Kronos tokenizer on the S&P 500 / NASDAQ daily series; compute V_eff over rolling windows; show drops at all five crisis events. This is the indicator that needs no agent graph and no proprietary data — the regulator-friendly version.
- *Step 5 — PINN inverse problem.* Use the DeepXDE-based PINN from IV.1 to infer κ(t) directly from observed prices via the Fokker–Planck inverse problem. This produces an agent-graph-free estimate of the herding propensity, and we benchmark it against the 13F-derived κ̄_OR.

**[T]** *The honest synthesis we owe the paper.* The full GeomHerd geometry — agent graph curvature, Ricci flow on the agent graph, neckpinch surgery for cascade origins — is realized only in simulation. On real data we have *partial* realizations: 13F gives coarse curvature, V_eff gives a model-free indicator, the PINN gives a mean-field inferred κ. The framework's value is that all four (simulated agent-graph curvature, 13F curvature, V_eff, PINN κ) line up on the same scale and in the same direction across known historical episodes. That's the cross-modality coherence claim, and it's the one we can test rigorously.

---

## Implementation Spine

### Repository structure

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
│   │   ├── engine.py            # JAX-vectorized main loop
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
│   │   ├── curvature.py         # OR (via GraphRicciCurvature) + Forman
│   │   ├── ricci_flow.py        # Discrete flow + neckpinch surgery + τ_sing
│   │   ├── dimension.py         # MLE intrinsic dimension (Facco et al. 2017)
│   │   ├── csad_bridge.py       # Bridge regression + Granger tests
│   │   └── metrics.py           # Aggregate fragility metrics
│   ├── tokenizer/
│   │   ├── hierarchical_vq.py
│   │   ├── action_tokenizer.py
│   │   ├── joint_sequence.py
│   │   └── vocab_collapse.py    # V_eff computation
│   ├── neural/
│   │   ├── transformer.py       # Curvature-conditioned predictor
│   │   ├── gnrf.py              # Graph Neural Ricci Flow
│   │   ├── pinn.py              # Fokker-Planck (DeepXDE), forward + inverse
│   │   └── marl.py              # Curvature-aware PPO (Stable-Baselines3)
│   ├── strategy/
│   │   ├── meta_strategy.py     # Dragon-rider with geometric signals
│   │   ├── early_warning.py     # τ_sing + V_eff + dκ̄/dt fragility score
│   │   └── live_trading.py      # Interactive Brokers paper-trading wrapper
│   ├── bcf/
│   │   ├── complexity_sweep.py
│   │   ├── fidelity_metrics.py  # Stylized-fact comparison
│   │   └── scaling_law.py       # F(K) fit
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

### Dependencies

Core: `numpy>=1.24`, `scipy>=1.11`, `jax[cuda]>=0.4.20`, `networkx>=3.0`.
Geometry: `GraphRicciCurvature>=0.5.3`, `scikit-learn>=1.3`.
Neural: `torch>=2.1`, `vector-quantize-pytorch>=1.14`, `torchdiffeq>=0.2.3`, `transformers>=4.35`, `deepxde>=1.10`.
RL: `stable-baselines3>=2.2`, `gymnasium>=0.29`.
Financial: `qlib` (Kronos fine-tuning), `lppls`.
Infra: `hydra-core>=1.3`, `wandb>=0.16`, `pandas>=2.0`, `matplotlib>=3.8`.

### Key external repositories we lean on


| Component          | Repo                                         | Use                                 |
| ------------------ | -------------------------------------------- | ----------------------------------- |
| ORC + Ricci flow   | `saibalmars/GraphRicciCurvature`             | Core curvature pipeline             |
| K-line tokenizer   | `shiyu-coder/Kronos` (14.7k★)                | Tokenizer backbone + baseline       |
| VQ-VAE             | `lucidrains/vector-quantize-pytorch` (3.2k★) | Custom tokenizer                    |
| Curvature GNN      | `yuyudeep/piorf`                             | Curvature-based graph rewiring      |
| PINN               | `lululxvi/deepxde` (4k★)                     | Fokker–Planck PDE forward + inverse |
| LPPLS              | `Boulder-Investment-Technologies/lppls`      | Bubble baseline                     |
| Multi-agent LLM    | `TauricResearch/TradingAgents` (8.7k★)       | LLM agent baseline                  |
| Financial networks | `asamallab/StockMarkNetIndicator`            | MST + Forman–Ricci on stock graph   |


### Timeline (10 weeks to NeurIPS submission, plus paper-trading deployment after)


| Week | Phase                            | Deliverable                                                            |
| ---- | -------------------------------- | ---------------------------------------------------------------------- |
| 1–3  | ABM engine + 6-index calibration | Validated ABM reproducing stylized facts (Chen et al. 2013 benchmarks) |
| 2–4  | Geometric pipeline               | OR + Forman curvature, Ricci flow, surgery, τ_sing on agent graph      |
| 3–4  | CSAD bridge                      | E2 — empirical validation of CSAD ≈ σ_ε √(1 − κ̄_OR)                   |
| 3–5  | Tokenizer + V_eff                | Hierarchical VQ + BSQ; vocab-collapse measurement                      |
| 4–6  | BCF sweep                        | E5 — F(K) curve, K* with bootstrap CI                                  |
| 4–7  | Neural backbone                  | Transformer + GNRF + PINN trained                                      |
| 5–7  | MARL                             | Curvature-aware policies; ablation A vs. B                             |
| 5–8  | Full experiment suite            | All 10 experiments with ablations                                      |
| 7–9  | Real-data pipeline               | E7 — Sandhu reproduction, 13F curvature, augmented CSAD                |
| 8–10 | Paper writing                    | Camera-ready manuscript                                                |
| 10+  | Live trading                     | Paper-trading deployment (post-submission)                             |


### Six core algorithms in pseudocode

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

## Experiment Suite, Aligned to the Spine


| #                                        | Goal                                                                                                                         | Acts it serves | Gap kind  |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | -------------- | --------- |
| **E1** Phase-transition characterization | Show all observables (κ̄, Var_κ, V_eff, d_int, C, cascade freq, γ₂) inflect at κ_c                                           | II.2, II.4     | **[C]**   |
| **E2** CSAD–curvature bridge             | Validate CSAD ≈ σ_ε √(1 − κ̄_OR), R² > 0.8; Granger lead 5–20 steps; beat Gong et al. 2023 LEL                               | II.3           | **[M+C]** |
| **E3** Early-warning benchmark           | AUC for cascade prediction at 10/20/50 horizons against (Sandhu stock-graph, LPPLS, VIX, CSAD)                               | II.5, IV.2     | **[C]**   |
| **E4** Forecasting                       | Curvature-conditioned Transformer beats (Kronos, price+action no-geo, GARCH, LSTM) on RankIC, MAE, dir-accuracy              | IV.1           | **[C]**   |
| **E5** Behavioral Complexity Frontier    | F(K) curve, K*, dimension-drop ablation                                                                                      | III.2, III.3   | **[T+C]** |
| **E6** MARL ablation                     | Curvature-aware (B) > curvature-blind (A) in near-critical/supercritical regimes                                             | IV.3           | **[C]**   |
| **E7** Real-data validation              | Sandhu reproduction; 13F-graph leads stock-graph; augmented CSAD beats LEL; V_eff drops at 5 crises; PINN-inferred κ matches | Act V          | **[C]**   |
| **E8** Vocabulary collapse               | V_eff(κ) curve with sharp drop at κ_c                                                                                        | II.4           | **[M+C]** |
| **E9** Meta-strategy                     | Sharpe / max-DD / cascade avoidance on ABM, S&P 500 backtest, 6-mo paper trade                                               | IV.3           | **[C]**   |
| **E10** Singularity timing               | Precision/recall for cascade prediction at various τ_sing thresholds                                                         | II.5           | **[M+C]** |


Each experiment maps to a specific contribution, and the gap-kind column tells us what infrastructure has to exist before it can run.

---

## Risk Register


| Risk                                                           | Severity   | Mitigation                                                                                                                                                                      |
| -------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Masum et al. (2026) Neuro Ricci Flow too similar               | Medium     | Differentiators: ABM micro-foundation; agent vs. stock graph; tokenization + MARL + BCF absent in their work. Position as a mechanistic account of their observed geometric effects. |
| Phase transition too smooth to detect geometrically            | High       | Use Forman–Ricci alongside OR (Samal et al. 2021 found Forman more sensitive on financial graphs); increase N. Run E1 early to know if the signal is there.                     |
| CSAD–curvature bridge R² insufficient                          | Medium     | Frame as strong empirical regularity; show it improves over Gong et al. LEL even if not at the conjectured 0.8.                                                                 |
| BCF scaling law noisy                                          | Medium     | 100+ trials per K; bootstrap CI; alternative functional families reported. Even a noisy curve with identifiable K* is publishable.                                              |
| Kronos BSQ vs. standard VQ-VAE choice                          | Low        | Test both. BSQ scales better, VQ-VAE more interpretable.                                                                                                                        |
| GNRF doesn't scale to ABM-size graphs                          | Medium     | Use PIORF rewiring or fall back to Forman curvature for large N.                                                                                                                |
| ABM simulator too slow                                         | Low–Medium | JAX GPU vectorization; mean-field approximation for N > 10000.                                                                                                                  |
| Reviewers want real-data results                               | High       | E7 + E9 directly address; calibrate ABM to real markets; Sandhu reproduction.                                                                                                   |
| Live trading generates losses                                  | Low        | Paper trading only; backtested first; position-sizing limits.                                                                                                                   |
| Li et al. (2026) comparison                                    | High       | Show BCF subsumes their 4-dimension analysis; we provide what they call "missing complex behavioral features."                                                                  |
| Gong et al. (2023) LEL comparison                              | Medium     | Show OR curvature dominates LEL in augmented CSAD (higher R², earlier signal).                                                                                                  |
| Vocabulary collapse theorem not provable analytically          | Medium     | Demonstrate empirically with 30×100 grid; frame as strong regularity supported by mean-field heuristic.                                                                         |
| **Agent graph not observable on real data**                    | **High**   | **Act V's three-proxy approach (13F, order-book, social-trading); PINN inverse problem; V_eff as model-free fallback.**                                                         |
| **τ_sing threshold instability under flow**                    | **Medium** | **Replace absolute thresholds with z-scores measured against per-iteration distribution; sensitivity sweep over ε.**                                                            |
| **BCF functional form (exponential saturation) defensibility** | **Medium** | **Report multiple families (exponential, power-law, log); frame chosen form as simplest two-parameter family.**                                                                 |


The last three rows are gaps that the original document's risk register did not surface but that any careful reviewer will.

---

## Reference Inventory

### Herding detection (empirical)

1. Christie & Huang (1995) — CSSD
2. Chang, Cheng & Khorana (2000) — CSAD ★★★★★
3. Chiang & Zheng (2010) — international herding contagion
4. Hwang & Salmon (2001, 2004) — HS beta-dispersion model
5. Gong, Li, Wang & He (Economic Modelling 2023) — CSAD + Laplacian energy ★★★★★
6. Nguyen & Crane (PLOS ONE 2025) — community-level herding
7. ASEAN BiLSTM herding (ScienceDirect 2025) — ML-predicted CSAD
8. Bikhchandani & Sharma (IMF 2001) — survey
9. Dang & Lin (JBF 2017) — CSAD null bias correction

### Agent-based models

1. Chen, Zheng & Tan (PLOS ONE 2013) — asymmetric trading + herding ★★★★★
2. Chen, Tan & Zheng (Sci. Reports 2015) — multi-level herding ★★★★★
3. Cividino, Westphal & Sornette (Phys. Rev. Research 2023) — O(n) ABM ★★★★★
4. Cont & Bouchaud (2000) — random graph herding
5. Alfarano, Lux & Wagner (2005) — asymmetric herding estimation
6. Kaizoji, Leiss, Saichev & Sornette (2015) — super-exponential bubbles
7. Westphal & Sornette (2020) — dragon-rider arbitrageurs
8. Sornette (Rep. Prog. Phys. 2014) — physics + financial economics review
9. Raseta, Silver & Bazarova (IEEE Access 2025) — multicomponent Ising + bounded rationality
10. Giorgio (arXiv:2504.19050, 2025) — Bornholdt spin model on S&P 500
11. Xupeng Chen (arXiv:2604.03272, 2026) — algorithmic herding + systemic risk; 99.5M 13F holdings ★★★★

### LLM agents in finance

1. Li et al. (arXiv:2602.07023, 2026) — behavioral consistency + style switching ★★★★★
2. Hansen & Lee (FEDS 2025-090) — LLM herding experiment ★★★★
3. LLM Trading (arXiv:2502.15800, 2025) ★★★★
4. TradingAgents — Xiao et al. (arXiv:2412.20138, 2025)
5. QuantAgents (EMNLP 2025 Findings)
6. Mehta (arXiv:2602.11619, 2026) — LLM behavioral inconsistency
7. IMF (2024, 2025) — AI in securities markets
8. Financial Stability Board (2024) — AI model monoculture

### Ricci curvature / geometry

1. Sandhu, Georgiou & Tannenbaum (Sci. Adv. 2016) — foundation paper ★★★★★
2. Samal et al. (Royal Soc. Open Sci. 2021) — four curvatures compared ★★★★★
3. Srinivasan (arXiv:2510.15942, 2025) — Ricci flow surgery on NASDAQ ★★★★★
4. Masum et al. (IEEE Access 2026) — Neuro Ricci Flow ★★★★★ (closest competitor)
5. Sánchez García & Gherghe (arXiv:2405.07134, 2024)
6. Gosztolai & Arnaudon (Nature Comms 2021) — multi-scale dynamical curvature
7. Ni et al. (Sci. Reports 2019) — Ricci flow community detection
8. Ollivier (2009) — Ricci curvature of Markov chains
9. Jost & Liu (2014) — curvature-dimension inequalities
10. Bai, Lin & Lu (Amer. J. Math 2024) — ORC flow existence/uniqueness on weighted graphs
11. Gaban et al. (Axioms 2026) — Turkish market dimensional collapse

### Neural / tokenization

1. Kronos — Shi et al. (arXiv:2508.02739, AAAI 2026) ★★★★★
2. GNRF — Chen et al. (ICLR 2025) ★★★★★
3. ARGNN — Wang et al. (AAAI 2026, arXiv:2508.02600)
4. PIORF — Yu et al. (ICLR 2025, arXiv:2504.04052)
5. CUSP — Amazon (ICLR 2025)
6. Baptista et al. (Sci. Reports 2024) — DL as Ricci flow
7. Hehl et al. (arXiv:2509.22362, 2025) — neural geometry as Ricci flow
8. van den Oord et al. (NeurIPS 2017) — VQ-VAE
9. TOTEM (TMLR 2024) — discrete tokens > continuous
10. Raissi et al. (J. Comput. Phys. 2019) — PINNs
11. DSN-PINNs (arXiv:2510.09422, 2025) — FP for GBM on Chinese A-shares

### Zero-sum mindset / behavioral

1. Andrews-Fearon & Gotz (JPSP 2024) ★★★★★
2. Davidai & Tepper (Nature Reviews Psychology 2023) ★★★★
3. Hughes et al. (NeurIPS 2018) — inequity aversion RL
4. PNAS (2025) — evolutionary dynamics of ZSM
5. Rozycka-Tran et al. (2015) — zero-sum belief as social axiom

### MARL / social dilemmas

1. Leibo et al. (AAMAS 2017)
2. Reciprocators (NeurIPS 2024)
3. Ren (IJCAI 2024)
4. Evolutionary MARL (arXiv:2411.10459 / Chaos 2025)
5. GovSim (NeurIPS 2024)
6. StockMARL (ICAIF 2025)
7. Dou et al. (2025) — RL collusion vs. herding distinction

### Phase transitions / early warning

1. H-LPPLS (arXiv:2510.10878, 2025)
2. TDA-LPPLS (Comm. Nonlinear Sci. 2024)
3. Guritanu et al. (Computers 2025) — practical TDA bubble detection
4. Kaplan et al. (2020) — neural scaling laws (BCF analogy)

### Social trading

1. Heimer & Simon (SSRN 2022) — herding on social trading platforms
2. Pelster & Hofmann (JBF 2018) — disposition effect in social trading

### Open-source codebases

1. saibalmars/GraphRicciCurvature — ORC + Ricci flow
2. shiyu-coder/Kronos — K-line tokenizer (14.7k★)
3. lucidrains/vector-quantize-pytorch — VQ-VAE
4. yuyudeep/piorf — curvature-based GNN rewiring
5. lululxvi/deepxde — PINN framework
6. Boulder-Investment-Technologies/lppls — bubble detection
7. TauricResearch/TradingAgents — multi-agent LLM trading
8. asamallab/StockMarkNetIndicator — financial network curvature
9. asamallab/FinNetIndicators — PMFG + centrality
10. agosztolai/geometric_clustering — multi-scale curvature

---

## Appendix A — Dots that Don't Yet Fit the Spine

These are real, useful pieces of the original document that don't naturally cleave to the main argument but should be retained.

### A.1 The original "Five Gaps" framing

The original document organized its contributions around five "Gaps That Nobody Has Filled" — G1 (Ricci on agent graph), G2 (CSAD–curvature bridge), G3 (joint tokenization), G4 (BCF), G5 (curvature-aware meta-strategy). Each gap is now distributed into the storyline (G1 → II.2; G2 → II.3; G3 → II.4 + IV.1; G4 → III; G5 → IV.3). The "gap" framing is rhetorically useful for the related-work section of the paper but does not need to be load-bearing in the main argument.

### A.2 The original "Three Paradoxes" framing

(i) Cautious rebalancing transmits contagion — *kept as the opening of Act I*.
(ii) Lower individual randomness implies higher market instability (Ising / O(n) phase transition) — *folded into II.2 as the mechanism behind the monotonicity theorem*.
(iii) LLM agents are too rational to herd — *folded into Act III as the motivating empirical observation for the BCF*.

### A.3 Application 4 — Platform design for social trading

The original document had a fourth application: using BCF + curvature monitoring to inform interventions on social trading platforms (eToro, Robinhood) — leaderboard visibility reduction, copy-trading friction, curvature warnings for users. This is a real product-design corollary of the framework (it connects directly to Heimer & Simon 2022 and Pelster & Hofmann 2018). Keep it as a one-paragraph "broader impact" note in the paper rather than as a first-class application, because we cannot run the policy experiments without platform partnership.

### A.4 Application 5 — AI monoculture risk

The original document listed monoculture risk as a standalone application; it is folded into III.3. The falsifiable content on monoculture aligns with the BCF — comparing LLM populations at K_LLM ≪ K_emp to real-market herding. A separate top-level application overstates deliverables for one paper.

### A.5 The PINN piece

The PINN (DeepXDE Fokker–Planck solver) was originally grouped with forecasting. In IV.1 it is the *inverse-problem solver* inferring latent κ from prices — the Act V bridge to observational data. That role is clearer than treating it as an additional forecaster.

### A.6 The original "Asymmetric Trading" mechanism

P_trade^bull ≠ P_trade^bear and the multi-level herding split σ_i^eff = w_stock σ^stock + w_sector σ^sector + w_market σ^market (Chen, Tan & Zheng 2015) are crucial agent-mechanism details. They are now in [Appendix B](#appendix-b) under the agent equation set and are referenced from III.1.

### A.7 The original "ZSM-shaped reward"

The Andrews-Fearon / Davidai / Hughes literature gives empirical and theoretical grounding for the ZSM penalty in the MARL reward. We retain the full reward formula in IV.3 and the references in [§References](#references); the cross-national / NeurIPS context is folded into the BCF dimension catalog (Tier 3, K=9–16).

### A.8 Things that were oversold in the original document

For the record, these are claims I would tone down in the final paper:

- "100% recall" or any equivalent precision-recall claim about τ_sing should be qualified to "high recall under specific threshold settings; precision varies; full ROC reported."
- "Live trading with curvature signals" — phrase as paper trading. The original document uses "live" loosely.
- "First formal connection" — true for II.3, but only relative to the specific Gong et al. 2023 / Sandhu et al. 2016 lineage. State the qualifier.
- "Solves AI monoculture" — solves no such thing; *quantifies* one mechanism of it.

---

## Appendix B — Mathematical Cards

### B.1 Price formation

$$r_k(t) = \ln P_k(t) - \ln P_k(t-1) = \frac{D_k(t)}{\lambda_k N}$$
with depth λ_k and excess demand D_k = N_buy,k − N_sell,k.

### B.2 Fundamentalist demand (CARA + rebalancing)

$$q_k^{\text{fund}}(t) = \frac{F_k(t) - P_k(t)}{\gamma_i \sigma_k^2(t)}$$
Trigger rebalancing when |w_k − w_k*| > δ.

### B.3 O(n) noise-trader Hamiltonian

$$H(\sigma) = -\kappa \sum_{\langle i,j\rangle \in E(G)} \sigma_i \cdot \sigma_j - \sum_i h_i \cdot \sigma_i$$
$$h_{i,k} = \alpha_{\text{mom}} r_k(t-1) + \alpha_{\text{fund}} (F_k - P_k)/P_k$$
$$P(\sigma_i \to \sigma_i') = \min(1, e^{-\beta \Delta H_i})$$
$$q_k^{\text{noise}}(t) = Q_i \sigma_{i,k}(t) |\sigma_{i,k}(t)|^{\eta-1}$$

### B.4 Asymmetric trading (Chen et al. 2013)

$$P_{\text{trade},i}(t) = \begin{cases} P^{\text{bull}}*{\text{trade}} & r*{\text{market}}(t-1) > 0  P^{\text{bear}}*{\text{trade}} & r*{\text{market}}(t-1) \le 0 \end{cases}$$
Asymmetry ratio A_trade = P^bull / P^bear.

### B.5 Multi-level herding (Chen, Tan & Zheng 2015)

$$\sigma_i^{\text{eff}}(t) = w_{\text{stock}} \sigma_i^{\text{stock}} + w_{\text{sector}} \sigma_i^{\text{sector}} + w_{\text{market}} \sigma_i^{\text{market}}$$

### B.6 Mean-field critical point

$$\kappa_c = \frac{n}{\beta N}$$
For O(n=1) Ising, k_B T_c = J z (coordination number z). Landau potential V(φ) = a₂φ² + a₄φ⁴ with a₂ ∝ (T − T_c).

### B.7 ZSM-shaped reward

$$R_i(t) = r_{\text{port},i}(t) - z_i \max(0, \bar r_{\text{others}}(t) - r_{\text{port},i}(t)) + \lambda_{\text{curv}} \mathbb{1}[\kappa_{OR}^{\text{loc}}(i,t) > \kappa_{\text{warn}} \wedge \text{exited}]$$

### B.8 Ollivier–Ricci curvature

α-lazy random walk:
$$\mu_x(v) = \begin{cases} \alpha & v = x  (1-\alpha) w(x,v)/W_x & v \in N(x)  0 & \text{else} \end{cases}$$
$$\kappa_{OR}(x,y) = 1 - \frac{W_1(\mu_x, \mu_y)}{d(x,y)}$$

### B.9 Discrete Ricci flow + surgery

$$w^{(s+1)}(x,y) = w^{(s)}(x,y)(1 - \varepsilon \kappa_{OR}^{(s)}(x,y))$$
Surgery set: $E_{\text{surgery}} = (x,y) : |\kappa_{OR}^{(s)}| < \varepsilon_{\text{neck}} \wedge w^{(s)} > \mu_w + 2\sigma_w$ (with z-score normalization across the per-iteration distribution).

### B.10 CSAD–curvature bridge

$$CSAD_t \approx \sigma_\varepsilon \sqrt{1 - \bar\kappa_{OR}(t)}$$
Augmented regression:
$$CSAD_t = \alpha + \gamma_1 |R_{m,t}| + \gamma_2 R_{m,t}^2 + \gamma_3 \bar\kappa_{OR}(t) + \varepsilon_t$$

### B.11 Singularity timing

$$\tau_{\text{sing}}(t) = \inf s > 0 : \exists e \text{ with } |\kappa_{OR}^{(s)}(e)| < \varepsilon_{\text{neck}} \wedge w^{(s)}(e) \gg \mu_w $$

### B.12 Aggregate fragility metrics

- $\bar\kappa(t) = (1/|E|) \sum_e \kappa_{OR}(e)$
- $\text{Var}*\kappa(t) = (1/|E|) \sum_e (\kappa*{OR}(e) - \bar\kappa)^2$
- C(t) = component count after surgery
- d_int(t) = MLE intrinsic dimension (Facco et al. 2017)

### B.13 VQ-VAE loss

$$L_{\text{tok}} = L_{\text{recon}} + \beta_1 sg[z] - e^2 + \beta_2 z - sg[e]^2 + \beta_3 L_{\text{hierarchy}}$$
Alternative (Kronos BSQ): binarize via sign(z_norm); implicit codebook {-1/√L, +1/√L}^L; vocabulary 2^L; entropy regularization to prevent collapse.

### B.14 Effective vocabulary

$$V_{\text{eff}} = e^{H(p)} = \exp\left(-\sum_k p_k \log p_k\right)$$

### B.15 GNRF node ODE (Chen et al., ICLR 2025)

$$\frac{dX_i}{d\tau} = \sum_{j \in N(i)} \tilde\kappa(i,j,\tau)(X_j(\tau) - X_i(\tau)) + f_\theta(X_i(\tau), g_i(\tau))$$
Bilaterally bounded Dirichlet energy prevents over-smoothing/sharpening.

### B.16 Mean-field Fokker–Planck (PINN)

$$\frac{\partial \rho}{\partial t} = -\sum_k \frac{\partial}{\partial P_k}[\mu_k \rho] + \frac{1}{2}\sum_k \frac{\partial^2}{\partial P_k^2}[\sigma_k^2 \rho] - \nabla_m \cdot [F(m,\kappa)\rho] + \frac{1}{2}\text{Tr}[D_m \nabla_m^2 \rho]$$
Loss: $L_{\text{PINN}} = \lambda_{\text{data}} L_{\text{data}} + \lambda_{\text{PDE}} L_{\text{PDE}} + \lambda_{\text{bc}} L_{\text{bc}} + \lambda_{\text{phys}} L_{\text{phys}}$.

Inverse problem: jointly optimize (θ, κ) = argmin L_PINN — recovers herding propensity from observed prices.

### B.17 BCF scaling law

$$F(K) = F_{\max}(1 - e^{-\lambda K}) + \varepsilon(K)$$
$$K^* = \arg\max_K [F(K) - cK]$$

### B.18 Quick-reference equations card


| #   | Concept               | Equation                                             |
| --- | --------------------- | ---------------------------------------------------- |
| 1   | Price formation       | r_k = D_k / (λ_k N)                                  |
| 2   | O(n) Hamiltonian      | H = −κ Σ σ_i·σ_j − Σ h_i·σ_i                         |
| 3   | Mean-field κ_c        | κ_c = n/(βN)                                         |
| 4   | Asymmetric trading    | P_trade = P^bull (r>0) + P^bear (r≤0)                |
| 5   | OR curvature          | κ_OR = 1 − W₁(µ_x,µ_y)/d(x,y)                        |
| 6   | Ricci flow            | w^{s+1} = w^s(1 − ε κ_OR^s)                          |
| 7   | CSAD–curvature bridge | CSAD ≈ σ_ε √(1 − κ̄_OR)                              |
| 8   | Singularity time      | τ_sing = inf{s : ∃e neckpinch}                       |
| 9   | VQ-VAE loss           | L_recon + ‖sg[z]−e‖² + β‖z−sg[e]‖²                   |
| 10  | Effective vocabulary  | V_eff = exp(−Σ p_k log p_k)                          |
| 11  | GNRF ODE              | dX_i/dτ = Σ_j κ̃(X_j−X_i) + f_θ(X_i)                 |
| 12  | ZSM reward            | R_i = r_i − z_i max(0, r̄−r_i) + λ_curv · exit_bonus |
| 13  | Fokker–Planck         | ∂ρ/∂t = −∇·(µρ) + ½∇²(σ²ρ)                           |
| 14  | BCF scaling           | F(K) = F_max(1 − e^{−λK}) + ε(K)                     |


---

