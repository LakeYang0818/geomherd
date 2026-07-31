# GEOMHERD — MODEL GOALS

**Version 1.0** · the acceptance contract for the model work · consistent with
`GEOMHERD_GOLDEN_RESOURCE.md` v3.0, which is the authority on *why*. This file is the authority
on *what must be true* and *in what order it gets built*.

**Two tiers, and the line between them is not effort — it is entitlement.**

- **TIER A — necessary and sufficient.** Without every A-goal, the paper is not entitled to the
  claim it makes. These are not improvements; they are the difference between L2 evidence and L3
  language (Golden Resource §2). Tier A is done when the claim ladder reads **L1 ✅ L2 ✅ L3 ✅**
  and every number in the manuscript regenerates from one cache.
- **TIER B — extensions.** Additional dimensions of support and real-world use cases. Each B-goal
  is *additive evidence for the same instrument*, never a new contribution requiring new theory.
  Tier B is what moves the ladder to **L4** and **L5**.

**[INVARIANT] Tier A is strictly ordered and gated.** Do not start a goal until the goal above is
green. The one permitted parallelism is packaging (B8), which is never on the critical path.

---

## §0 · The acceptance contract

Every goal below is stated as a five-tuple, and a goal without all five is not a goal:

    GOAL  →  GATE  →  METRIC  →  ACCEPTANCE THRESHOLD  →  ARTIFACT

- **Gate** is the runbook gate it satisfies (G0–G12).
- **Metric** is computed by code in the repository, never asserted.
- **Acceptance threshold** is fixed **before** the run. Moving one after seeing a result is a
  disclosed methodological change, never a tuning knob.
- **Artifact** is the file that must exist on disk afterwards. A goal with no artifact cannot be
  audited and is not done.

**[INVARIANT] Three rules that override any acceptance threshold.**

1. **A failed threshold is a finding, not a blocker to be tuned away.** Every goal below carries a
   *falsifier* and a *fallback framing*. Report the direction honestly whichever way it moves.
2. **The rescoping rule.** A claim that cannot reach MILD is weakened, demoted or removed — logged
   with its restated text. It is never forced.
3. **No label-touching tuning.** Operating points, thresholds and filters are pre-registered.

---

# TIER A — necessary and sufficient

## A0 · Preflight

| | |
|---|---|
| **Gate** | G0 |
| **Metric** | `pip install -e .` succeeds; `pytest -q` passes; `python -m geomherd_ext.smoke` passes |
| **Threshold** | imports clean · selftest `N passed, 0 failed` · smoke suite at full count · POT importable |
| **Artifact** | `results/preflight.log` |

**Falsifier.** Any `geomherd_ext` failure means the environment differs from the verified one —
stop and report, do not work around it. The historical "197 passed" figure came from a test shim
whose collector is scope-sensitive; it is not evidence.

---

## A1 · The cache is usable and nothing is silently inverted ✅ **DONE (WO-0)**

| | |
|---|---|
| **Gate** | G1 |
| **Metric** | every detector is an `(n, T)` **continuous** series; τ\* in snapshot space; unique stride; no detector materially better with its sign flipped |
| **Threshold** | C2–C5 BLOCK checks pass; C1 (all reported signals persisted) and C6 (orientation) are WARN — paper-blocking, not gate-blocking |
| **Artifact** | `results/wo0/{probe,discrimination,label_audit,orientation_audit}.{json,csv}` |

**Known outcome.** C1 **fails**: `kappa_neg_mean` is not in the cache, so the contagion
discrimination number (AUROC 0.898) is not recomputable. C6 flags any mis-declared comparator.
Both feed A3 and A4.

---

## A2 · The headline is metric-consistent ✅ **DONE (WO-1)**

| | |
|---|---|
| **Gate** | G2 |
| **Metric** | `frac_direct_is_shortest` overall **and split by regime**; the same signal scored under all six (metric × denominator) conventions; Δ AUROC vs headline |
| **Threshold** | verdict ∈ {PASS, DISCLOSE}. PASS = consistency ≥ 0.99 and supercritical ≥ subcritical − 0.01. DISCLOSE = not consistent but the geodesic-denominator ΔAUROC ≤ 0.05 |
| **Artifact** | `results/wo1/{consistency_snapshots.csv, consistency_summary.json, convention_grid.csv, verdict.json}` |

**The other three verdicts and what each costs:**

| Verdict | Meaning | Action |
|---|---|---|
| `RESTATE` | the geodesic denominator holds the signal (AUROC ≥ 0.75) but ΔAUROC > 0.05 | switch to `denominator="geodesic"` and restate every effect size. Similarity-as-distance **and** the herding sign convention both survive, so only numbers change. **This is the minimal repair — try it before anything else.** |
| `RECONVENTION` | only the metric-faithful convention (`1−w`) holds the signal | adopt it and restate the sign decomposition in its terms: a dense agreement clique no longer reads as positive curvature |
| `FALLBACK` | no metric-consistent convention discriminates | rename to an Ollivier-type agreement-transport index, keep the geometry as motivation, re-centre on the sign decomposition and the interventions |

⚠️ Grid runs on batched Sinkhorn. Before quoting a number from the **chosen** convention, re-run
that single row with `--backend lp`.

---

## A3 · The manuscript describes the code it ships with

| | |
|---|---|
| **Gate** | G3 |
| **Metric** | **measured** action alphabet · **calm-pool** collision probability · seed ledger · seven-row manuscript-vs-code reconciliation · Rule-N macro-backing audit |
| **Threshold** | (i) `frozen_config.json` + `frozen_config_macros.tex` written; (ii) every **downstream-gating** value pinned; (iii) calm-pool collision **strictly below w₀** |
| **Artifact** | `results/wo2/{frozen_config.json, frozen_config_macros.tex, reconciliation.csv, collision_by_trajectory.csv, macro_backing.csv}` |

**The distinction that makes this gate worth running.** Of seven divergences, **two gate
downstream computation and five gate submission only.**

- **Downstream (M-5 `baseline_w`, D1 operating point):** genuinely *unpinned* — several live
  candidates, nothing in the repo decides. Any number G4/G5 produces under an unpinned config is
  not reproducible. `baseline_w` has **three** values (10 / 20 / 35); the config dataclass
  operating point is **(2.0, 4.0) = OP_PRECISION** while the prose quotes the recall point.
- **Submission (M-1 w₀, M-2 |A|, M-3 seeds, M-4 θ_geom, D3 τ_neg):** the code is unambiguous and
  already computes the right thing. Blocking G4 on a text edit would be theatre.

**STOP condition.** If the **calm-pool** collision probability comes out above w₀, sparsification
is retaining edges by coincidence and G4–G7 are measuring noise. Report it; do not tune w₀.
⚠️ The stop condition applies to the calm pool **only** — a pooled estimate is inflated *by the
signal* and trips on a healthy configuration.

**Closing it permanently (this is the point).** The five values diverged because **none is
macro-backed**. Emit `frozen_config_macros.tex`, `\input` it, and wire `check_frozen_config` as a
CI assertion that fails the build on the next divergence and lists *every* mismatch at once.

---

## A4 · One rebuild that lands every missing signal 🔥 **the only expensive step**

| | |
|---|---|
| **Gate** | G6 (dyad guard) + closes A1/C1 |
| **Metric** | before/after score-AUROC, lead and recall at **both** operating points; mean `dyad_edge_share` by regime |
| **Threshold** | `kappa_neg_mean`, `dyad_edge_share`, `tau_sing` present in the probe; `dyad_edge_share` **non-zero on subcritical** and **higher subcritical than supercritical** |
| **Artifact** | rebuilt `cache/traces/`, `results/` re-emitted, `run_gate.py` scoreboard appends a `post-rebuild` round |

**[INVARIANT] Batch every signal addition into this one rebuild.** The geometry pass is the
expensive step in the whole project, and adding a signal **does not change the content hash** (it
covers the config, not the signal list). Each addition alone forces a full re-run, and a stale
cache will *not* self-invalidate — `rm -rf cache/traces` before rebuilding or you will silently
read old traces.

**What lands together:**

1. **`kappa_neg_mean`** — the bridge *depth*, the statistic contagion discrimination is scored on.
   Negative-oriented: **never take an absolute value.**
2. **`dyad_edge_share`** + the degree-aware mask — an isolated 2-node component has κ = +1 exactly,
   above any real clique. On the reference build the guard moved AUROC **0.27 → 0.83**. Expect
   movement, in either direction, and report it.
3. **`tau_sing`** — currently computed nowhere. Persist it or **[OWNER]** formally demote it and
   delete contribution 3 from the list.
4. **Leave `density` unguarded.** It is the co-activity control and must keep measuring exactly
   what it measured before, or the A7 comparison is not like-for-like.

**Falsifier.** If `dyad_edge_share` is *higher supercritical than subcritical*, the guard is
masking the wrong edges — stop and re-derive the mask before re-emitting anything.

---

## A5 · The event label is the label the detector is scored against

| | |
|---|---|
| **Gate** | G4 |
| **Metric** | P(τ\* exists) **by κ level**; `subcritical_event_rate`; every published `n` against its co-fire ceiling |
| **Threshold** | the by-κ table exists, both label vectors are reported side by side, and every published `n` either reproduces or is explicitly withdrawn |
| **Artifact** | `results/wo4/{label_audit.csv, trajectory_audit.csv, paired_set_report.json}` |

**The decision rides on one number:**

| `subcritical_event_rate` | Reading | Action |
|---|---|---|
| **> 0.05** | subcritical trajectories *do* coordinate; an alarm before a subcritical event is a **true** positive | redefine the negative class as "no event within horizon" and recompute **every** FAR / recall / AUROC / n. **FAR 0.912 was largely a labelling artifact.** |
| **≈ 0** | the parameter label is fine | then `n_paired = 361` cannot exist against 240 events — that headline is **withdrawn** until it prints from `trajectory_audit.csv` |

**[INVARIANT]** Do not pick whichever label flatters the numbers. Report both, lead with the event
label. The parameter label answers "was the system fragile"; the event label answers "did
coordination happen". A detector is scored against the second.

**Enforcement.** `check_reported_n(361, rep)` must either pass or raise with the bound. This is
the INT-2 tripwire and it is not optional.

---

## A6 · The lead survives a matched false-alarm budget 🎯 **the single highest-value experiment**

| | |
|---|---|
| **Gate** | G5 |
| **Metric** | every detector re-thresholded to common FAR budgets ∈ {0.05, 0.10, 0.20, 0.25}; Kaplan–Meier **censored** time-to-alarm (non-detections censored, **not dropped**); median delay + CI; FAR per 1000 steps; paired rows with `n_paired`, `cofire_bound`, `p_raw`, `p_holm`, `p_floor` |
| **Threshold** | at FAR ≤ 0.20 our `censored_mean_lead` exceeds every price-graph comparator's, **and** at least one paired row is positive with Holm p < 0.05 |
| **Artifact** | `results/wo5/{frontier.csv, paired_at_budget.csv}` + **Figure: lead-vs-FAR frontier, 9 detectors + 2 controls** |

**This is what converts "our number is bigger at a threshold we chose" into the standard,
unarguable comparison, and it retires INT-1 permanently.**
**Replace the single-operating-point Table 2/3 with this frontier as the headline figure.**

**Falsifier — not a bug, a reframe.** If the frontiers *cross*, the claim becomes "dominates in the
low-FAR regime", stated exactly that way. Publish the frontier either way; it is the artifact the
reviewer asked for.

⚠️ **Watch the conditional-vs-censored gap.** In the reference build a detector with recall 0.05
posted a conditional median lead of **200** and a censored mean lead of **10**. If your rows show a
gap like that, the conditional number was never a performance measure.

**Power note.** Run the paired comparison at the **recall-side** operating point, where the co-fire
set is large: n_paired goes from {6, 8, 9} to ~30–80. The exact sign-flip p-floor is 2⁻ⁿ, so
nothing below n ≈ 8 can reach 0.05 after Holm however large the effect. **The fix is n, never
rhetoric.**

---

## A7 · Curvature earns its place over density

| | |
|---|---|
| **Gate** | G7 |
| **Metric** | Maslov–Sneppen degree-preserving double-edge swap (preserves degree, density and the weight multiset **exactly**); excess z = (observed − null mean)/null sd at identical density |
| **Threshold** | three parts, **all required**: (i) curvature AUROC on *rewired* graphs collapses toward 0.5; (ii) the **excess** statistic keeps AUROC ≥ 0.85; (iii) `logit P(event) ~ density + kappa_pos_mean` shows a significant ΔAUC for curvature |
| **Artifact** | `results/wo6/{rewire_null.csv, density_control.json}` |

**Falsifier — escalate immediately.** If the excess adds nothing over density, the paper re-centres
on the sign decomposition and the interventions, and detection is demoted to a sanity check. That
is survivable, but **the owner decides, not the agent.**

`density_preserved: True` on every draw is exact by construction; `False` means the swap is broken.

---

## A8 · The lead is not an artifact of threshold stringency

| | |
|---|---|
| **Gate** | G8 |
| **Metric** | four arms — (i) θ_geom and θ_event calibrated to **equal null quantiles** q ∈ {0.90, 0.95, 0.99} on the no-event pool; (ii) V_a given the same trailing T_w = 100 smoothing; (iii) **reverse test** — does V_a lead κ̄⁺?; (iv) identity shuffle within each snapshot; (v) event shifted 200 steps earlier |
| **Threshold** | lead > 0 at **all three** quantiles · reverse lead ≤ 0 · both negative controls collapse to ≈ 0 lead and ≈ 0.5 AUROC |
| **Artifact** | `results/wo6/{quantile_matched.csv, negative_controls.json}` |

**Falsifier — the title changes.** "Curvature Precedes Price" cannot survive a vanished or reversed
matched-quantile lead. The paper then stands on Tier B (L4 prediction, L5 real data) only.

**Free argument to put in the paper:** κ̄⁺(t) reads a **trailing** 100-step window while V_a(t) is
instantaneous, so the construction is *handicapped* by ~T_w steps. It costs nothing to say and
makes the measured lead much harder to explain away.

---

## A9 · Every comparator is scored in the direction it was designed for

| | |
|---|---|
| **Gate** | folded into G1/G5 |
| **Metric** | for each detector, AUROC as-configured vs AUROC with the sign flipped |
| **Threshold** | no detector scores materially better (> 0.05) flipped; any that does is corrected **before** any "we beat this baseline" sentence is written |
| **Artifact** | `results/wo0/orientation_audit.csv` + a declared `HIGHER_IS_ALARM` table in the paper's appendix |

CSAD, Lap-CSAD, V_eff, Jiang and κ̄⁻ are **lower = more alarming**. Three Table-3 rows sit just
below 0.5 (LSV 0.438, AA-MI 0.434, Jiang 0.481). An inverted detector reflects across chance,
which is indistinguishable from "carries no signal" — and 0.438 flipped is 0.562. Settling this
also settles INT-7 ("baselines look handicapped, not beaten"), which is currently the strongest
available attack on the head-to-head.

---

## A10 · Robustness: every ablation row regenerates from the one cache

| | |
|---|---|
| **Gate** | folded into G5/G6 |
| **Metric** | design ablations A01–A10 (incl. the cosine-edge **positive control**); 5×5 (k_σ, h_σ) calibration surface; T_w / w₀ / α / Δt sensitivity; N-scaling 66 → 200 → 500; ORC vs AFR-3 |
| **Threshold** | every row regenerated from the shared cache with instabilities **disclosed**; the headline sits inside the ablation spread |
| **Artifact** | `results/E06/ablations.csv`, `results/E05/calibration_surface.csv`, `results/E20/orc_vs_afr3.csv` |

The cosine-edge row is a **positive control**, not a competitor: it removes the herding-side signal
entirely (0/90 vs 11/90 fires), which is evidence *for* the binary-edge design.

---

## A11 · The classical anchor holds

| | |
|---|---|
| **Gate** | — (cheap functional of the cache) |
| **Metric** | augmented CCK γ̂₃ per seed (Newey–West) **and pooled with seed-clustered SE**; \|β₂\| shrinkage; LSV directional agreement on co-fires |
| **Threshold** | γ̂₃ **negative and sign-consistent across seeds**; \|β₂\| shrinks when curvature is added |
| **Artifact** | `results/E07/cck.csv`, `results/E08/cck_pooled.csv` |

**[INVARIANT] Framing.** γ₃ is a **sign-consistency check of the scaling identity, not a hypothesis
test.** Individual seeds are not Newey–West significant, κ̄ and CSAD are both deterministic
functions of the order parameter in the mean-field limit (so this is partial correlation, not an
independent channel), κ̄ inherits O(N^{−1/2}) measurement error attenuating γ̂₃ toward zero, and the
bridge predicts a `(1 − κ̄)^{1/2}` form rather than the linear specification used. Say all four.

The pooled regression (E08) has far more power than per-seed and is the cheapest route to a
tighter interval. ⚠️ Note the canonical γ̂₃ = −0.00026 is **28× smaller** than the arXiv −0.0072;
publish one column.

---

## A12 · Every number in the paper regenerates from one cache

| | |
|---|---|
| **Gate** | Tier-A exit |
| **Metric** | macro consistency check; provenance JSON beside every emitted macro; gate scoreboard |
| **Threshold** | **zero** active `\providecommand` fallbacks in the compiled PDF · every claim graded ≥ MILD or explicitly rescoped with restated text · the release scanner passes |
| **Artifact** | `auto/*.tex` + `auto/*.provenance.json`, `results/scoreboard.jsonl` |

**The wiring gap that makes this non-trivial:** the main `.tex` does not currently `\input` an
aggregated macro file, so **even a successful run would not override the fallbacks.** Fix the
`\input` before anything else in A12, or the entire regeneration is invisible.

---

## Tier A exit criteria

| Ladder rung | Entitled after |
|---|---|
| **L1 Discrimination** | A2 (metric audit) **and** A4 (dyad guard) — either can move the number |
| **L2 Ordering** | A5 (label repair fixes INT-2) |
| **L3 Anticipation** | A6 (matched FAR) **and** A8 (quantile matching) **and** A7 (density) |
| — | A3, A9, A10, A11, A12 gate *submission*, not the ladder |

**Tier A is complete when:** the claim ladder reads L1 ✅ L2 ✅ L3 ✅; every claim is graded ≥ MILD
or rescoped in writing; `frozen_config.json` matches the manuscript under CI; and the gate CLI
exits zero.

---

# TIER B — extensions and real-world use cases

Tier B is what takes the ladder to L4 and L5. **Each B-goal is additive evidence for the same
instrument.** No new theory, no new contribution count.

## B1 · Prediction of an unrealised future (L4) — *the strongest claim available*

| | |
|---|---|
| **Gate** | G11 |
| **Metric** | from a checkpoint at pre-cascade time *t*, fork **M = 50** continuations with fresh noise. Label Y_t = 1 if ≥ 50 % reach τ\* within horizon h. Ask whether features available at *t* only — κ̄⁺, κ̄⁻, β⁻, τ_sing, V_eff, density, price-graph features — predict Y_t. Report AUROC(h) for h ∈ {50, 100, 200, 400}, reliability curve, Brier score, ΔAUROC over the price feature set **at matched feature count** |
| **Threshold** | AUROC(h = 200) ≥ 0.80 **and** beats price features by a bootstrap-significant margin |
| **Artifact** | `results/wo9/branching_auroc.csv` + reliability figure |
| **Prereq** | checkpoint/restart in `cws.py` (`state = sigma, prices, fundamental, fund_hold, prev_ret, rng_state`) |

**Why this answers every "is it really forward-looking?" objection:** the target is an *unrealised*
future, resampled, so no functional-of-the-same-past critique applies. It also finally gives τ_sing
a real test — regress (τ\* − t) on τ_sing(t) and report concordance — retiring INT-9 either way.
**Only a simulator can do this. That is the argument *for* the simulator, not an apology for it.**

**Falsifier.** Near-chance ⇒ curvature indexes the *realised past*, not the *distribution of
futures*. Drop L4 and τ_sing entirely; defend L2/L3 honestly scoped.

---

## B2 · The on-chain agent graph can exist at all (L5 precondition)

| | |
|---|---|
| **Gate** | G9 |
| **Metric** | feasibility law `E = W·p²/\|A\| ≥ 3`; resolution law `≈ 9/rate` buckets; panel selection; encoding calibration; 10-check gate |
| **Threshold** | in order, each gating the next: (1) `select_panel → meets_target` True at n_agents ≥ 30; (2) `calibrate_encoding → in_band` True; (3) all 10 `onchain.gate` checks PASS; (4) `e17_gate.py gate` overall PASS |
| **Artifact** | `results/wo8/{panel.json, encoding_calibration.csv, gate_report.txt}` |

**[INVARIANT] Fail at (1) ⇒ pull more data, do not tune.** The 1600-row export gives rate ≈ 0.048
at a 30-wallet panel ⇒ **32-hour resolution**; it cannot support an hours-scale lead claim at any
parameter setting. Pull every venue and pool for the window (Curve 3pool + Uniswap v2/v3 USDC
pairs + Balancer), drop the `amount_usd` floor, add ERC-20 `Transfer` rows for the same wallets.
Target rate ≥ 0.30 ⇒ ≈ 3-hour resolution. **An hours-scale lead claim is a data-volume requirement,
not a tuning choice.**

**Two hard blockers to close first:**
- **Position encoding, not trade events.** Trade events gave E ≈ 0.008 (infeasible); positions give
  E ≈ 8. A trade-event encoding also goes silent exactly when a wallet has finished positioning —
  i.e. at the moment of interest.
- **M-8 (mutual inactivity counts as agreement).** On a 97 %-inactive substrate the current kernel
  saturates every pair: 100 % of pairs survive w₀ = 0.25 and the graph carries no information. Fix
  the kernel or use `coactive_agreement`, and **say which**. Do not relax a gate threshold.

---

## B3 · The operator fires before a real event, out of sample (L5)

| | |
|---|---|
| **Gate** | G10 |
| **Metric** | multi-event panel ≥ 6 events + ≥ 18 matched calm controls; paired lead vs price-graph curvature on the same windows; exogenous-clock anchoring (EDGAR 8-K acceptance timestamps, FDIC/press releases) |
| **Threshold** | alarm precedes the price event in **≥ 2/3 of held-out events** at control FAR ≤ 0.10, **and** the paired lead over price-graph curvature is > 0 with sign-flip p < 0.05 |
| **Artifact** | `PREREGISTRATION.md` (committed **before** the held-out run), `results/wo10/event_panel.csv` |

**Protocol, in order:** (1) develop on **two** events only; (2) write `PREREGISTRATION.md` with the
config hash, panel rule, all thresholds and the analysis-script hash, and **commit it**; (3) only
then run the held-out events; (4) price layer = a **30–50 token** return cross-section, never 3
stablecoins; (5) anchor to an information event neither detector can see.

⚠️ Verify every timestamp from the primary source. **Do not inherit dates from any planning
document, including this one.**

**Placebos required:** wallet-identity shuffle; time-shifted events; router/MEV inclusion–exclusion
reported **with and without**, per the pre-registered filter (D9).

---

## B4 · The reviewers' figure

| | |
|---|---|
| **Gate** | — |
| **Metric** | two aligned panels on one time axis. Top: OHLC K-line. Bottom: κ̄⁺(t), β⁻(t), τ_sing(t). Mark Ricci-flow stationary/neckpinch points, alarm times, and the subsequent realised drawdown. Annotate each alarm with its lead |
| **Threshold** | **strictly forward-looking**: every quantity at time *t* uses data up to *t* only. No whole-sample normalisation, no in-sample thresholds |
| **Artifact** | `figures/kline_alignment.pdf` |

This is the reviewers' explicit ask and **is likely worth more than any additional table.** It is
also the single clearest visual statement of the entire thesis.

---

## B5 · The two channels are causally separable

| | |
|---|---|
| **Gate** | G12 |
| **Metric** | at alarm time: (i) **bridge ablation** — sever the top-k most negative-curvature edges vs a **degree- and weight-matched** random control; measure cross-clique propagation and cascade breadth. (ii) **clique perturbation** — re-randomise σ of the highest-κ⁺ members vs random members; measure Δτ\* and cascade amplitude |
| **Threshold** | targeted intervention delays τ\* / reduces cascade breadth significantly more than matched random, cluster-bootstrapped, Holm across the two |
| **Artifact** | `results/wo11/interventions.csv` |

**This upgrades the sign decomposition from an interpretation to a causal claim, and no price-graph
method can run it.** It is the best available answer to "isn't this just curvature on a different
graph?" — and if A7 (density) ever fails, it is what the paper re-centres on.

---

## B6 · β⁻ recalibration or honest retirement

| | |
|---|---|
| **Gate** | — |
| **Metric** | give the contagion channel its **own** operating point by the same pre-registered criterion; score discrimination on the **depth** κ̄⁻ (as pre-specified), reporting the fraction's 0.267 as the density confound it is |
| **Threshold** | recall ≥ 0.3 with lead > 0 at FAR ≤ 0.2 |
| **Artifact** | `results/E09/beta_minus.csv` |

**Falsifier.** Else report as a **negative result** and remove from the contribution list. β⁻ firing
on ~1 % of trajectories is not a result, and a median over ~3 trajectories is not a lead.

---

## B7 · The use-case ladder

Ordered by evidence-per-unit-effort. **[INVARIANT] Until an out-of-sample protocol with a stated
null and multiple-comparison control exists, real-data material is a template demonstration, not a
performance claim.**

| Use case | Graph construction | What it buys | Effort |
|---|---|---|---|
| **Crypto on-chain co-trading** | wallets as agents; edges = co-positioning in a window | **The one domain where the true agent graph is fully observable** — the strongest possible substrate for the thesis | Medium · **strategically the most valuable** |
| **13F fund overlap, quantitative** | funds as agents; edges = Jaccard overlap of quarterly holdings, 4-quarter sliding window | Upgrades the qualitative template to a real head-to-head vs LSV / absorption ratio / CATFIN | Medium |
| **Sector-ETF constituent co-movement** | constituents as nodes; edges = co-action proxied by flows | Public data, easy to reproduce; ideal for library examples | Low |
| **Algorithmic / AI monoculture** | trading models or LLM agents as nodes; edges = decision agreement | Connects to the AI-safety framing; **extremely AAAI-relevant** | Medium — needs a simulated fleet |
| **LLM persona substrate at headline scale** | the pipeline unchanged, actions from persona-conditioned calls | Retires the LLM-substrate language rule by making the language *evidentiary* | Medium — needs a populated response cache |
| **Intraday order-flow imbalance** | traders/venues as nodes; edges = co-movement of signed OFI | Highest frequency; closest to a deployable monitor | High — data access |

---

## B8 · The repository as a library *(parallel-safe, never on the critical path)*

| | |
|---|---|
| **Metric** | a third party points it at their own multi-agent system in an afternoon |
| **Threshold** | `ruff` clean · `mypy --strict` clean on the public API · wheel builds and installs in a fresh venv · README quickstart runs verbatim · five worked examples |
| **Artifact** | built wheel + `examples/` |

The core abstraction is a **substrate contract**:

```
Substrate → yields, per step:  actions[t, i]    (required)
                               prices[t, k]     (optional — only baselines need it)
                               event_signal[t]  (optional — for supervised evaluation)
```

Anything satisfying it — a hand-coded ABM, an LLM swarm, a Vicsek run, a quarterly holdings file,
an on-chain trade log — flows through the identical pipeline with **no pipeline edits**.

Five worked examples: *bring your own ABM* (30 lines from an action matrix to a lead-time table) ·
*LLM agent swarm* · *flocking / robotics* (no prices needed) · *real disclosure data* ·
*add your own comparator* (one `register_baseline(...)` call).

---

# §11 · SOTA target table — the numbers to hit

| Goal | MILD floor | HUGE target | Cheapest legitimate route to HUGE |
|---|---|---|---|
| **A6 matched-FAR delay** | our censored delay ≤ every price-graph comparator at **one** budget | dominates at **all** budgets ≤ 0.20, Holm p < 0.05 on ≥ 1 comparator | run the paired test at the **recall-side** point: n_paired {6,8,9} → 30–80 |
| **A6 same-event lead** | > 0 with CI excluding 0 | ≥ 40 steps, CI excludes 0, on a **large** co-fire set | same — the co-fire set is what limits it |
| **A2/A4 score-AUROC** | > 0.5 with CI excluding 0.5 | ≥ 0.75 with CI excluding 0.5, at both OPs, **after** the dyad guard | nothing to tune — it either separates or it does not |
| **A7 density** | excess z > 0 at identical density | rewired AUROC → 0.5 **and** excess AUROC ≥ 0.85 **and** significant ΔAUC | more null draws tightens the z |
| **A8 quantile-matched** | lead > 0 at ≥ 2 of 3 quantiles | lead > 0 at all three, reverse lead ≤ 0, both placebos collapse | more seeds |
| **A11 γ₃** | negative median, sign-consistent across seeds | negative with CI excluding 0 **and** \|β₂\| shrinkage reproduced | the **pooled** cluster-robust regression, far more power than per-seed |
| **B1 branching** | AUROC(200) > 0.65 | ≥ 0.80 and beats price features at matched feature count | more forks (M) and more checkpoints |
| **B3 real events** | ≥ 1/3 held-out events lead at FAR ≤ 0.10 | ≥ 2/3, paired sign-flip p < 0.05 | more events; the panel is the binding constraint |
| **B5 interventions** | targeted > matched-random point estimate | Holm-significant across both interventions | cluster bootstrap over seeds |

**Two structural notes on power.**
1. **Seeds are the cheapest legitimate way to move any CI.** Because every table is a functional of
   one shared cache, added seeds propagate everywhere at once with counts staying matched by
   construction. 80 → 160 per level (800 trajectories) costs roughly one extra hour at 8 workers.
2. **Operating points are pre-registered.** Moving one is a disclosed methodological change.

---

# §12 · Kill criteria and fallback framings

Decide these **now**, so a bad result is a pivot rather than a crisis.

| If this fails | Then the paper becomes |
|---|---|
| **A2** metric audit, ΔAUROC > 0.05 under every consistent convention | Restate all effect sizes under the metric-consistent convention. If the signal does not survive at all: the contribution is the **substrate pivot + sign decomposition as a measurement framework**, with the transport index renamed |
| **A4** dyad guard reverses the discrimination | The separation was a fragmentation artifact. Report it, and re-centre on A6 (within-trajectory ordering, immune to sup/sub discrimination) |
| **A5** subcritical runs never produce events | `n = 361` is a bug; **withdraw the paired headline** until it recomputes |
| **A6** frontiers cross | Claim narrows to "dominates in the low-FAR regime" — still publishable, stated exactly that way |
| **A7** curvature adds nothing over density | Detection demoted to a sanity check. The paper is about **mechanism separation** (κ̄⁺ vs κ̄⁻) validated by intervention (B5) and about OOD capability. A real paper, a different title |
| **A8** quantile-matched lead vanishes or reverses | "Precedes" cannot be claimed on the ordering of two same-stream functionals. The paper stands on **B1** and **B3** only. **Retitle.** |
| **B1** branching AUROC near chance | Drop L4 and τ_sing entirely; the claim is detection-with-lead, honestly scoped |
| **B2** real data still infeasible after position encoding | Publish the **feasibility law** (`W·p²/\|A\| ≥ 3`) as a stated deployment condition of the instrument, and keep real data as a template. **An honest necessary condition is a contribution; a degenerate real-data table is a liability.** |

---

# §13 · TASK 3 — the work-order ladder

Each work order ships **the whole codebase as a zip**. No patch instructions, no manual edits.
Each carries an acceptance self-check the owner runs before the next WO starts.

| WO | Goal | Gate | New / changed | Cost | State |
|---|---|---|---|---|---|
| **WO-0** | A1 | G1 | `adapter`, `frontier`, `labels`, `detect`, `wo0_gate` | — | ✅ shipped, 28/28 smoke |
| **WO-1** | A2 | G2 | `metric_audit`, `orc`, `wo1_gate` | — | ✅ shipped |
| **WO-2** | A3 | G3 | `reconcile`, `wo2_gate`, `smoke_reconcile`, RUNBOOK G3 rewrite | ~2 min run | 🔨 **built, not shipped** |
| **WO-3** | **A4** | G6 | `trajectory.py` signal additions + dyad mask; `agent_graph.py` kernel fix (M-8); cache re-key; before/after emitter | **hours — the one expensive step** | ⬜ next |
| **WO-4** | A5, A9 | G4 | `load_cache` wired; `trajectory_audit.csv`; co-fire tripwire in the table builders | ~20 min | ⬜ |
| **WO-5** | **A6** | G5 | matched-FAR frontier + paired-at-budget + the frontier figure | ~1 h | ⬜ |
| **WO-6** | A7, A8 | G7, G8 | rewiring null; quantile-matched arms; identity-shuffle and time-shift placebos | ~4 h | ⬜ |
| **WO-7** | A10, A11, A12 | Tier-A exit | ablation/calibration regeneration; CCK pooled; macro `\input` wiring; `check_frozen_config` in CI; release scanner | ~4 h | ⬜ |
| **WO-8** | B2 | G9 | on-chain feasibility, panel selection, encoding calibration, 10-check gate | 1 day | ⬜ |
| **WO-9** | B1 | G11 | `cws.py` checkpoint/restart; branching harness; hazard model | 1 wk | ⬜ |
| **WO-10** | B3, B4 | G10 | event panel, pre-registration, exogenous clock, the K-line figure | 1–2 wk | ⬜ |
| **WO-11** | B5, B6 | G12 | bridge ablation, clique perturbation, β⁻ recalibration | 1–2 wk | ⬜ |
| **WO-12** | B8 | — | packaging, examples, quality gates | parallel | ⬜ |

**If time is short, WO-2 through WO-7 *are* the paper.** WO-9 and WO-11 are what make it a strong
paper rather than a defensible one.

## Per-WO delivery contract

Every zip contains, without exception:

1. The **complete** codebase — every file, full syntax, no `...` elisions, no "apply this patch".
2. A `MANIFEST.md` marking each file **new / changed / unchanged / reconstructed**, so nothing is
   clobbered blind.
3. The runnable command sequence with expected wall-clock per step.
4. An **acceptance self-check** — the exact assertions the owner verifies before the next WO.
5. The updated `RUNBOOK.md` section for that gate.
6. A smoke suite that passes with **no cache, no config and no network**, so the wiring is provable
   before any hours are spent.

## Blockers on WO-3 **[OWNER — please resolve before the next step]**

| Blocker | Why it blocks | What I need |
|---|---|---|
| **`experiments/*/config.yaml` not uploaded** | Every gate command names one. The condensed dump is `.py`-only by construction (`condense.py` globs `*.py`) | zip `experiments/` including non-`.py` files |
| **9 of 11 `geomherd_ext/` modules not uploaded** | Only `wo0_gate.py` and `wo1_gate.py` were supplied. Shipping a "whole codebase" would replace 28 passing tests with reconstructions | zip `geomherd_ext/` |
| **D1 + D2 unpinned** (§A3) | Any number WO-4/WO-5 produces under an unpinned config is not reproducible | pin `baseline_w` (recommend 35) and the operating point (recommend (0.50, 2.0)), or authorise me to pin and record them as decisions |
| **D5 — τ_sing** | It is computed nowhere. Persisting it is nearly free *inside the WO-3 rebuild* and prohibitively expensive after | ship it, or formally demote contribution 3 |

Without the first two I can still ship WO-3, but only as **additive files plus clearly-marked
reconstructions for diffing** — which is strictly worse than the thirty seconds it takes to zip
them.
