# Logic audit: is the GeomHerd design correct, and is the model consistent with it?

**Verdict.** The core of the design is sound, but only as a conditional statement,
and the model was built so the condition could never hold. Curvature of a
behavioural agreement graph can carry information beyond the action histogram
only if (a) herding works through agents copying specific others and (b) the
interaction network is not exchangeable. The CWS default violates both: coupling is
mean-field, and the Metropolis dynamics make individual moves almost pure thermal
noise. On that model the design itself predicts that curvature is a function of
the action histogram, and rb1 found exactly that. That is a confirmation of the
theory, not a refutation of it. Five links of the original chain are wrong
independently of the model and need restating (section 2).

## 1. The design as written

| Link | Claim |
|---|---|
| L1 | Herding is imitation spreading along an interaction network. |
| L2 | A graph of who agrees with whom recovers that interaction structure. |
| L3 | Positive Ollivier–Ricci curvature marks cohesive herding cliques; negative curvature marks bridges along which contagion crosses (β₋ rises). |
| L4 | Curvature therefore carries information that simpler statistics do not. |
| L5 | Measuring actions upstream precedes measuring prices downstream. |
| L6 | The Ricci-flow neckpinch time τ_sing measures proximity to collapse. |
| L7 | Proposition 1: CSAD ∝ (1 − κ̄)^½, linking curvature to the CCK literature. |
| L8 | V_eff measures behavioural homogenisation. |
| L9 | A lead over τ* shows the signal is forward-looking. |

## 2. Link by link

| Link | Status | Evidence | Correction |
|---|---|---|---|
| L1 | Sound as theory; **not implemented** by the CWS default | Mean-field coupling; herding is thermal alignment, not copying | Add direct imitation on a modular network (done, section 4) |
| L2 | **Fails on CWS**, before curvature is ever computed | With a planted modular network and no imitation, same-community recovery AUROC is 0.51–0.60 at every window; continuous trade correlation is 0.47–0.51 | With imitation (rate 0.10, p_out 0.02) recovery reaches 0.79 at window 100. Report recovery for every design: it is the precondition for the rest |
| L3 | **Holds conditionally**; the β₋ time profile is wrong | Modular imitation: 71% of negative edges cross communities against a 60% base rate; positive edges within communities 42% against 40% (weak). Mean field: bridges dissolve as consensus forms (rb1 E09, AUROC 0.976 scored "lower = alarm"); at window 25 the direction is undetermined (rb1 H6) | A bridge is a transient feature of contagion between communities. Predict bridge prominence peaking while herding crosses communities, not rising monotonically before herding |
| L4 | **Impossible under exchangeability; possible with structure** | Mean-field imitation: R² of κ̄ on four graph-free action statistics = 0.994 (κ̄⁺ mass 0.992, Forman 0.971). rb1: 0 of 7 channels add to the action marginal. Modular imitation: R² = 0.934 (κ̄), 0.894 (κ̄⁺ mass), 0.651 (β₋), and the residual correlates −0.25 with the dispersion of alignment across communities | State L4 as the conditional in the verdict; test it as an identifiability contrast between the two topologies |
| L5 | **Holds as observability, not as geometry** | rb1 E22, pre-event AUROC: action-layer statistics 0.74–0.85, price graphs 0.47–0.53, at both 4 and 16 assets. Density (0.845) and the action histogram (0.78) carry it as well as curvature does. The paired lead at the recall operating point is length bias (FAR 0.98–1.00) | Claim the substrate pivot for the action layer as a whole; compare at matched, held-out false-alarm rates only |
| L6 | **Category error** | Ricci-flow time is a geometric scale on one snapshot, not physical time; τ_sing AUROC 0.49 in the audit | Use the flow as Ni et al. do: surgery on stretched edges identifies communities and bridges. That is a structural measurement, testable against the planted network |
| L7 | **Mis-specified** | Assumption A3 indexes agents, A4–A5 index assets, and the proof uses one index for both. CCK herding means asset returns converge; CWS herding means allocations crowd into one asset, so returns diverge. rb1 E07: median CCK quadratic coefficient +6.3, where herding requires a negative sign | Restate the bridge on the agents: position dispersion D_t = E_i‖σ_i − σ̄‖, which A3 does determine. Keep the CCK test only on an asset universe with a market factor, and report its sign whatever it is |
| L8 | **Mismeasured** (fixed) | Computed on returns of 3 of 4 assets, with look-ahead | `veff_actions`. Note that under exchangeability it is a function of the action histogram too |
| L9 | **Threshold offset** | τ* is a level crossing of the variable the actions encode, so any monotone readout with a lower threshold "leads" | Forecast an event the measurement does not define: herding reaching a second community (`event_kind: spread`), or a price event |
| Metric | **Matters** | d = w gives AUROC 0.944; the metric-consistent hop version 0.875 (rb1 H5) | Rest claims on the hop metric; report d = w as an upper bound |

## 3. The corrected logic

> On a population whose behaviour carries who-copies-whom structure on a
> non-exchangeable network, the curvature of the behavioural agreement graph
> carries information the action histogram does not. Positive curvature marks
> cohesive communities, negative curvature marks agreement between communities,
> and the target it should forecast is herding crossing between communities. On an
> exchangeable population the same curvature is a function of the action
> histogram, and the design predicts no geometric advantage at all.

This keeps everything that was right in the original intuition, makes the
mean-field result a prediction instead of an embarrassment, and gives the paper
a falsifiable contrast: geometry should earn information exactly where structure
exists and nowhere else.

## 4. Model fixes made

All are off by default. The mean-field model is bit-identical to the version that
produced every earlier result, and a test locks a fingerprint of its output. The
rb1 cache key is unchanged.

| Option | Meaning |
|---|---|
| `imitation_rate`, `imitation_weight` | Each step an agent copies a random neighbour's position (anyone, in mean field). This is the herding mechanism L1 assumes |
| `topology: block` (existing) | Modular coupling network; `p_out` sets modularity |
| `block_kappa` | Per-community susceptibility |
| `seed_block`, `seed_asset`, `seed_strength`, `seed_time` | Private information reaching one community: the origin of an information cascade |
| `block_order`, `agent_block`, `coupling` | Ground truth: alignment within each community, membership, planted network |
| `event_kind` | `global` (default), `first_block` (a local herd forms), `spread` (herding reaches a second community) |

All of these are set through `substrate.extra` in a config, except `event_kind`,
which is a substrate field. `scripts/logic_probe.py` measures the identifiability
contrast, the edge-level sign reading and network recovery without using any
event label.

## 5. Probe results (exploratory, not pre-registered)

N = 40, four communities, window 100, four seeds and 44 snapshots per topology,
the same imitation rate (0.05) in both. Treat the numbers as direction, not size.

| | Mean-field imitation | Modular imitation (p_out 0.02) |
|---|---|---|
| R² of κ̄ on action-histogram statistics | 0.994 | 0.934 |
| R² of κ̄⁺ mass | 0.992 | 0.894 |
| R² of β₋ | 0.888 | 0.651 |
| R² of Forman curvature | 0.971 | 0.840 |
| R² of density | 0.991 | 0.977 |
| Residual of κ̄ vs dispersion across communities | n/a | −0.25 |
| Negative edges that cross communities (base rate) | n/a | 0.71 (0.60) |
| Same-community recovery, synchronous / imitation kernel | n/a | 0.70 / 0.73 |

Without imitation, recovery on the same modular network is 0.52–0.60, so the
geometry has almost nothing to read; that, not curvature, is where the original
pipeline lost the signal.

## 6. What to pre-register next (rb2)

Each line is a prediction of the corrected logic, with its null.

1. **Identifiability.** The out-of-fold increment of curvature over the
   action-histogram family is zero under mean-field imitation and positive under
   modular imitation, growing as p_out falls (0.08 → 0.02 → 0.005).
2. **Measurement precondition.** Same-community recovery is reported for every
   design; a design below 0.7 cannot test anything downstream.
3. **Sign reading.** Negative edges are enriched for cross-community pairs and
   positive edges for within-community pairs, and the enrichment grows with
   modularity.
4. **Contagion target.** Before the spread event, agreement across communities
   rises; curvature predicts the spread event beyond the action-histogram family,
   beyond density and beyond the global order parameter, at held-out matched FAR.
5. **Bridge (Proposition 1′).** Position dispersion tracks κ̄ as the mean-field
   argument predicts on the mean-field design.
6. **Null replication.** Mean-field imitation reproduces rb1: no geometric
   increment.

## 7. Still open before rb2 can be locked

* **Cascade calibration.** In the scans, the seeded community did not reliably
  tip first, and blocks of 12 agents cross a 0.5 alignment threshold by finite-size
  noise alone (their noise floor is about 0.29). Use a community threshold of
  at least 0.7 or larger communities, and choose the design with a cheap scan of
  event rates and runway before any geometry is computed.
* **Window versus runway.** Recovery needs a window of about 100 steps at
  N = 40–48, which lengthens the dead time before the first alarm.
* **Price layer.** Four assets with no market factor cannot host a CCK test; add
  assets and a common factor if L7's original form is to be tested at all.
* **Cost.** Exact Ollivier curvature on dense 48-node graphs takes seconds per
  snapshot without POT. Install it before any rb2 run.
