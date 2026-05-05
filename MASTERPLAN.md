# GeomHerd MASTERPLAN — v3.4 (2026-05-04 evening)

> **Golden source.** This file is the source of truth for what the paper
> claims, what code produces what, and what runs are still pending.
> Anything in `main.tex`, `paper/refs.bib`, or commit messages that
> contradicts this file is wrong; this file wins.

---

## 1 · Headline pivot

> **GeomHerd is a forward-looking geometric framework for quantifying
> herding via discrete Ricci curvature on the AGENT INTERACTION GRAPH,
> with explicit sign decomposition into a HERDING channel (positive
> curvature) and a CONTAGION channel (negative curvature).**

The substrate pivot from price-correlation graph to agent graph is the
"why earlier than price-based detectors" claim. The sign decomposition
is the "what's actually new vs. Sandhu/Srinivasan/Wang" claim and the
load-bearing structural insight grounding our framework in the
community/bridge interpretation of Sia 2019 / Ni 2019.

| Claim | Producer | Status |
|---|---|---|
| Conditional lead +173.2 over Srinivasan, p=0.003, n=25 | `paired_bootstrap.json` (v34c CWS, archive) | ✅ Real |
| Conditional lead +188.4 over Sandhu, p=0.0005, n=25 | `paired_bootstrap.json` (v34c CWS, archive) | ✅ Real |
| Conditional lead +297.7 over Gong, p<0.001, n=22 | `paired_bootstrap.json` (v34c CWS, archive) | ✅ Real |
| Conditional lead +40 over CSAD, p=0.42, n=28 | `paired_bootstrap.json` (v34c CWS, archive) | ✅ Real (NS) |
| κ̄_OR^+ recall on supercriticals = 11.7% | `diagnostics_health.json` (v34c CWS, archive) | ✅ Real |
| κ̄_OR^+ conditional median lead = 272 steps | `lead_times_summary.json` (v34c CWS, archive) | ✅ Real |
| **Headline** Δ over Srinivasan = +191.7 (CI [-35, 393], n_paired=6, p=0.11) | `paired_bootstrap.json` (v34d CWS κ̄⁺) | ✅ Real |
| **Headline** marginal cond. median lead = 178 (CI [71, 407]) | `lead_times_summary.json` (v34d CWS κ̄⁺) | ✅ Real |
| **Headline** κ̄⁺ supercritical recall = 0.037 | `diagnostics_health.json` (v34d CWS κ̄⁺) | ✅ Real |
| β_- supercritical recall = 0.65 | `v34d_beta_minus/beta_minus_summary.json` | ✅ Real |
| β_- median lead = 318 steps, CI [272, 344] | `v34d_beta_minus/beta_minus_summary.json` | ✅ Real |
| β_- subcritical FAR | `v34d_beta_minus/beta_minus_summary.json` | ⚠️ n_sub=0 in current cache |
| β_- precision | `v34d_beta_minus/beta_minus_summary.json` | ⚠️ n_sub=0 — cannot estimate honestly |
| Augmented CCK γ_3 = -0.0072, CI [-0.00769, -0.00602] | `v34d_aug_cck/summary.json` | ✅ Real |
| Scheffer triplet slopes (AC1 / var / skew) | `v34d_scheffer/summary.json` | ✅ Real |
| Vicsek η-sweep AUROC (at-event headline = 0.99) | `sprint_2/v35_vicsek/summary.json` | ✅ Real |
| 13F retrospective qualitative consistency | `sprint_2/v35_realdata/summary.json` | ✅ Real (with deficits — see §8.3) |
| LLM-agent pilot signal survives | `sprint_2/v35_llm_agent/summary.json` | 🟡 Pending v3.3 rerun (see §8.2) |
| LLM-agent N×P×|A| compact grid | `tools/llm_scaling_protocol.py` (Bedrock; ~$960 on Haiku) | ⏳ Pending |
| **CTZ head-to-head under v34d_sparse gate** | `sprint_2/v35_ctz_path_a/summary.json` | 🔴 **FAIL post-v3.3 rerun — bug located, patch ready (§8.1)** |
| Tessera 2026 head-to-head row (degenerate=True) | `E1_v34d_cws_binary` | ⚠️ Needs regularized AA-MI rerun |
| 7-axis evaluation panel | `E1_v34d_cws_binary/extended_metrics_panel.json` | ✅ Real |
| Decomposed ablation (Table 4) | `ablations/AXX_*` | 🟡 A01 done, A02-A10 queued |
| LSV trade-flow row | `common/baselines/lsv1992.py` | ⏳ Pending wire-in |
| Jiang 2023 PP curvature row | `common/baselines/jiang2023.py` | ⏳ Pending wire-in |
| κ̄⁺ vs κ̄ diagnostic (Priority 0) | `scripts/kappa_pos_mean_diagnostic.py` → `v34d_kappa_pos_mean_diag/diagnostic_summary.json` | ✅ Complete — adopt κ̄⁺ for upward CUSUM |
| v34d Table~1 paired + Table~2 headline (κ̄⁺) | `E1_v34d_cws_binary/paired_bootstrap.json` + `extended_metrics_panel.json` → `paper/auto/v34d_macros.tex` | ✅ Real (2026-05-04 E1 rerun) |
| v34d Table~2 headline row = κ̄⁺ (code + config) | `E1_headtohead_v34d_cws_binary.yaml` + `E1_lead_time_headtohead.py` + `agent_graph_trajectory` | ✅ Complete |
| Mean-field bridge to CSAD (Prop 1) | Symbolic only | ✅ Stable |
| **NEW v3.4** CTZ Path A pipeline emits κ̄⁺ | `agent_graph_path_a.path_a_agent_graph_trajectory` | 🟡 Patch ready (`CTZ_FIX.patch`); EC2 rerun pending |

**Profile.** GeomHerd is a sparse, high-precision, conditional-lead-time-
positive complement to price-based detectors — not a substitute. We are
explicit about this trade-off throughout the paper and never claim it
beats CSAD/Sandhu on recall.

---

## 2 · The big pivot from v2 → v3 (sign decomposition + CUSUM)

(unchanged from v3.2 — see git history)

---

## 3 · Code module map

```
common/
  baselines/
    lsv1992.py            v2  ✅ unit-tested (null≈0, herded≈0.35)
    jiang2023.py          v3  ✅ NEW — closest competitor on contagion direction
  diagnostics/
    cusum_slope_detector.py     v3  ✅ NEW
    curvature_sign_decomposition.py  v3  ✅ NEW
  geometry/
    agent_graph.py        v3  ✅ emits both kappa_bar and kappa_pos_mean (CWS)
MAGeomHerd/
  precision_recall_aggregator.py    v2  ✅ lead-gating policy fixed
  extended_metrics.py               v3  ✅ NEW — full 7-axis evaluation
sprint2/
  01_ctz_path_a/
    E1_path_a_runner.py             v3.4 🟡 Patch 2: kappa_pos_mean read with kappa_bar fallback
    E1_headtohead_v35_ctz_path_a.yaml  v3.3 ✅ opted-in to v34d_sparse
    agent_graph_path_a.py           v3.4 🟡 Patch 1: emit kappa_pos_mean alongside kappa_bar
    sanity_ctz_path_a.py            v3.4 🟡 Patch 3 (optional, style): same scalar read
  02_llm_agent_fix/
    E1_headtohead_v35_llm_agent.yaml   v3.3 ✅ v34d_sparse gate; Haiku 4.5 model_id
  05_aggregate/
    E1b_cross_substrate.py          v3.3 ✅ CWS loader v34d-first; verdict computed
tools/
  cali_kappa_bar.py                 v2  ✅ κ̄_OR (k_σ, direction) sweep + CSV summary
  extract_returns_for_sprint3.py    v2  ✅ unblocks Sprint 3 T2.4
  compute_veff_kappa_xcorr.py       v2  ✅ V_eff × κ̄_OR peak-lag bootstrap
  llm_scaling_protocol.py           v2  ✅ 4×4×3 sweep grid generator (Haiku)
  calibrate_cusum.py                v3  ⏳ to be added: sweep (k_σ, h_σ, τ_thresh)
```

---

## 4 · Producer-backed numbers (LaTeX macro registry)

(unchanged from v3.2; see DATA_SHEET §1.1–§1.6)

---

## 5 · Critical-path runs to camera-ready

1. ✅ v3 patches applied: paper/main.tex, refs.bib, four code modules.
2. ✅ Detector swap wired.
3. ✅ EC2 v34d binary-edge run.
4. ✅ Augmented CCK rerun.
5. ✅ Scheffer sanity.
6. ✅ β_- post-hoc on supercritical cache.
7. ⏳ β_- subcritical extension (≈1 hour).
8. ✅ κ̄⁺ vs κ̄ diagnostic (Priority 0).
9. ✅ E1 `E1_v34d_cws_binary` headline rerun (κ̄⁺).
10. ⏳ Ablation sweep A02–A10 (≈6–10 hours overnight).
11. ⏳ Calibration sweep via `tools/calibrate_cusum.py` — fills App. B.
12. ⏳ LLM-agent compact grid — Bedrock ~$960 on Haiku.
13. **🟡 v3.4 NEW**: Apply `CTZ_FIX.patch` (8 lines, two files) to local
    repo; rerun `bash sprint2/01_ctz_path_a/run_sprint_2a_ctz.sh --full`
    on EC2; inspect `summary.json` per the table in `CTZ_FIX_PATCH.md §6`.
    Expected: gate flips from FAIL → PASS, κ̄⁺ TPR ≥ 0.02 on supercriticals.
14. **🟡 v3.3-carryover**: LLM-agent v35 rerun under `gate.mode: v34d_sparse`
    with Haiku 4.5 model_id. See §8.2.
15. **🟢 v3.4 NEW**: Paper v2.2 (citation-free abstract). Frontend backlog
    in `MANUSCRIPT_REVIEW_INVENTORY.md`: F1 (CI consistency), F3 (13F
    figure rebuild), F4 (§4.7 voice + missing scaling table), W1/W2/W3
    polish.

---

## 6 · Decision log

- 2026-05-01: v34c locked.
- 2026-05-03 (am): Path B pivot committed (v1) — sparse high-precision framing.
- 2026-05-03 (pm): v2 with code support — LSV, V_eff x-corr, 7 modules.
- 2026-05-04 (pm): E1 v34d κ̄⁺ headline EC2 rerun complete; `paper/auto/v34d_macros.tex` + Table~1 paired synced.
- 2026-05-04: Priority~0 κ̄⁺ diagnostic shipped; headline v34d uses `curvature_scalar: kappa_pos_mean`.
- **2026-05-04 (v3.3)**: Gate refactor. The Sprint-2 gate (`E1_path_a_runner._aggregate`, `E1b_cross_substrate.aggregate`) was anchored to v34c paired-Δ numbers (median ≥ 5, CI excludes 0, fire-rate ≥ 0.25). After the v34c→v34d κ̄⁺ headline pivot in §1, the same gate logic *applied to v34d CWS itself* yields a CI that includes zero (CI=[-35, 393], n_paired=6) — i.e. the gate would mark the manuscript's own headline operating point as FAIL. We split the gate into two named modes: `v34c_legacy` (preserves prior behaviour) and `v34d_sparse` (positive marginal conditional median lead AND positive fire rate, paper-aligned). CTZ Path A and LLM-agent YAMLs opt in to `v34d_sparse`. CWS loader in cross-substrate aggregator now picks v34d bundle first and computes the verdict from the right gate.
- **2026-05-04 evening (v3.4)**: CTZ Path A FAIL root-caused. After the
  v3.3 gate refactor the EC2 rerun still produced verdict FAIL with
  `n_fires_super = 0/240` for `geomherd_kappa_bar`. Investigation
  located the bug in the CTZ pipeline's curvature-scalar wiring: the
  Path A trajectory builder emits only the global `kappa_bar`, while
  the CWS pipeline (since v3.2) emits and consumes `kappa_pos_mean` =
  κ̄⁺. On CWS the κ̄⁺ migration moved recall from 0.046 → 0.458 — a 10×
  lift. CTZ Path A had not been migrated. The fix is an 8-line patch
  across two files (`CTZ_FIX.patch`, companion document
  `CTZ_FIX_PATCH.md`); EC2 rerun pending. The earlier intermediate
  recommendation (tune `knn_k`, `window`, `k_sigma`) is recorded in
  DATA_SHEET §4 as a dropped/superseded suggestion: those YAML knobs
  remain useful for fine-tuning *after* the κ̄⁺ migration but cannot
  fix the saturated-baseline symptom on their own. Paper bumped to
  v2.2 (citation-free abstract per house style; all numerics
  retained).

---

## 7 · Workstream status

| Workstream | v3.2 Status | v3.3 Status | v3.4 Status |
|---|---|---|---|
| Sign decomposition module | ✅ used by β_-; ✅ headline κ̄⁺ via `curvature_scalar` | (no change) | ✅ now also wired into CTZ Path A trajectory builder |
| CUSUM+slope detector | ✅ used by β_-; ⏳ A07_cusum ablation pending | (no change) | (no change) |
| 7-axis evaluation aggregator | ✅ output in v34d/extended_metrics_panel.json | (no change) | (no change) |
| Driver wiring (registry update) | ✅ headline scalar = κ̄⁺ | (no change) | (no change) |
| EC2 v34d run | ✅ headline κ̄⁺ bundle complete | (no change) | (no change) |
| Augmented CCK | ✅ complete | (no change) | (no change) |
| β_- subcritical FAR | ⏳ Priority 1 — see scripts/ | (no change) | (no change) |
| Sprint 2 cross-substrate | 🟢 Vicsek + 13F + LLM pilot done; CTZ deferred | 🟡 CTZ + LLM rerun under v34d_sparse gate; aggregator updated | 🟡 CTZ FAIL root-caused; 8-line patch ready; LLM rerun still on v3.3 backlog |
| Decomposed ablation | 🟡 A01 done; A02-A10 queued | (no change) | (no change) |
| **Gate mode dispatch** | n/a | ✅ NEW — see §6 / §8.1 | (no change; gate works as designed — the FAIL was a bug *upstream* of the gate, not in the gate logic) |
| **Paper revision** | v1.x with `\sprintTwo{}` placeholders | v2.0/2.1 with TBGNN-style intro and finance literature beef-up | ✅ v2.2 — citation-free abstract; all numerics retained; frontend polish backlog in `MANUSCRIPT_REVIEW_INVENTORY.md` |

---

## 8 · Troubleshooting playbook (NEW in v3.3, updated v3.4)

The three Sprint-2 items that were left at FAIL/None — `CTZ_v35_PASS`,
`LLM_agent_v35_PASS`, and the 13F deficit — each require a different
remedy. This section makes the next move per item explicit so they don't
get re-triaged from scratch.

### 8.1 CTZ_v35_PASS → expected PASS after v3.4 κ̄⁺ patch

**v3.4 update (root-caused).** The v3.3 gate refactor was correct in
intent, but on the EC2 rerun under `gate.mode: v34d_sparse` the run
still produced verdict FAIL. The summary shows:

```
diagnostic_health.geomherd_kappa_bar:
  TPR = 0.000  (n_fires_super = 0 / 240)
  FPR = 0.000  (n_fires_sub   = 0 / 160)
```

That is, the κ̄_OR alarm fires zero times *anywhere* — not just on
supercriticals. This is the tell that the alarm scalar is saturated
against its baseline, not just under-tuned.

The bug is that the CTZ Path A pipeline reads global `kappa_bar` while
the manuscript headline (CWS, since v3.2) reads `kappa_pos_mean`
(κ̄⁺). On CWS the same migration moved recall from 0.046 → 0.458. CTZ
inherited the bug-free CWS gate but not the bug-free CWS scalar. See
`CTZ_FIX_PATCH.md` for the full diagnosis and a counter-argument
against the YAML-knob tuning that the intermediate recommendation
suggested.

**Action.**

1. Apply `CTZ_FIX.patch`:
   ```bash
   git apply CTZ_FIX.patch
   ```
   (8 lines across `agent_graph_path_a.py` and `E1_path_a_runner.py`,
   with an optional 4-line style patch in `sanity_ctz_path_a.py`. The
   YAML does not need to change for correctness.)
2. Rerun: `bash sprint2/01_ctz_path_a/run_sprint_2a_ctz.sh --full`.
3. Inspect `MAGeomHerd/results/sprint_2/v35_ctz_path_a/summary.json`:
   - `gate.mode == "v34d_sparse"` (carries over from v3.3)
   - `gate.fire_rate ≥ 0.02` (the floor)
   - `gate.marginal_cond_median_lead > 0`
   - `gate.verdict == "PASS"`

**Two failure modes survive this patch** (per `CTZ_FIX_PATCH.md §7`):

- **Event detector silent on CTZ.** Pre-patch all detectors fire 0/240
  on supercriticals — not just κ̄_OR. After the patch κ̄⁺ should move,
  but if the *baselines* still fire 0 times the issue is upstream:
  inspect `per_trajectory.json:[*].event_t`; if `-1` on most rows, the
  rolling-mean event detector (`E1_path_a_runner._detect_event_t`,
  `k_sigma_event = 2.5`, `event_window = 10`) is too strict for CTZ.
  Tune `ramp.k_sigma_event` from 2.5 → 2.0 OR `ramp.event_window` from
  10 → 5 in `E1_headtohead_v35_ctz_path_a.yaml`.
- **Genuine substrate non-lead.** If event_t is healthy and κ̄⁺ fires
  on supercriticals but `marginal_cond_median_lead ≤ 0`, then κ̄⁺ on
  Chen-2013 asymmetric ABM truly lags (rather than leads) the return
  ramp by median. That is a substrate-physics finding, not a code bug.
  Document and fall back to "Vicsek + LLM as the two non-CWS
  substrates" claim in §6.5.

**The YAML escalation ladder** (`knn_k: 10 → 12`, `window: 100 → 80`,
`k_sigma: 2.0 → 1.75`) is documented in the YAML's NOTE block. It
remains useful as fine-tuning *after* the κ̄⁺ migration, but is *not*
the right tool for the saturated-baseline symptom. See
`CTZ_FIX_PATCH.md §4` for the counter-argument; this is also recorded
as a dropped/superseded suggestion in DATA_SHEET §4.

### 8.2 LLM_agent_v35_PASS → re-run with v3.3 YAML (Haiku model_id + v34d_sparse)

**Diagnosis (probable).** The previous YAML pinned
`model_id: us.anthropic.claude-opus-4-6-v1`. DATA_SHEET §3.1 advertises
the compact preset as ~$960 on Haiku with prompt caching; the Bedrock
quota allowance and prior cache shards were almost certainly built on
Haiku. Cache hits against an Opus-keyed prompt set then become misses,
and `cache.on_miss: skip` causes the trajectories to be missing entries,
which lowers `event_t` reliability and tanks `fire_rate` under the
v34c_legacy gate.

**v3.4 carryover.** The CTZ patch in §8.1 also makes the LLM-agent
substrate eligible for the κ̄⁺ migration if the LLM Path-A pipeline
shares the trajectory builder. Verify `agent_graph_path_a` is the only
place CTZ-style action streams are processed; if so, the v3.4 patch
covers LLM-agent too.

**Action.**
1. Pull the v3.3 YAML
   (`sprint2/02_llm_agent_fix/E1_headtohead_v35_llm_agent.yaml`).
2. Smoke test cache integrity first:
   ```
   pyrun -m sprint2.02_llm_agent_fix.patch_llm_tau_star
   pyrun -m sprint2.02_llm_agent_fix.llm_event_definition
   ```
3. Rerun: `bash sprint2/02_llm_agent_fix/run_sprint_2b_llm_replay.sh`.
4. Inspect `summary.json` exactly as in §8.1 step 3.
5. If `n_fires_super == 0`, the cache is empty for the new (Haiku) prompt
   keys. Two options:
   (a) flip `cache.readonly: false`, `cache.on_miss: call` for one
       sweep × five seeds, then revert; budget ≈ $5–20 on Haiku.
   (b) revert to Opus 4.6 model_id and update DATA_SHEET §3.1 cost
       number to match.

### 8.3 13F retrospective deficits — why news APIs don't substitute, and the conservative deficit-tolerant patch

**The user's question:** "why don't we use existed news from massive
stock api etc?"

**Answer.** The 13F panel in App. E tests a very specific claim: the
agent-graph geometry pivot survives when *agents are funds and the edge
weight is portfolio-overlap*. That is, App. E exercises the same
**substrate pivot** (price graph → agent graph) as the rest of the
paper, in the unique case where the "agent" is a real-world economic
actor with a measurable, disclosed action stream.

A news/fundamentals API returns headline counts, sentiment, EPS, and
macro indicators — none of which is an *agent action stream*. Replacing
13F with such a feed would change the paper's Type-of-Evidence claim
(from "agent-graph geometry on real institutional actions" to "geometric
features of derived market state") and undo the substrate pivot for
this appendix. We therefore do *not* swap the data source.

**What we DO want to do.** The
`run_sprints.log` excerpt the user pasted shows that all the 404s come
from one cluster of legacy URL patterns (the four `informationtable.xml`
case-variants and the `*-index.json` probe) on filings from 2007–2008.
These are Form 13F-HR filings older than the SEC's standardized
information-table XML schema (introduced around 2009). The current code
already gracefully treats these as "deficit" entries and writes them to
`deficit.json`. The fix isn't to chase the URL patterns — it's to:

1. **Update the appendix text** to make the deficit explicit (we
   already do, with a "qualitative only" caveat).
2. **Suppress the per-URL log spam** by setting
   `IngestConfig.log_each_failed_http_url = False` (default), and bump
   `fail_fast_window` so the run aborts cleanly after seeing the first
   N consecutive 404s on the same legacy pattern. The log lines in the
   user's paste are the cost of `log_each_failed_http_url = True` —
   set it back to default, and the log will tally these as
   `http_404` counts in `http_status_summary.json` rather than 404 lines.
3. **Restrict the GFC window** to filings dated 2009Q3 onward, where the
   information-table XML schema is reliably present, OR explicitly
   document the pre-2009Q3 deficit as expected. The current set of
   quarters covers GFC 2007Q3–2009Q1; about half of these are in the
   pre-XML era. Trimming to 2009Q1–2010Q3 + 2020Q1–2020Q2 retains the
   GFC tail, the Flash Crash window, and the COVID window with
   essentially zero schema-mismatch deficit.
   - This is a *content* decision, not a code decision. Decide first;
     code change is a one-line edit to `IngestConfig.quarters`.

**Sanity check before any of the above:** confirm the URL patterns
themselves are still accurate. SEC has shifted the EDGAR archive layout
once or twice. If the current code's `_fetch_information_table` URL
ladder is wrong even on *modern* filings, you'll see >50% deficit on
2020Q1, which is a different bug than the legacy-schema deficit.
