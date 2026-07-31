# WO-3 — MANIFEST AND RUNBOOK

**What this is.** Everything the **existing cache can already support**, with no
rebuild. Eight new files, zero changed files, 108 unchanged files carried so the
tree is complete.

> ## ⚠️ Unzip as an **overlay**, not a replacement
>
> ```bash
> cd geom-herd-traders-1
> unzip -o geomherd_wo3.zip          # overwrites .py files, adds geomherd_ext/
> ```
>
> The zip contains **`.py` files only**, because `condense.py` globs `*.py`.
> It does **not** contain `cache/`, `experiments/*/config.yaml`, `results/`,
> `data/`, `auto/`, `pyproject.toml`, `Makefile`, `requirements.txt`,
> `References.bib`. Replacing the directory would delete hours of cached
> geometry. Overlaying touches nothing outside the file list below.
>
> Nothing under `geomherd/` is modified in this work order — every changed byte
> is inside the new `geomherd_ext/` package, which did not previously exist in
> the tree. There is no clobber risk and no rollback needed: `rm -rf
> geomherd_ext/` reverts it completely.

---

## Run it

```bash
# 1. wiring proof: no cache, no config, no network, ~30 s
python -m geomherd_ext.smoke                       # expect 17/17

# 2. the real run against your biggest cache tranche, ~2 min at 800 traces
python -m geomherd_ext.wo3_gate --cache cache/traces --out results/wo3
```

`--hash` defaults to the tranche with the most traces, which is
`943b3ec4cfed3bde` (160 seeds × 5 sweep levels = 800 trajectories). Pin it
explicitly if you want a different one:

```bash
python -m geomherd_ext.wo3_gate --cache cache/traces --hash 0f745b62fdc1c3ed
python -m geomherd_ext.wo3_gate --cache cache/traces --statistic cusum   # legacy detector
```

Outputs land in `results/wo3/`: `probe.json`, `label_audit.csv`,
`orientation_audit.csv`, `density_control.csv`,
`discrimination_before_after.csv`, `fusion.csv`, `frontier.csv`,
`paired_at_budget.csv`, `scoreboard.json`.

---

## The four changes, and why each is a correction rather than a tuning knob

The mandate is a better model, not a better number, and those come apart the
moment a threshold gets moved after seeing a result. Each change below either
fixes a defect, removes a hyperparameter, or adds a control that can only make
the number *worse* if the claim is false.

### 1 · Orientation — a bug, not a reporting nicety

`geomherd/evaluation/panel.py::evaluate_trace` builds `OneSidedCUSUM("up", …)`
for **every** signal. Six of the nineteen declared signals are *lower is more
alarming*: CSAD, Lap-CSAD, Jiang, V_eff, τ_sing, and κ̄⁻. A detector scored in
the wrong direction reflects its AUROC across chance, so 0.438 is really 0.562.

Three rows of Table 3 sit just below 0.5 (LSV 0.438, AA-MI 0.434, Jiang 0.481)
and all three were scored "up". Whether they are weak baselines or **reversed**
baselines decides whether "we beat this baseline" is safe to write. On the
synthetic check a deliberately inverted comparator scored **0.28 as-configured
against 1.00 as-declared** — a 0.72 penalty it was wearing unfairly.

This makes the head-to-head **harder**. That is the point.

It is also why κ̄⁻ cannot currently be used at all: the bridge channel deepens
(becomes more negative) as contagion wiring forms, so an upward CUSUM on it
fires on the recovery.

### 2 · Label — score against the event, not the parameter

`score_discrimination` uses `supercritical`, the sweep parameter. That answers
"was the system fragile". The detector should be scored on "did coordination
happen". Step 2 measures the subcritical event rate and says which label is in
force; if it exceeds 0.05, an alarm before a subcritical event is a **true**
positive and the reported FAR is inflated by exactly that excess.

Both labels are reported. Neither is chosen for flattering the number.

### 3 · Detector — GLR instead of a fixed-*k* CUSUM

Page's CUSUM is optimal *for the shift size you tuned k to*. The shift size here
is a function of κ/κ_c and therefore differs across the sweep, so a fixed *k* is
mis-tuned on most of it — which is precisely why the repo needs a 5×5 grid over
(k_σ, h_σ). The generalised-likelihood-ratio statistic maximises over the
unknown changepoint **and** the unknown post-change mean, so it is uniformly
sensitive and **removes a hyperparameter from the paper** rather than adding one.

Measured on the smoke fixture: at a small (0.5 σ) shift, GLR separates on 1.00 of
replicates against 0.95 for a k = 2.0 CUSUM; at a large shift both are 1.00. It
never loses, and it wins where the sweep is weakest.

Both are shipped. `--statistic cusum` reproduces the legacy detector exactly, so
every before/after is measured on the same trajectories in the same run.

### 4 · Signals — density control, and fusion

**Density control.** Density beats curvature 0.974 vs 0.894 and the manuscript
answers with prose. The rigorous answer is a degree-preserving rewiring null,
which needs the snapshot graphs and therefore the rebuild. The cheap version
runs today: fit the calm relationship κ = a + b·density on **pre-baseline
snapshots only** (causal, label-free), then use the residual. Plus a nested
out-of-fold test — *given* density, does curvature add anything? — scored by
seed block so the increment cannot be manufactured by fitting.

If the residual still discriminates, curvature carries structure density does
not explain. If it does not, we learn that in two minutes instead of after a
multi-hour re-run.

**Fusion.** The paper watches one channel at a time. Cohesion, bridge density
and flow are different mechanisms on the same geometry, and a detector watching
one discards the other two. Rank fusion is the default because it has **no
fitted parameters at all** — the smoke suite proves it by inverting every label
and getting a bit-identical score. It is applied per snapshot, so the fused
channel produces a real **alarm time** and enters the frontier, which a fused
peak score alone never could.

The fusion table scores each single channel alongside every combination: *a
fusion that does not beat its best part is a complication, not a contribution.*

---

## How to read the output

**Step 7 is the headline.** Every detector is re-thresholded on the *no-event*
pool to the same false-alarm allowance, then scored on censored detection delay.
That converts "our number is bigger at a threshold we chose" into the standard
change-point comparison, and it retires the reviewer's *"of course it's early,
it's always on"* permanently. Publish the frontier whichever way it comes out —
it is the artifact that was asked for.

Three things to look at first:

| Look at | Because |
|---|---|
| the gap between `conditional_median_lead_steps` and `censored_mean_lead_steps` | a large gap means the detector is rarely firing and the conditional number was never a performance measure. In the reference build a recall-0.05 detector posted 200 conditional against 10 censored |
| `n_paired` vs `cofire_bound` in Step 8 | `n_paired ≤ min(recall_a, recall_b) × n_eligible`. This is the arithmetic that makes "361 paired trajectories" against 240 eligible ones impossible, whatever p sits beside it |
| `p_floor` and `reachable` | the exact sign-flip test floors at 2⁻ⁿ. At n = 5 the smallest attainable p is 0.031 and nothing below n ≈ 8 survives Holm across three comparators **however large the effect**. A row marked unreachable is underpowered, not null — and the fix is seeds, never rhetoric |

**If the frontiers cross**, the honest claim is regime-specific — "dominates in
the low-FAR regime", stated exactly that way. That is still publishable. Tuning
until they stop crossing is not.

---

## What is still blocked on the rebuild (WO-4)

Two signals the manuscript reports numbers for are **not in any cache**, and the
gate says so on every run:

- **`kappa_neg_mean`** — the bridge *depth*. Contagion discrimination is scored
  at AUROC 0.898 on the depth; the *fraction* β⁻ scores 0.267. The number in the
  paper is currently unrecomputable.
- **`tau_sing`** — implemented in `geomherd/geometry/ricci_flow.py` and **called
  by nothing**. Contribution 3 has no data at all.

Plus the **dyad guard**: an isolated 2-node component has μᵢ = μⱼ, so W₁ = 0 and
κ = +1 **exactly** — above any real clique (K₄ = +0.667). Fragmented,
*non-coordinating* subcritical graphs therefore read as maximal positive
curvature, and in the reference build adding the guard moved AUROC **0.27 →
0.83**. Whether that helps or hurts here is an empirical question; it is not one
that can be answered from cached scalars.

**All three land in one rebuild**, because adding a signal does not change the
content hash — it covers the config, not the signal list — so each addition
alone forces a full geometry pass and stale traces will not self-invalidate.
`rm -rf cache/traces` (or re-key) before rebuilding.

Run WO-3 first. Its numbers tell us which channels are worth persisting and
whether the density control already settles INT-4, so the one expensive pass is
spent on the right signal set.

---

## File manifest

8 new · 0 changed · 108 unchanged.

### New — the whole of the change

| File | What it is |
|---|---|
| `geomherd_ext/__init__.py` | package surface |
| `geomherd_ext/orient.py` | the declared-orientation table and the audit that measures the all-up bug per signal |
| `geomherd_ext/adapter.py` | frozen cache → oriented `Slate`; recovers the snapshot stride, puts τ\* in snapshot space, carries both labels |
| `geomherd_ext/detect.py` | vectorised GLR + repo-compatible CUSUM, matched-FAR thresholds, Kaplan–Meier, censored *and* conditional lead |
| `geomherd_ext/frontier.py` | the matched-FAR frontier, paired tests with the co-fire bound and p-floor, the label audit |
| `geomherd_ext/enhance.py` | density-controlled channels, nested out-of-fold ΔAUC, leakage-free rank fusion |
| `geomherd_ext/wo3_gate.py` | the runner — legacy and improved, side by side, one cache |
| `geomherd_ext/smoke.py` | 17 known-answer tests; no cache, no config, no network |

### Unchanged — carried so the tree is complete

Everything under `geomherd/`, `experiments/*/run.py`, `patches/`, `scripts/`,
`tests/`, `tools/`, plus `reviewer_response.py` and `verify_paired_set.py`.
Byte-identical to your dump; overlaying them is a no-op.

<details><summary>Full file list (116 files)</summary>

| File | Status |
|---|---|
| `experiments/E01_lead_time_cws/run.py` | unchanged |
| `experiments/E02_lead_time_cws_recall/run.py` | unchanged |
| `experiments/E03_lead_time_llm/run.py` | unchanged |
| `experiments/E04_n_scaling/run.py` | unchanged |
| `experiments/E05_calibration_sweep/run.py` | unchanged |
| `experiments/E06_ablations/run.py` | unchanged |
| `experiments/E07_augmented_cck/run.py` | unchanged |
| `experiments/E08_augmented_cck_pooled/run.py` | unchanged |
| `experiments/E09_beta_minus_contagion/run.py` | unchanged |
| `experiments/E10_sign_threshold_sensitivity/run.py` | unchanged |
| `experiments/E11_aa_mi_sweep/run.py` | unchanged |
| `experiments/E12_agent_vs_price_lag/run.py` | unchanged |
| `experiments/E13_vicsek_transfer/run.py` | unchanged |
| `experiments/E14_vicsek_lead_time/run.py` | unchanged |
| `experiments/E15_forecasting/run.py` | unchanged |
| `experiments/E16_forecasting_paired/run.py` | unchanged |
| `experiments/E17_realdata_retrospective/run.py` | unchanged |
| `experiments/E18_compute_benchmark/run.py` | unchanged |
| `experiments/E19_stylized_facts/run.py` | unchanged |
| `experiments/E20_afr3_vs_orc/run.py` | unchanged |
| `experiments/E21_negative_control/run.py` | unchanged |
| `geomherd/__init__.py` | unchanged |
| `geomherd/baselines/__init__.py` | unchanged |
| `geomherd/baselines/implementations.py` | unchanged |
| `geomherd/baselines/registry.py` | unchanged |
| `geomherd/cache/__init__.py` | unchanged |
| `geomherd/cache/traces.py` | unchanged |
| `geomherd/detectors/__init__.py` | unchanged |
| `geomherd/detectors/base.py` | unchanged |
| `geomherd/detectors/composite.py` | unchanged |
| `geomherd/detectors/cusum.py` | unchanged |
| `geomherd/detectors/ewma.py` | unchanged |
| `geomherd/detectors/kendall_tau.py` | unchanged |
| `geomherd/detectors/scheffer_csd.py` | unchanged |
| `geomherd/detectors/zscore.py` | unchanged |
| `geomherd/evaluation/__init__.py` | unchanged |
| `geomherd/evaluation/metrics.py` | unchanged |
| `geomherd/evaluation/panel.py` | unchanged |
| `geomherd/experiments/__init__.py` | unchanged |
| `geomherd/experiments/common.py` | unchanged |
| `geomherd/experiments/lead_time.py` | unchanged |
| `geomherd/experiments/suite.py` | unchanged |
| `geomherd/figures/__init__.py` | unchanged |
| `geomherd/gate/__init__.py` | unchanged |
| `geomherd/gate/ledger.py` | unchanged |
| `geomherd/geometry/__init__.py` | unchanged |
| `geomherd/geometry/agent_graph.py` | unchanged |
| `geomherd/geometry/correlation_graph.py` | unchanged |
| `geomherd/geometry/csad_bridge.py` | unchanged |
| `geomherd/geometry/ollivier_ricci.py` | unchanged |
| `geomherd/geometry/ricci_flow.py` | unchanged |
| `geomherd/geometry/sign_decomposition.py` | unchanged |
| `geomherd/geometry/transport.py` | unchanged |
| `geomherd/macros/__init__.py` | unchanged |
| `geomherd/macros/emit.py` | unchanged |
| `geomherd/pipelines/__init__.py` | unchanged |
| `geomherd/pipelines/config.py` | unchanged |
| `geomherd/pipelines/seed_runner.py` | unchanged |
| `geomherd/pipelines/trajectory.py` | unchanged |
| `geomherd/signals/__init__.py` | unchanged |
| `geomherd/signals/veff.py` | unchanged |
| `geomherd/statistics/__init__.py` | unchanged |
| `geomherd/statistics/auroc.py` | unchanged |
| `geomherd/statistics/bootstrap.py` | unchanged |
| `geomherd/statistics/cluster_robust.py` | unchanged |
| `geomherd/statistics/multiple_testing.py` | unchanged |
| `geomherd/statistics/newey_west.py` | unchanged |
| `geomherd/stylized_facts/__init__.py` | unchanged |
| `geomherd/substrates/__init__.py` | unchanged |
| `geomherd/substrates/base.py` | unchanged |
| `geomherd/substrates/cws.py` | unchanged |
| `geomherd/substrates/realdata.py` | unchanged |
| `geomherd/substrates/vicsek.py` | unchanged |
| `geomherd/tables/__init__.py` | unchanged |
| `geomherd/verify/__init__.py` | unchanged |
| `geomherd_ext/__init__.py` | **NEW** |
| `geomherd_ext/adapter.py` | **NEW** |
| `geomherd_ext/detect.py` | **NEW** |
| `geomherd_ext/enhance.py` | **NEW** |
| `geomherd_ext/frontier.py` | **NEW** |
| `geomherd_ext/orient.py` | **NEW** |
| `geomherd_ext/smoke.py` | **NEW** |
| `geomherd_ext/wo3_gate.py` | **NEW** |
| `patches/audit_figure.py` | unchanged |
| `patches/e10_density_control.py` | unchanged |
| `patches/e11_far_cost_and_vicsek.py` | unchanged |
| `patches/e12_metric_audit.py` | unchanged |
| `patches/e17_gate.py` | unchanged |
| `patches/geomherd_style.py` | unchanged |
| `patches/remake_fig2.py` | unchanged |
| `reviewer_response.py` | unchanged |
| `scripts/build_cache.py` | unchanged |
| `scripts/emit_paper_macros.py` | unchanged |
| `scripts/flatten.py` | unchanged |
| `scripts/geomherd_figstyle.py` | unchanged |
| `scripts/make_money_figure.py` | unchanged |
| `scripts/run_gate.py` | unchanged |
| `scripts/selftest.py` | unchanged |
| `scripts/verify_paired_set.py` | unchanged |
| `tests/__init__.py` | unchanged |
| `tests/data_integrity/__init__.py` | unchanged |
| `tests/data_integrity/test_no_placeholders.py` | unchanged |
| `tests/integration/__init__.py` | unchanged |
| `tests/integration/test_end_to_end.py` | unchanged |
| `tests/test_sign_lock.py` | unchanged |
| `tests/unit/__init__.py` | unchanged |
| `tests/unit/test_detectors.py` | unchanged |
| `tests/unit/test_geometry.py` | unchanged |
| `tests/unit/test_pipeline_bits.py` | unchanged |
| `tests/unit/test_statistics.py` | unchanged |
| `tools/fetch_binance_prices.py` | unchanged |
| `tools/fetch_coinbase_prices.py` | unchanged |
| `tools/fetch_external_prices.py` | unchanged |
| `tools/make_synthetic_depeg.py` | unchanged |
| `tools/run_sign_lock.py` | unchanged |
| `verify_paired_set.py` | unchanged |

</details>

---

## Acceptance self-check

Run these before WO-4.

- [ ] `python -m geomherd_ext.smoke` → **17/17**
- [ ] `python -m geomherd_ext.wo3_gate --cache cache/traces --out results/wo3`
      completes and writes nine files
- [ ] `probe.json` lists all 12 content hashes and names the tranche used
- [ ] Step 2 prints a subcritical event rate, and the label in force follows from
      it rather than from preference
- [ ] Step 3 `legacy_penalty` is **> 0** for at least CSAD and Lap-CSAD — if it
      is zero everywhere, the orientation table does not match your signal names
- [ ] Step 7 every `far_realised ≤ budget`
- [ ] Step 8 no row has `n_exceeds_bound == True`
- [ ] The scoreboard delta for `kappa_pos_mean` is reported **whichever way it
      moves**, and if it moves down that is the finding

**Do not** re-tune `--k-sigma`, `--baseline-w` or `--budgets` to improve a
number. The budgets are a sweep, not a choice; the baseline window is pinned by
decision D2, not by outcome.
