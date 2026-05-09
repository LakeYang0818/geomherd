# GeomHerd — Developer Guide (Paper 1)

---

## 1. Repository layout

```
.
├── GeomHerd/common/                   # shared library (P1 + future P2/P3)
│   ├── abm/                  # ABM engines (calibrated)
│   │   ├── chen2013.py       # Chen-Zheng-Tan asymmetric ABM (PLOS ONE 2013)
│   │   ├── cont_bouchaud.py  # Cont-Bouchaud percolation (Eur Phys J B 2000)
│   │   ├── cividino_sornette.py  # O(n) vector spin ABM (PRR 2023)  ← workhorse
│   │   └── vicsek.py         # 2-D self-propelled particles (PRL 1995)
│   ├── geometry/             # diagnostics
│   │   ├── ollivier_ricci.py # ORC + Ricci flow + agent-graph helpers
│   │   ├── pinch_points.py   # τ_sing detector + pinch-edge finder
│   │   ├── csad_bridge.py    # Proposition 1 + augmented CCK + Granger
│   │   └── curvature_features.py  # 5-dim robust feature set
│   ├── tokenizer/
│   │   └── hierarchical_vq.py  # 2-level VQ + V_eff
│   └── utils/
│       ├── stylized_facts.py # Cont (2001) regularities
│       ├── statistics.py     # BCa, IAAFT, AUROC, ARL₀, Mann-Kendall, …
│       └── plotting.py       # figure helpers
│
├── GeomHerd/               # Paper 1 specific (active headline + sprints)
│   ├── experiments/          # active runners only (`run_all.sh`, E-series, …)
│   ├── configs/              # Hydra-style YAMLs (active)
│   ├── paper_assets/         # figure drivers for the Overleaf pipeline
│   ├── results/              # generated artifacts (E1, sprint_*; not legacy D1–D6)
│   └── tests/                # pytest unit tests
│
├── archive/                  # closed / superseded pipelines
│   ├── experiments_legacy/   # D1–D6 calibration-era runners (optional replay)
│   ├── figures_legacy/figures/  # old figure drivers reading D-series archives
│   ├── results/D_series_legacy/ # frozen D1–D6 npz/json outputs
│   └── configs/              # includes legacy `D5_tausign_ews.yaml`
│
└── original/                 # frozen snapshot of the legacy GeomHerd repo
    ├── geom_herd/            # P1-relevant subset, used as reference only
    ├── experiments/          # legacy experiment scripts (read-only)
    ├── scripts/setup.sh
    └── .archive/             # P2/P3 deferred (LLM agents, transformer,
                              # data adapters) AND dropped (trading,
                              # strategy) modules — DO NOT IMPORT
```

---

## 2. Paper-↔-code master table

The columns are: **paper artifact** (Skeleton.tex section, figure, or
table), **runner** (the script that produces it), **library calls** (the
critical path through `GeomHerd/common/`), **headline number(s)** (what the paper
claims), and **status**. The status legend is:

- 🟢 **DONE** — implemented, smoke-tested, headline reproducible
- 🟡 **STUB** — interface defined, returns sensible defaults; needs work
- 🔴 **TODO** — not yet started


| Paper artifact                                 | Runner                               | Library calls                                                                                                                                                             | Headline number                                   | Status |
| ---------------------------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- | ------ |
| §3 setting + App B                             | `archive/experiments_legacy/D1_calibration.py`      | `common.abm.{Chen,ContBouchaud,OnVector}`*, `common.utils.stylized_facts.compute_all_stylized_facts`                                                                      | α≈3, β∈[0.2,0.4], kurt>5 (SP500)                  | 🟢     |
| §8 Table 1 row 1 (D1)                          | same                                 | same + `gate_check()` in D1                                                                                                                                               | "all simulators pass"                             | 🟢     |
| §4 Diagnostic A + Fig 2 + Table 1 row 2 (D2)   | `archive/experiments_legacy/D2_curvature_regime.py` | `common.geometry.{OllivierRicciCurvature,compute_geometric_metrics}`, `common.utils.statistics.cohens_d_with_ci`                                                          | **                                                | d      |
| §5 Diagnostic B + Fig 3 + Table 2 + App D (D5) | `archive/experiments_legacy/D5_tausign_ews.py`      | `common.geometry.{TauSingDetector,detect_pinch_points,multi_seed_lead_times}`, `common.utils.statistics.{cluster_bootstrap_lead,auroc_ews,vus_roc,paired_bootstrap_test}` | **lead ∈ [8, 24]**, det. rate > 70%, AUROC > 0.85 | 🟢     |
| §6 Diagnostic C + Fig 4 + Table 1 row 3 (D3)   | `archive/experiments_legacy/D3_veff_collapse.py`    | `common.tokenizer.{HierarchicalTokenizer,effective_vocabulary,tokenize_abm_output}`                                                                                       | **K_2 = 8**, V_eff monotone in s                  | 🟢     |
| §7 Proposition 1 + Fig 5 + App F (D4)          | `archive/experiments_legacy/D4_bridge.py`           | `common.geometry.csad_bridge.{validate_csad_curvature_bridge,augmented_csad_regression,bootstrap_null,granger_causality_test}`                                            | b≈0.5 (R²>0.5), γ₃<0 (p<0.05), lead ℓ≈−20         | 🟢     |
| §10 + Fig 6 + App G (D6)                       | `archive/experiments_legacy/D6_vicsek.py`           | `common.abm.vicsek.VicsekModel`, `common.geometry.compute_geometric_metrics`, `common.tokenizer.effective_vocabulary`                                                     | bimodal κ in ordered phase;                       | d      |
| Fig 1 (pedagogical)                            | `archive/figures_legacy/figures/fig1_pedagogical.py`        | `common.geometry.{OllivierRicciCurvature,detect_pinch_points}` on toy graphs                                                                                              | n/a                                               | 🟡     |
| Fig 2 (D2 violins)                             | `archive/figures_legacy/figures/fig2_curvature_violins.py`  | reads `archive/results/D_series_legacy/D2/violin_data.npz`                                                                                                                                        | n/a                                               | 🟡     |
| Fig 3 (D5 ROC + leads)                         | `archive/figures_legacy/figures/fig3_d5_roc.py`             | reads `archive/results/D_series_legacy/D5/`*                                                                                                                                                      | n/a                                               | 🟡     |
| Fig 4 (D3 V_eff curve)                         | `archive/figures_legacy/figures/fig4_veff_curve.py`         | reads `archive/results/D_series_legacy/D3/veff_by_s.npz`                                                                                                                                          | n/a                                               | 🟡     |
| Fig 5 (D4 bridge)                              | `archive/figures_legacy/figures/fig5_d4_bridge.py`          | reads `archive/results/D_series_legacy/D4/`*                                                                                                                                                      | n/a                                               | 🟡     |
| Fig 6 (D6 Vicsek)                              | `archive/figures_legacy/figures/fig6_vicsek.py`             | reads `archive/results/D_series_legacy/D6/*`                                                                                                                                                      | n/a                                               | 🟡     |


---

## 3. Salvage map (what came from `original/`, what was rewritten)


| `GeomHerd/common/` file                   | Source in `original/`                      | Action                                   |
| -------------------------------- | ------------------------------------------ | ---------------------------------------- |
| `abm/chen2013.py`                | `geom_herd/abm/chen_abm.py`                | verbatim copy + import-rewrite           |
| `abm/cont_bouchaud.py`           | `geom_herd/abm/cont_bouchaud.py`           | verbatim copy + import-rewrite           |
| `abm/cividino_sornette.py`       | `geom_herd/abm/on_vector_abm.py`           | verbatim copy + import-rewrite           |
| `abm/vicsek.py`                  | (none)                                     | **NEW** — was missing                    |
| `geometry/ollivier_ricci.py`     | `geom_herd/geometry/curvature.py`          | verbatim copy                            |
| `geometry/csad_bridge.py`        | `geom_herd/geometry/csad_bridge.py`        | verbatim copy                            |
| `geometry/curvature_features.py` | `geom_herd/geometry/curvature_features.py` | verbatim copy                            |
| `geometry/pinch_points.py`       | (partial; was tied to flow iter steps)     | **REWRITTEN** — adaptive baseline + EWMA |
| `tokenizer/hierarchical_vq.py`   | `geom_herd/tokenizer/hierarchical_vq.py`   | verbatim copy                            |
| `utils/stylized_facts.py`        | `geom_herd/utils/stylized_facts.py`        | verbatim copy                            |
| `utils/plotting.py`              | `geom_herd/utils/visualization.py`         | verbatim copy                            |
| `utils/statistics.py`            | (none)                                     | **NEW** — rliable-grade reporting        |


`original/.archive/` deferred for P2 (LLM agents, transformer) or P3
(data adapters, real-data calibration) or dropped entirely (trading,
risk gate, strategy/Sharpe — banned per kickoff).

---

## 4. Critical-path data flow

```
ABM run  ──►  agent interaction graph  ──►  ORC per edge  ──►  pinch points
                                              │                  │
                                              ▼                  ▼
                                         κ̄(t)              κ_p(t) ──► τ_sing
                                              │                  │
                                              ▼                  ▼
                                       D2 / D4 panels       D5 ROC + leads
                                              │
                                              ▼
                                  hierarchical VQ ──► V_eff(s) ──► D3 collapse
```

`D6` substitutes `Vicsek` for `OnVectorABM` at the front — every
downstream block is unchanged.

---

## 5. Running the experiments

```bash
# from repository root, with PYTHONPATH=.
pip install -r GeomHerd/common/requirements.txt

# Smoke (everything in ~5 minutes total, CPU-only):
python archive/experiments_legacy/D1_calibration.py    --quick
python archive/experiments_legacy/D2_curvature_regime.py --quick
python archive/experiments_legacy/D3_veff_collapse.py    --quick
python archive/experiments_legacy/D4_bridge.py           --quick
python archive/experiments_legacy/D5_tausign_ews.py      --quick
python archive/experiments_legacy/D6_vicsek.py           --quick

# Paper-grade (multi-hour CPU, no GPU required):
bash GeomHerd/experiments/e1/run_all.sh
```

Every runner accepts `--out-dir`, `--n-seeds`, and `--quick`. By default they write
to `archive/results/D_series_legacy/D{1..6}/` with a stable JSON+npz schema; legacy figure drivers
under `archive/figures_legacy/figures/` expect this schema and will refuse to run if a key is missing.

**Active paper figures:** use `GeomHerd/paper_assets/figures/*.py` → `paper/figures/*.png` (see repo README / sprint docs).

---

## 6. Reproducing the headline numbers


| Headline                       | Runner                | Where in output                                                  |
| ------------------------------ | --------------------- | ---------------------------------------------------------------- |
| Abs. Cohen's d > 2 (D2)        | `D2_curvature_regime.py` | `archive/results/D_series_legacy/D2/effect_sizes.json`                                         |
| intra=+0.29, bridge=−0.88 (D2) | same                  | `["intra_cluster_mean"]`, `["bridge_mean"]`                      |
| K_2 = 8 (D3)                   | `D3_veff_collapse.py` | `archive/results/D_series_legacy/D3/collapse_stats.json["bic"]["K2_star"]`               |
| Lead ∈ [8, 24] (D5)            | `D5_tausign_ews.py`   | `archive/results/D_series_legacy/D5/cluster_bootstrap.json["median_lead"]` × snap_every  |
| AUROC > 0.85 (D5)              | same                  | `archive/results/D_series_legacy/D5/auroc_summary.json["horizon_16"]["auroc"]`           |
| ℓ ≈ −20 (D4)                   | `D4_bridge.py`        | `archive/results/D_series_legacy/D4/bridge_fit.json["cross_correlation"]["lag_at_peak"]` |


---

## 7. Compute and reproducibility envelope

- **Default target**: laptop CPU, ≤4 cores, ≤16 GB RAM. No GPU required.
- **Quick mode**: every runner finishes in <60 s.
- **Paper-grade mode**: D5 with `n_seeds=50, T=1500` is the longest
individual run (~2 h on 4 cores). All other runners are <30 min.
- **Determinism**: every runner threads a master seed through ABM seeds,
bootstrap RNGs, and IAAFT surrogate generation. `--n-seeds` and
`--quick` are the only knobs that change reported numbers across runs.
- **Banned**: any `pip install`, network calls, GPU paths, real market
data, or content from `original/.archive/strategy_dropped/` or
`.../trading_dropped/` — these are excluded by paper scope.

---

## 8. Status of subsystems (this commit)


| Subsystem                  | File(s)                                                    | Status                                                                                 |
| -------------------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Six D-experiment runners (legacy) | `archive/experiments_legacy/D{1..6}_*.py`                      | 🟢 archived; `--quick` smoke-tested; `GeomHerd/experiments/e1/run_all.sh` orchestrates      |
| Six figure drivers (legacy D-series) | `archive/figures_legacy/figures/fig{1..6}_*.py`             | 🟢 archived; consume `archive/results/D_series_legacy/D{N}/` artifacts                                      |
| Hydra-style configs        | `GeomHerd/configs/*.yaml` (+ `archive/configs/` for closed runs) | 🟢 base + active headline YAMLs                                                           |
| Unit tests                 | `GeomHerd/tests/test_{abm,curvature,statistics,veff}.py` | 🟢 ~30 tests, run with `pytest GeomHerd/tests/`                                      |
| `run_all.sh` orchestrator  | `GeomHerd/experiments/e1/run_all.sh`                        | 🟢 sequential, `QUICK=1` smoke flag                                                    |
| `requirements.txt`         | `GeomHerd/common/requirements.txt`                                  | 🟢 numpy, scipy, networkx, scikit-learn, matplotlib (torch optional)                   |
| End-to-end smoke run       | n/a                                                        | 🟢 verified — `common` imports + tiny O(n) ABM produces curvature, pinch points, V_eff |
| End-to-end paper-grade run | n/a                                                        | 🔴 not run yet; budget ~3-4 h CPU                                                      |
| AFR-3 fast curvature       | `GeomHerd/common/geometry/`                                         | 🟡 deferred to App C (ORC is correct path; AFR-3 is speed-only)                        |
| Real-data calibration (D7) | `original/.archive/data_for_P3/`                           | 🔴 P3 scope, not P1                                                                    |
| LLM agent ABM (D8)         | `original/.archive/llm_agents_for_P2.py`                   | 🔴 P2 scope, not P1                                                                    |


---

## 9. References (codebase ↔ literature)

- Ollivier (2007–2009); Sandhu, Georgiou, Tannenbaum (2016) — ORC theory.
- Chen, Zheng & Tan (PLOS ONE 2013) — asymmetric ABM. Calibrated in
`GeomHerd/common/abm/chen2013.py` to SP500/Nikkei/Shanghai params.
- Cont & Bouchaud (Eur Phys J B 2000) — percolation herding.
- Cividino, Westphal & Sornette (PRR 2023) — O(n) phase transition.
- Vicsek et al. (PRL 1995) — flocking model.
- Cont (2001) — stylized facts of asset returns.
- Chang, Cheng, Khorana (2000) — original CSAD regression.
- Boettiger & Hastings (J. R. Soc. Interface 2012) — ROC for EWS.
- Dakos et al. (PLOS ONE 2012) — Mann-Kendall rolling-window EWS protocol.
- Schreiber & Schmitz (PRL 1996) — IAAFT surrogates.
- Agarwal et al. (NeurIPS 2021, Outstanding Paper) — rliable / IQM.
- Paparrizos et al. (VLDB 2022) — VUS-ROC.
Full BibTeX in `refs.bib` (root of paper repo).
