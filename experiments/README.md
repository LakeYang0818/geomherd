# Experiments

Eight canonical experiments + one supporting data-prep script + one orchestrator.

## Quick map


| File                                | Goal                                                               | API needed                              | Time                    | Outputs                     |
| ----------------------------------- | ------------------------------------------------------------------ | --------------------------------------- | ----------------------- | --------------------------- |
| `01_abm_validation.py`              | Reproduce Chen 2013 / Cividino 2023 / Cont-Bouchaud stylized facts | none                                    | ~3 min                  | 4 figures                   |
| `02_csad_curvature_bridge.py`       | Validate `CSAD ≈ σ_ε √(1 − κ̄_OR)` + augmented regression          | none                                    | ~4 min                  | 1 figure + regression table |
| `03_agent_saturation_sweep.py`      | Sweep `s = κ/κ_c`; geometric features at each s                    | none                                    | ~5 min                  | 1 figure + CSV              |
| `04_real_saturation_calibration.py` | Calibrate framework on real BTC/ETH/SOL via Coinglass              | Coinglass + (optional) Nansen           | ~10 min first time      | parquet + JSON              |
| `05_ews_liquidation_auc.py`         | EWS fragility AUC vs. real liquidations                            | depends on 04                           | ~1 min                  | CSV + figure                |
| `06_llm_sweep.py`                   | LLM-agent BCF, fit `F(K)`, find K*                                 | AWS Bedrock (or `--llm-mock`)           | mock 1 min, real 30 min | CSV + JSON                  |
| `07_transformer_forecasting.py`     | Curvature-conditioned Transformer forecasting                      | none (depends on `build_abm_corpus.py`) | CPU 30 min, GPU 3 min   | training log + JSON         |
| `08_strategy_comparison.py`         | Curvature-blind vs. curvature-aware backtest                       | depends on 04, 07                       | ~5 min                  | CSV + figure                |
| `build_abm_corpus.py`               | Generate training corpus for experiment 07                         | none                                    | ~2 min                  | `data/abm_corpus.npz`       |
| `run_paper_pipeline.py`             | Run all eight in dependency order                                  | mixed                                   | ~45 min CPU             | full results/ folder        |


## Running

```bash
# Single experiment
python experiments/01_abm_validation.py

# Everything that needs no external API
python experiments/run_paper_pipeline.py --offline

# Everything
python experiments/run_paper_pipeline.py

# Pick specific steps
python experiments/run_paper_pipeline.py --only 01,02,03

# LLM sweep with the mock backend (no AWS)
python experiments/run_paper_pipeline.py --only 06 --llm-mock
```



