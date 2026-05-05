# Final-stage gap closure (paper macros + tex patches)

This note mirrors the workflow from the external “final stage” drop: close placeholder gaps using **existing** result files, then rebuild the PDF.

## Commands (from repo root)

```bash
# 1. Refresh auto macros (stylized facts, agent-vs-price lag, β_- AUROC + optional Table 5 patch)
python scripts/fill_paper_macros.py

# 2. Optional: only patch Table 5 if fill_paper_macros did not run the in-place patch
python scripts/patch_precision_recall_table.py

# 3. Figures (if needed)
cd MAGeomHerd/paper_assets && python generate_all_assets.py

# 4. PDF
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Outputs

| Path | Producer |
|------|-----------|
| `paper/auto/stylized_facts_macros.tex` | `fill_paper_macros.py` |
| `paper/auto/agent_vs_price_lag_macros.tex` | `fill_paper_macros.py` |
| `paper/auto/beta_minus_extras.tex` | `fill_paper_macros.py` |
| `paper/auto/precision_recall_lead_table.tex` | Patched in-place when AUROC is computable (`.tex.bak` once) |

`paper/main.tex` must `\input{auto/beta_minus_extras.tex}` when present (with `n/a` fallbacks); that is already wired in the repo.

## Example AUTOGEN snippets

Sanitized examples of script output live under `paper/docs/examples_fill_paper_macros/` for reference only; **do not** `\input` them from `main.tex`.
