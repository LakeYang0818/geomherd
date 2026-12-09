# GeomHerd camera-ready: notes

## What is in this folder

| Path | What |
|---|---|
| `main_AAAI.tex` | AAAI-27 camera-ready (main paper only; AAAI does not publish appendices) |
| `main_arxiv.tex` | arXiv extended version: the same main text plus the technical appendix, `[preprint]` option (no AAAI copyright line) |
| `tex_AAAI/*.tex` | Sections shared by both documents; every number is a macro |
| `auto/cr_macros.tex`, `auto/cr_*_table.tex` | Numbers and table bodies written by `scripts/emit_camera_ready.py`; `auto/SOURCES.json` fingerprints the source files |
| `figures/fig1_trace.pdf`, `figures/fig2_money.pdf` | The two figures, drawn at AAAI column width (3.3 in) |
| `refs.bib` | Bibliography of both documents (rebuilt from the submitted bibliography, plus the camera-ready additions) |
| `aaai2027.sty`, `aaai2027.bst` | From AuthorKit27 (style dated 2027/10/21, template version 2027.2) |
| `single_file/` | Flattened one-file versions, written by `make flat` |

The two macros at the top of each wrapper are the only difference in wording:
`\appendixref` ("the appendix of the extended version" / "the appendix") and
`\codeloc` (where the code is released).

## Build

```bash
pdflatex main_AAAI && bibtex main_AAAI && pdflatex main_AAAI && pdflatex main_AAAI
pdflatex main_arxiv && bibtex main_arxiv && pdflatex main_arxiv && pdflatex main_arxiv
```

Needs pdfLaTeX with `newtx` (TeX Live `fonts-extra`). The log must contain no
`FIXME` (every macro has a value) and no undefined references.

## Before uploading

1. AAAI sources: upload `geomherd_aaai27_camera_ready_source.zip` as is. It compiles
   once unarchived (checked).
2. Copyright: the PDF carries AAAI's standard notice. If the authors choose CC BY 4.0,
   change line 2 of `main_AAAI.tex` to `\usepackage[ccby]{aaai2027}` and sign Part D of
   the copyright form as well as Part A.
3. Title: unchanged from the submission. The Scope paragraph of Section 3 defines
   "forward-looking" as earlier in the same generative process.
4. Affiliations are taken from the arXiv source. Lake Yang has no affiliation there; the
   paper lists Imperial College London (from the e-mail address).
5. Code: both versions link to https://github.com/LakeYang0818/geom-herd-traders, which
   must be public before the camera-ready deadline.
6. arXiv: replace the current version with `geomherd_arxiv_extended.zip` (source, `.bbl`,
   figures). The AAAI paper links to arxiv.org/abs/2605.11645 as its extended version.
7. OpenReview: update the abstract and TL;DR (they still show 361 runs, 80 steps).
8. Acknowledgments (end of `tex_AAAI/conclusion.tex`): thanks the reviewers only. Add any
   grant numbers or funder statements the authors' institutions require (AAAI asks for at
   most three sentences, placed directly before the references).
9. References: all 49 entries in `refs.bib` were checked against Crossref, arXiv, JMLR,
   PMLR, the NeurIPS proceedings and RePEc (titles, authors, venues, volumes, pages).

## Rebuttal promises and where they are kept

| Promise (reviewer) | Where |
|---|---|
| Paired result n = 108, 30 steps, [20, 40], p = 1.7e-4; filter stated; comparator named (all, AC) | Abstract; Result 2; Fig. 2b |
| 0.921 as regime separation; 213-step lead out of the abstract (WWLi, dqwM, 66kF, AC) | Abstract, Result 1; App. H explains why the reproducible rerun reads 0.927 |
| Per-timestep / event-level evaluation (WWLi) | Pre-event AUROC: abstract, Table 2, Fig. 2a |
| Recall and lead at a common false-alarm rate, for our alarm and each baseline; density only / curvature only / both (DXcb, dqwM, WWLi, AC) | Result 1; App. C matched-budget table (recall at three budgets and lead at 0.10 for every detector, plus density + curvature) |
| Density-residualised AUROC, incl. kappa-plus, per snapshot (5bwT, dqwM, 66kF, AC) | Result 3; App. E |
| Timing vs density and vs alignment at a lower threshold (dqwM) | Table 3 |
| Metric alternatives 1 - w, -log w, shortest path (5bwT, DXcb, 66kF, AC) | Table 3; Result 3 |
| Chance-adjusted agreement control (AI review, AC) | Table 3; Result 3; App. E |
| Signed edge statistic; no community/bridge reading; Ollivier, Forman, Nguyen et al. cited (all) | Section 2.2; Related Work |
| Prop. 1 as an empirical association; gamma_3 over all 400 runs (WWLi, dqwM, AI) | Section 2.4; Result 4; App. E |
| tau_sing, V_eff, contagion channel, "pre-registered", LLM deployment claims removed (WWLi, AC) | Throughout; App. H |
| Price-graph baselines relabelled; Forman stated (dqwM, WWLi) | Section 3.1; App. C |
| Lap-CSAD, 4-asset price graph (dqwM, AC) | Table 2; Limitations; App. E (16-asset check on the second design) |
| beta-minus 489/453 labelled; Kendall parameters; Shewhart delays; F1/AUPRC; calibration grid (WWLi) | App. C, App. E |
| w0 = 0.25, 90% overlap, empty-edge conventions; Fig. 1 shows the CUSUM (AI, WWLi) | Section 2.1; Fig. 1 |
| Deployment settings (5bwT) | Introduction |
| Split by coupling (66kF) | Result 2; App. D |
| Vicsek protocol reconciled with the code (WWLi) | App. G (claim withdrawn) |
| Configs, seeds, hashes, README in the code release (WWLi, AC) | GitHub repository linked from both versions |
| Related work: LPPLS, critical slowing down in finance, cross-market CSAD, VPIN, agent-based herding models (WWLi; not promised, added) | Related Work |

## Not done (not promised)

LLM-agent experiments; a many-asset price graph (stated as a limitation); LPPLS or
VPIN as detectors (cited, not run); a rigorous CSAD derivation; a Vicsek rerun.
