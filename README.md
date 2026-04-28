# GeomHerd — Manuscript repository

Compact two-column manuscript (REVTeX 4-1 / AIP) plus companion docs.

## Files

| File              | Purpose                                                   |
|-------------------|-----------------------------------------------------------|
| `main.tex`        | Manuscript source. REVTeX 4-1, `aip,reprint` two-column.  |
| `refs.bib`        | Bibliography (36 entries).                                |
| `figures/`        | Placeholder PNGs (replace with the rendered plots).       |
| `TASKS.md`        | Task plan — paper writing, modelling, experiments.        |
| `DOCS_EN.md`      | Research framing notes, English.                          |
| `DOCS_ZH.md`      | Research framing notes, Chinese.                          |
| `README.md`       | This file.                                                |

## Compile

### Overleaf (recommended)

1. Upload the entire folder as a new project.
2. Set the main document to `main.tex`.
3. Set the compiler to **pdfLaTeX**.
4. Compile.

REVTeX 4-1, `aip4-1.rtx`, and `aipnum4-1.bst` are present in Overleaf's
default TeX Live distribution; no external `.sty` upload is required.

### Local (any TeX Live with `texlive-publishers`)

```bash
pdflatex main.tex
bibtex   main
pdflatex main.tex
pdflatex main.tex
```

## Switching submission modes

The `\documentclass` line at the top of `main.tex` controls layout. The
default is two-column reprint:

```latex
\documentclass[aip,amsmath,amssymb,reprint,floatfix]{revtex4-1}
```

For a single-column preprint (e.g.\ for arXiv) replace `reprint` with
`preprint`:

```latex
\documentclass[aip,amsmath,amssymb,preprint,floatfix]{revtex4-1}
```

## Replacing the figure placeholders

The `figures/` directory currently contains 1-pixel placeholder PNGs so
that local validation compiles cleanly. The actual plots are produced by
the experiments listed in `TASKS.md`:

| Filename                       | Producing experiment | Status                 |
|--------------------------------|----------------------|------------------------|
| `agent_graph_curvature.png`    | E2                   | Done (panels exist)    |
| `curvature_validation.png`     | E2                   | Done                   |
| `csad_curvature_bridge.png`    | E4                   | Done (5 panels)        |
| `veff_collapse.png`            | E3                   | Done                   |
| `pinch_point_evolution.png`    | E6                   | In progress (50-seed)  |
| `chen2013_validation.png`      | E1                   | Done                   |
| `on_critical.png`              | E2 / E3              | Done                   |
| `proof_of_concept.png`         | E7                   | Done (single seed)     |
| `end_to_end_pipeline.png`      | E7 / E8              | In progress (multi-seed) |

## Cross-references between the manuscript and the task plan

`main.tex` mentions `Task M5` once (Section VIII, Discussion), referring
to the open cross-asset replication item in `TASKS.md`. This is the only
explicit pointer; the rest of the consistency is implicit through the
E1–E8 numbering shared between the paper and the plan.

## Style notes

- Two-column AIP layout, numerical superscript citations.
- No em-dash flourishes used as parenthetical asides anywhere in the
  manuscript or docs. Comma, parenthesis, or full stop only.
- No front-loaded numbered contribution list; the contributions appear
  inline as part of the introduction's argument flow.
- Tables 1 and B (notation) consolidate every numeric and symbolic
  claim used in the paper.
- Honest scope statement in Section VIII separates solid claims from
  preliminary ones; preliminary entries in Table 1 marked with `†`.
