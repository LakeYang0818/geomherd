#!/usr/bin/env bash
# Build the GeomHerd AAAI-2027 papers.
#
#   ./build.sh              compile the multi-file sources -> main.pdf, supplement.pdf
#   ./build.sh submission   flatten to single-file .tex (AAAI upload rule) + compile
#   ./build.sh clean        remove build artifacts
#
# Requires a TeX Live / MiKTeX with the AAAI-required newtx fonts (a full
# install has them). No shell-escape, no extra packages.
set -euo pipefail
cd "$(dirname "$0")"

_latex() {  # $1 = basename (no .tex), run in the current directory
  pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null
  bibtex "$1" >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null
  echo "  -> $1.pdf ($(pdfinfo "$1.pdf" 2>/dev/null | awk '/Pages/{print $2}') pages)"
}

case "${1:-build}" in
  build)
    echo "compiling multi-file sources..."
    _latex main
    _latex supplement
    ;;
  submission)
    echo "flattening to single-file submission sources (AAAI requires one .tex)..."
    rm -rf submission && mkdir -p submission/main submission/supplement
    python3 scripts/flatten.py main_AAAI.tex       submission/main/geomherd_main.tex
    python3 scripts/flatten.py supplement_AAAI.tex  submission/supplement/geomherd_supplement.tex
    # main uses 4 figures; supplement uses 2. Copy only what each needs.
    cp refs.bib aaai2027.sty aaai2027.bst submission/main/
    cp refs.bib aaai2027.sty aaai2027.bst submission/supplement/
    mkdir -p submission/main/figures submission/supplement/figures
    cp figures/fig5_pedagogical.png figures/fig_money.png \
       figures/fig2_veff_xcorr.png figures/fig6_vicsek.png submission/main/figures/
    cp figures/fig8_ricci_flow_snapshots.png figures/fig9_money_trace.png \
       submission/supplement/figures/
    ( cd submission/main       && _latex geomherd_main )
    ( cd submission/supplement && _latex geomherd_supplement )
    echo "submission/ ready: one self-contained .tex per document, only its figures."
    ;;
  clean)
    rm -f ./*.aux ./*.bbl ./*.blg ./*.log ./*.out main.pdf supplement.pdf
    rm -rf submission
    echo "cleaned."
    ;;
  *) echo "usage: ./build.sh [build|submission|clean]" >&2; exit 2 ;;
esac
