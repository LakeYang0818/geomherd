#!/usr/bin/env python3
"""Regenerate golden/math_formulation_work_todos.pdf (requires fpdf2: pip install fpdf2)."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_PDF = HERE / "math_formulation_work_todos.pdf"


def main() -> None:
    try:
        from fpdf import FPDF
    except ImportError as e:
        raise SystemExit(
            "Install fpdf2: pip install fpdf2\n"
            "Or compile math_formulation_work_todos.tex with pdflatex."
        ) from e

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_left_margin(15)
    pdf.set_right_margin(15)
    pdf.add_page()
    w = getattr(pdf, "epw", pdf.w - 30)
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(w, 8, "GeomHerd - Mathematical formulation work", align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(w, 6, "Standalone checklist (no external references required)", align="C")
    pdf.ln(4)

    blocks: list[tuple[str, str, list[str] | None]] = [
        (
            "Abstract",
            "Open mathematical tasks: a rigorous bridge between CSAD-type cross-sectional "
            "herding measures and mean Ollivier-Ricci curvature kappa_bar_OR on an agent "
            "interaction graph, plus definitional checks. Empirical regressions and compute "
            "pipelines are out of scope.",
            None,
        ),
        (
            "1. Purpose",
            "Deliver precise statements and proofs so reviewers see a formal link between "
            "classical finance dispersion estimands and discrete curvature on the agent graph.",
            None,
        ),
        (
            "2. Priority A - Proposition 1 (CSAD / kappa_bar_OR bridge)",
            "Goal: replace informal mean-field arguments with a precise proposition and a "
            "complete proof.",
            [
                "Dynamics: stochastic model for N agents, graph G_t = (V, E_t, w_t), asymptotic regime.",
                "Returns / impact: assumptions (e.g. linear price impact) linking states to returns.",
                "CSAD: exact definition aligned with Chiang-Zheng CSAD.",
                "Curvature: Ollivier-Ricci from lazy random-walk kernels; laziness alpha, d_t, W1; "
                "aggregate kappa_bar_OR(t).",
                "Leading-order bridge: CSAD_t = sigma * xi * sqrt(2/pi) * (1 - kappa_bar_OR(t))^0.5 "
                "+ remainder R_N(t), with explicit hypotheses and rate (e.g. O(N^-1/2)).",
                "Augmented regression: how coefficient gamma_3 on kappa_bar_OR relates to theory; "
                "identification caveats.",
            ],
        ),
        (
            "Expected outputs (Priority A)",
            None,
            [
                "Numbered Proposition or Theorem with all assumptions.",
                "Full appendix-ready proof (not a sketch).",
                "Remarks on failure modes (mean-field, nonlinear impact).",
            ],
        ),
        (
            "3. Priority B - Discrete curvature definitions",
            "Match implementation to standard discrete Ollivier-Ricci: lazy-walk normalization; "
            "whether alpha affects magnitude vs sign; conventions for d_t, E_t, weak connectivity.",
            ["Expected output: short lemma or remark, appendix-ready."],
        ),
        (
            "4. Priority C - V_eff (optional)",
            "If forecasting claims need V_eff: precise definition; minimal PSD / invertibility "
            "assumptions; separate what is needed for Proposition 1 vs forecasting only.",
            None,
        ),
        (
            "5. Out of scope",
            "Empirical t-stats, bootstrap details, sprint outputs - statistics and compute, not "
            "this theory brief.",
            None,
        ),
        (
            "6. Target outcome for the paper",
            "Reviewers get: (i) rigorous CSAD-kappa_bar_OR bridge under stated assumptions; "
            "(ii) clear scope for asymptotics; (iii) clean separation of theorem vs empirical "
            "regression anchor.",
            None,
        ),
    ]

    for title, body, bullets in blocks:
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(w, 6, title)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 10)
        if body:
            pdf.multi_cell(w, 5, body)
            pdf.ln(2)
        if bullets:
            for b in bullets:
                pdf.set_x(pdf.l_margin + 5)
                pdf.multi_cell(w - 5, 5, "- " + b)
            pdf.ln(2)
        pdf.ln(2)

    pdf.output(str(OUT_PDF))
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
