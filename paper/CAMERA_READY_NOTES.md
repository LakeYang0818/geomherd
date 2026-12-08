# Camera-ready notes

## Before submitting

1. Run `make cr-runs` where the geometry cache lives, then `make paper-assets`.
   Until then 11 macros print a bold FIXME (Table 3 rows for 1 - w, -log w,
   chance-adjusted edges; lead at matched FAR in Result 1 and Appendix C).
2. Add `refs_camera_ready_additions.bib` (Forman2003, Nguyen2023ORC) to `refs.bib`;
   Ollivier2009 is already there and is now cited in the main text.
3. Fill the author block in `main_AAAI.tex` and `supplementary_main.tex`.
4. Copy `aaai2027.sty` / `aaai2027.bst` from the author kit; build main and supplement.
5. Update the OpenReview title, abstract and TL;DR (they still show 361 runs / 80 steps).
6. Title change ("forward-looking" dropped, as promised to DXcb): check whether AAAI
   needs it confirmed with the camera-ready submission.
7. Write the results of step 1 into the two sentences that interpret them
   (Result 3 "Metric and chance"; Result 1 lead at matched FAR) if they change the reading.

## Rebuttal promises and where they are kept

| Promise (reviewer) | Where |
|---|---|
| Paired result n = 108, 30 steps, [20, 40], p = 1.7e-4; filter stated; comparator named (all, AC) | Abstract; Result 2; Fig. 2(b) |
| 0.921 as regime separation; 213-step lead out of abstract (WWLi, dqwM, 66kF, AC) | Abstract; Result 1 (headline is now 0.927 from the reproducible run; see Appendix H) |
| Per-timestep evaluation (WWLi) | Pre-event AUROC: abstract, Table 2, Fig. 2(a) |
| Matched-FAR comparison incl. density-only / curvature-only / both (DXcb, dqwM, WWLi, AC) | Table 2 column, Appendix C table; lead at matched FAR via local run |
| Density-residualised AUROC (5bwT, dqwM, 66kF, AC) | Result 3; Appendix E (trajectory level + per-snapshot test) |
| Timing vs density and lower-threshold alignment (dqwM) | Table 3 (vs density, vs order-parameter CUSUM) |
| Metric alternatives 1 - w, -log w, shortest path (5bwT, DXcb, 66kF, AC) | Table 3 (hop done; two via local run) |
| Chance-adjusted agreement control (AI, AC) | Table 3 via local run; Section 2.1 |
| Signed edge statistic, no community/bridge reading, engage Nguyen et al. (all) | Section 2.2; Related Work |
| Prop. 1 as empirical association; gamma_3 over all 400 runs (WWLi, dqwM, AI) | Section 2.4; Result 4; Appendix E |
| tau_sing, V_eff, contagion channel, "pre-registered", LLM deployment removed (WWLi, AC) | Throughout; Appendix H |
| Sandhu baseline relabelled / Forman stated (dqwM, WWLi) | Section 3.1; Appendix C table |
| Lap-CSAD, CSAD 0 steps, 4-asset price graph (dqwM) | Table 2; Limitations |
| beta-minus 489/453 labelled | Superseded: beta-minus is reported as a sparsity statistic (Result 3, Appendix E) |
| w0 = 0.25, 90% overlap, Fig. 1 shows the CUSUM, empty-edge conventions (AI, WWLi) | Section 2.1; Fig. 1 |
| Deployment settings (5bwT) | Introduction, "Our approach" |
| Split by coupling (66kF) | Result 2; Appendix D |
| Shewhart delays, calibration grid, F1/AUPRC (WWLi) | Section 2.3; Appendix C |
| Vicsek protocol reconciled with code (WWLi) | Appendix G (claim withdrawn) |
| Configs, seeds, hashes, README in the code release (WWLi, AC) | Code release |

## Not done on purpose (not promised)

LLM-agent experiments; a many-asset price graph (limitation only); LPPLS / VPIN
comparisons; a rigorous CSAD derivation; a Vicsek rerun.
