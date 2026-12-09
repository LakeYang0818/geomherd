# Pre-registration rb2

`prereg/rb2.json` and `prereg/rb2_design.json` are the source of truth. Both are
editable until `python scripts/rebuild_rb2.py --lock` is run on a clean, committed
tree; the lock hashes both, and the run checks the hashes before every stage.

## The question

rb1 showed that on a mean-field population curvature is a function of the action
histogram, which the corrected logic (docs/LOGIC_AUDIT.md) predicts. rb2 asks the
question that decides the geometry claim: on a population that imitates specific
others across a network with communities, does curvature carry information the
action histogram does not, and does it help forecast herding crossing between
communities?

## Design (chosen before this file was written, and how)

96 agents in four communities of 24, imitation rate 0.03 (full copy), proposal
scale 0.2, p_in 0.5, p_out 0.005, kappa ratio 0.6, private information of strength
3.0 into community 0 at step 300. Every run is seeded, so the label (herding
reaches a second community, alignment above 0.7) varies with the outcome rather
than with whether the run was seeded.

Selected by `scripts/design_scan.py`: 192 designs on 8 seeds, where one design
qualified and then failed to confirm on fresh seeds; an 8-design local refinement on
12 new seeds; this design confirmed on 32 further fresh seeds (recovery 0.70,
seeded community first 0.81, spread 0.41, delay 441 steps, runway 1.00). The
locked run re-confirms it on seeds never used (offset 20000).

Pipeline: window 100, snapshot every 20 steps, w0 0.25, CUSUM baseline 160 steps,
metric-consistent hop curvature on, 160 trajectories.

## Hypotheses

| ID | Question | Predicted |
|---|---|---|
| P0 | The design re-confirms on fresh seeds (recovery ≥ 0.70, spread 0.25–0.75, runway ≥ 0.70) | holds |
| P1 | Curvature is a function of the histogram in mean field (R² ≥ 0.98) but not with communities (gap ≥ 0.03) | holds |
| P2 | Curvature's residual tracks how unevenly the communities have aligned (\|ρ\| ≥ 0.20) | holds |
| P3 | Negative edges are over-represented between communities (ratio ≥ 1.10) | holds |
| P4 | Before the spread event, at least one curvature channel adds to the action histogram (WO-8e rule) | holds |
| P5 | The geometry family beats the action family as an alarm at held-out matched FAR (≥ 3 of 4 budgets) | holds |
| P6 | Curvature beats the privileged community oracle | fails |
| P7 | The action layer beats the price graph on the contagion target | holds |

If P0 fails, nothing else is interpreted. P1 and P4 together decide the paper:
both hold, the geometry claim is positive on structured populations; either
fails, rb1's negative extends to them.

## Procedure

```
python scripts/rebuild_rb2.py --lock
git add prereg/rb2.lock && git commit -m "lock rb2 pre-registration"
python scripts/rebuild_rb2.py --dry-run
python scripts/rebuild_rb2.py --workers 8
```
