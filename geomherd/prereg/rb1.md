# Pre-registration rb1

`prereg/rb1.json` is the source of truth; this page explains it. Both are edited
freely until `python scripts/rebuild_rb1.py --lock` is run on a clean, committed
tree and the lock is committed. After that the JSON is immutable: the rebuild
checks its hash before every stage, and a changed plan needs a new id (rb2).

## What this run is for

The AAAI-27 audit left the project with corrected code (schema rb1) and three
open questions the existing results cannot answer: whether curvature carries
anything beyond the action histogram, whether its lead is more than what the
order parameter itself gets, and whether the agent-versus-price contrast
survives a price graph with more than four nodes. This run answers them once,
under rules fixed now.

Nothing from this run goes into the AAAI response.

## Designs

| | Primary | Submission (before/after only) |
|---|---|---|
| Substrate | CWS, N = 66, 4 assets, horizon 1200 | same |
| κ/κc grid × seeds | {0.6, 0.8, 1.2, 1.8, 2.4} × 80 | same |
| Graph window / stride | 25 / 5 steps | 100 / 10 steps |
| w₀ | 0.25 | 0.25 |
| CUSUM baseline | 30 snapshots = 150 steps | 10 snapshots |
| Second curvature pass | hop metric | none |

The primary design is the runway-adequate one WO-7 pre-registered (median
detection window 66 snapshots, against 3 under the submission design). Change it
only before locking.

## Evaluation rules

* **Held-out operating points.** Even seeds set every threshold; odd seeds are
  scored. The submitted paper estimated false-alarm rates on the runs it scored.
* **Matched false-alarm budgets** 0.05, 0.10, 0.20, 0.25 on runs with no event;
  lead is the censored mean lead in steps, so a detector that never fires pays.
* **Sufficiency** uses WO-8e's survival rule (trajectory-bootstrap interval above
  zero, Holm p < 0.05 across the channel family, fold-level t ≥ 3) with the
  time-matched mask and the snapshot index as a control.
* **Directions** come from `evaluation/orientation.py` only. No AUROC is flipped.

## Hypotheses

| ID | Question | Predicted | If it holds | If it fails |
|---|---|---|---|---|
| H1 | Agent layer beats price graph at held-out matched FAR (≥ 3 of 4 budgets) | holds | C1 as coverage, 4 assets | C1 withdrawn |
| H1b | Same at 16 assets (pre-event AUROC) | none | C1 not a 4-node artefact | C1 reported as a 4-node artefact |
| H2a | Curvature adds to free graph statistics (≥ 3 survivors) | holds | WO-8e residual replicates | WO-8e does not replicate |
| H2b | Curvature adds to the action marginal (≥ 3 survivors) | fails | Geometry carries arrangement; name channels | Curvature is a functional of the action marginal |
| H2c | Curvature adds to both together | fails | as H2b | as H2b |
| H3 | Curvature collapses under the pairing null (gap ≥ 0.10; 200 trajectories balanced across levels) | fails | Depends on who agrees with whom | Reads the marginal over time, not coordination |
| H4 | Curvature beats the order-parameter oracle (≥ 3 of 4 budgets) | fails | Genuine anticipation | "Forward-looking" dropped |
| H5 | d = w is immaterial (Spearman ≥ 0.9, AUROC gap ≤ 0.03) | holds | Restate under hop metric | Claims rest on hop metric only |
| H6 | β₋ falls with density (slope < 0, consistency ≥ 0.9) | holds | Sparsity mechanism replaces contagion story | β₋ undetermined |
| H7 | One-hot cosine matches the headline (gap ≤ 0.02) | holds | Cosine row corrected | Pipeline fault to investigate |
| H8 | Curvature beats density on pre-event AUROC | fails | Curvature is the better alarm | Curvature not offered as a better alarm |

The full readings are in the JSON and are copied verbatim into `verdict.md`.

## What decides the paper

P1, the audit paper, is written whatever happens. H2b, H2c, H3 and H4 decide
whether its geometry section reports a positive residual (any of them holds) or
a negative result explained by mechanism (all fail).

## Not permitted

Listed in the JSON. In short: no edits after locking, no changes to designs,
budgets, families, the split or the survival rule after seeing results, no
dropped channels, no flipped AUROCs, no reruns to move a threshold, and no
number from the July results quoted as an rb1 result.

## Procedure

Configs are generated from the JSON (`scripts/write_configs.py`), so they match
the declared designs by construction. Edit the JSON, not the configs, then
regenerate with `--force` before locking.

```
bash MIGRATE.sh /path/to/old/repo          # data, frozen July results, legacy configs
git add -A && git commit -m "rb1: clean repository"
python scripts/rebuild_rb1.py --lock
git add prereg/rb1.lock && git commit -m "lock rb1 pre-registration"
python scripts/rebuild_rb1.py --dry-run
python scripts/rebuild_rb1.py --workers 8
```
