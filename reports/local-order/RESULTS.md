# SST local-context, hard-example selection and shared-lineage weight path

Additive research-only supplement based on merged PR #14 (`70796dd…`). Historical results preserved. No original SST test, IMDb test, Yelp test, or new human-labelled test was opened in these runs. No default or production promotion. The original SST development set and historical train-internal roots have been reused repeatedly. All comparisons condition on previously screened starting weights. The 100% goal is not reached, and neither dev nor an authored diagnostic establishes population accuracy.

## Direction in a size-matched local adapter

2,216 verified gold parent/child polarity pairs, 6,047 available train roots, 864 historical train-internal roots, 872 original dev. Same order-aware Transformer backbone, starting confidence checkpoint, replay schedule, pair oversight, and anchor loss. The symmetric adapter loses the sign of the local neighbor contrast, not positional information elsewhere in the model.

| Arm | Seed | Parameter count | SST dev | Dev negation | Dev contrast | Arm fit wall s |
|---|---:|---:|---:|---:|---:|---:|
| replay | 117 | 9,610,754 | 82.80% (722/872) | 134/180 | 104/141 | 120.1 |
| replay | 129 | 9,610,754 | 82.80% (722/872) | 134/180 | 104/141 | 115.3 |
| replay | 143 | 9,610,754 | 82.91% (723/872) | 134/180 | 105/141 | 119.1 |
| signed | 117 | 9,709,122 | 82.57% (720/872) | 134/180 | 106/141 | 132.5 |
| signed | 129 | 9,709,122 | 82.57% (720/872) | 134/180 | 105/141 | 126.4 |
| signed | 143 | 9,709,122 | 82.68% (721/872) | 134/180 | 105/141 | 127.7 |
| symmetric | 117 | 9,709,122 | 83.37% (727/872) | 136/180 | 105/141 | 136.4 |
| symmetric | 129 | 9,709,122 | 83.14% (725/872) | 135/180 | 106/141 | 133.4 |
| symmetric | 143 | 9,709,122 | 82.91% (723/872) | 133/180 | 106/141 | 132.5 |

Mean over seeds: **replay 82.84%**, **signed 82.61%**, **symmetric 83.14%**.
Starting checkpoint SST dev: **82.22%**. Nominee locked before dev: **replay seed 129** (train-internal only).

| Paired contrast | Overall pp [95% interval] | Negation | Contrast |
|---|---:|---:|---:|
| replay_minus_initial | +0.61 pp [-0.15, +1.41] | +1.67 pp [-1.48, +5.00] | -0.47 pp [-2.84, +1.89] |
| signed_minus_initial | +0.38 pp [-0.57, +1.38] | +1.67 pp [-1.85, +5.37] | +0.24 pp [-2.84, +3.55] |
| signed_minus_replay | -0.23 pp [-0.88, +0.42] | +0.00 pp [-2.04, +2.04] | +0.71 pp [-1.42, +2.84] |
| signed_minus_symmetric | -0.54 pp [-1.22, +0.11] | -0.37 pp [-2.22, +1.85] | -0.24 pp [-2.13, +1.42] |
| symmetric_minus_initial | +0.92 pp [-0.19, +2.07] | +2.04 pp [-2.04, +6.11] | +0.47 pp [-2.84, +3.79] |
| symmetric_minus_replay | +0.31 pp [-0.57, +1.19] | +0.37 pp [-2.22, +3.15] | +0.95 pp [-1.42, +3.55] |

These seed-and-normalized-text-group bootstrap intervals are descriptive only. Overlapping dev slices are not exact order-ground-truth classes. Runtime is per arm/checkpointed fitting, not total service latency.

## Authored same-word-multiset scope probe

Unseen synthetic strings, no corpus examples. Frozen incumbent versus pre-dev nominee only. Both labels must be right for pair correctness; orientation is whether the positive member has the higher positive margin. Repeated templates/adjectives limit inference; not independent human annotation and not a nomination input.

| Model | Both labels right | Individual labels right | Orientation right |
|---|---:|---:|---:|
| incumbent | 8/96 | 98/192 | 56/96 |
| nominated | 8/96 | 99/192 | 55/96 |

## Confident teacher, difficult student (separate intervention)

4,241 rows per arm from existing train-only cached movie sentences; 1,030 shared. Exact quotas by polarity, length, teacher confidence bin, negation/contrast flag, and previous confidence exposure. Random selection vs lowest teacher-sign-aligned learner margin. Initial aligned mean margins 3.312 (random) and -0.072 (disagreement); teacher/student hard sign disagreements 586 and 2122. Teacher disagreement can be teacher error.

| Arm | Seed | SST dev | Dev CE | Arm fit wall s |
|---|---:|---:|---:|---:|
| stratified-random | 201 | 83.60% (729/872) | 0.5155 | 131.1 |
| stratified-random | 203 | 83.94% (732/872) | 0.5345 | 132.0 |
| student-disagreement | 201 | 81.08% (707/872) | 0.4329 | 127.1 |
| student-disagreement | 203 | 82.11% (716/872) | 0.4237 | 126.1 |

Matched disagreement minus random: **-2.18 pp [-3.90, -0.57]** over the same dev set. Pre-dev nominee: **stratified-random seed 201**.

## Cost-light shared-lineage weight interpolation

Fixed convex path between the deployed and confidence-selection students, which descend from the same feature-student weights. Not an ensemble. Nomination based on train-internal only; dev reported for endpoints and that nominee (deduplicated).

| Weight on confidence student | SST dev | Dev CE |
|---|---:|---:|
| 0.00 | 81.65% (712/872) | 0.6781 |
| 1.00 | 82.22% (717/872) | 0.6842 |

Frozen nominee alpha: **0.00**.

The initial sampling driver hit NumPy CSV-summary-to-JSON serialization before any optimizer updates. It was restarted after converting the margin-bin counter to a Python integer; verified cached student margins were reused, and no completed arm was repeated. The original lock and failure log are preserved.


Train-only token-collision audit: 0 conflict groups with ordered tokens and 2 with token multisets over 66,215 expanded-train rows. These are empirical training conflicts, not population bounds.
## Natural counterfactual train edits, weak sentence targets

1,707 published paired training documents, 501 one-to-one changed-sentence proposals; 266 groups survive exact provenance, overlap exclusion and the local teacher gate. The human edits label document directions; inferred sentence labels are weak and not a gold test.

| Arm | Seed | SST dev | Negation | Contrast |
|---|---:|---:|---:|---:|
| authentic-pair | 31 | 83.03% | 134/180 | 103/141 |
| authentic-pair | 47 | 83.49% | 137/180 | 103/141 |
| stratum-shuffled | 31 | 83.14% | 134/180 | 103/141 |
| stratum-shuffled | 47 | 83.37% | 135/180 | 105/141 |

Authentic pairing minus shuffled: +0.00 pp [-0.46, +0.46]. Pre-dev nominee: **authentic-pair seed 31**.

## Handoff

See `docs/research/` for exact commands and independent-source audit. Source supplement is additive to existing main; the new bundle kind is supported by the supplemented offline CLI. No data, original held-out rows, raw predictions, optimizer state, or credentials are distributed. No GitHub writes.
