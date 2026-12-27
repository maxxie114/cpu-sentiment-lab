# Nine fresh SST students: editing did not beat clean replay

**Decision: keep the existing recommendation.** Giving the student teacher-rescored, one-token edits instead of clean auxiliary examples did not improve accuracy on any of the three matched seeds. The predeclared mean difference was **−0.268 percentage points**. Gradually reducing teacher influence improved the mean relative to edits alone by **+0.420 pp**, but the direction varied by seed and mean log loss worsened. Both descriptive intervals include zero. This is neither proof of equivalence nor a reason to promote an endpoint.

All nine runs completed their full 5,082 updates. All were frozen before a single scoring pass on the **repeatedly reused, 872-sentence original binary SST development split**. The highest observed endpoint was **706/872 (80.96%)**, not a new high. No original SST, IMDb or Yelp test data were accessed. Seed201 remains the fixed independent-evaluation nominee, v0.5 the deployment recommendation. There is no model release or new independent accuracy claim.

## All endpoints, no selection

Cells give correct predictions out of 872, accuracy and cross-entropy (lower is better). The final row gives arithmetic means across the three initializations, not an ensemble score.

| Initialization | Clean replay | Rescored edit | Edit + annealing |
|---|---:|---:|---:|
| 503 | 695 · 79.70% · 0.6816 | 690 · 79.13% · 0.6811 | 692 · 79.36% · 0.7212 |
| 509 | 694 · 79.59% · 0.6844 | 692 · 79.36% · 0.7302 | 706 · 80.96% · 0.7315 |
| 521 | 690 · 79.13% · 0.7072 | 690 · 79.13% · 0.7111 | 685 · 78.56% · 0.7951 |
| **Mean** | **79.47% · 0.6911** | **79.20% · 0.7075** | **79.63% · 0.7493** |

The earlier [seed201 reference](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/docs/research/SST_RDROP_RESULTS.md#L16) achieved 729/872 (83.60%) and the [pretrained teacher](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/reports/kd/teacher-dev.json) 793/872 (90.94%). These are context, **not matched controls**. The nine fresh students did not start at seed201, inherit its exact training history or use the teacher at inference. The differences cannot isolate pretraining, model size or training duration.

## Paired changes

“Fixed / lost” counts cases the first method got right and the second got wrong, then the converse. A tie in total accuracy need not mean the predictions were identical: the two seed-521 models in the primary comparison exchanged 42 errors in each direction.

| Contrast | 503: pp · fixed / lost | 509: pp · fixed / lost | 521: pp · fixed / lost | Mean pp [descriptive 95%] | Seed SD, pp |
|---|---:|---:|---:|---:|---:|
| **Primary: edit − replay** | −0.573 · 42 / 47 | −0.229 · 46 / 48 | 0.000 · 42 / 42 | **−0.268 [−1.414, +0.879]** | 0.289 |
| **Secondary: anneal − edit** | +0.229 · 41 / 39 | +1.606 · 48 / 34 | −0.573 · 42 / 47 | **+0.420 [−0.765, +1.606]** | 1.102 |

- **Editing:** 130 corrections and 137 regressions across the three pairs. Across 189 distinct sentences, at least one seed changed correctness. The edits altered decisions without a net benefit in these runs.
- **Annealing:** 131 corrections and 120 regressions. Seed 509 contributed a net **+14**, more than the entire three-seed net **+11**. Cross-entropy increased relative to the edit arm on all three seeds. The mean accuracy alone conceals this instability.
- Both contrasts reuse the same 872 rows. One common vector of normalized-sentence group draws was used per bootstrap replicate for both contrasts and all seeds (20,000 draws; NumPy default RNG 20261227). All 872 normalized keys were distinct. Percentile intervals condition on these fixed fits. They do not resample initialization seeds, correct adaptive reuse of dev or establish review-level independence. The seed SD is the sample SD of the three paired effects. No confirmatory significance claim follows.

## What the comparison actually tested

The student is a randomly initialized three-block, width-256 Transformer with a pretrained WordPiece vocabulary and supervision from a frozen, pretrained SST-2 DistilBERT. No teacher weights were loaded into the student. Each seed starts identically across its three conditions. Seven expansion passes use 66,215 labeled rows per pass and 12 additional teacher-only views per batch of up to 96 labeled examples. The clean and edited auxiliary inputs are paired by source and length. **No edited input receives a human label.** Annealing linearly reduces teacher influence only during expansion. All arms finish with the same four gold-only passes on 6,047 eligible roots, with a new optimizer and no intermediate model selection.

This is a narrow editing intervention. The [train-only target audit](https://pub.hyperagent.com/api/published/pbf01MAV720KX_9JGD3GWKJ092HQGB/sst-transfer-gap-audit-v1.zip) found that 8,086/8,534 edits had identical softened class targets to their sources after clipping. The contextual targets could still change. It is plausible that the limited supervision difference or common final phase reduced the effect; this study does not establish that explanation. It does not test unrestricted augmentation or whether stronger teachers in general help. The separate root-confidence experiment asks whether assigning varying confidence to the right sentence matters compared with a distribution-matched rotation; its results are not included here.

## Provenance and checks

Execution remained pinned to [PR27](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7). See the [original pre-fit archive](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) and [evaluator and audit](https://pub.hyperagent.com/api/published/pbf01MAV4J5PG_QEEJF442CDB3ZBH6/sst-fresh-evaluator-source-tests-v1.zip). The training protocol and estimands were fixed before the first update of this study. Prior dev results and cache feasibility were known, and the evaluator was implemented during fitting. This is not blind preregistration, and a digest is not an independent timestamp.

| Evidence | SHA-256 |
|---|---|
| [Protocol](evidence/protocol.json) | `7a4a04d28e2d1c830746a6ce47f48756b3245c5d23faa5309dd8078e2f5d7920` |
| [Nine-way freeze](evidence/freeze.json) | `39ee9553a4c8c1fe9592e0542aa49afd9e9035e53d0799db3d5b7cb4b49eee08` |
| [Results](evidence/report.json) | `504f4ff03b2f62d00c71c86697bb8661284706c36607d15b9f04e42d3116a144` |
| [Inference receipt](evidence/receipt.json) | `40dcdc328d4c9b16bb904276ca50fdb1411b9f065da16e5ca8903bf9f784e7d2` |
| [Independent arithmetic audit](evidence/primary-audit.json) | `21ea6435b0300589ab2c4e66ceb0f239491eda7aabe5bc0d8451ab7b29fa478c` |

The evaluator checked all 225 private checkpoint payload hashes, restored each final state, verified endpoint tensors and paired RNG histories, and checked ordered inputs. The inherited builder read dev rows for exclusion before fitting, but no current-study dev prediction was made before freeze. A separate implementation then verified all 7,848 integer predictions against saved logits and recomputed the per-seed counts, cross-entropy, means, seed SDs and intervals without repeating inference. The largest absolute log-loss discrepancy was below 8.1 × 10⁻⁸. The [audit histograms](evidence/primary-audit.json) show correctness changes in seed order 503/509/521, with `+` = fixed, `-` = lost and `0` = unchanged, without sentence identifiers.

[CPU accounting](evidence/timing.json): 45,738 updates; 9,785.28 summed segment wall seconds, 19,164.88 process CPU seconds and 9,803.83 seconds charged to the arm-specific time limits (about 2 h 43 min). Every arm stayed under 1,500 seconds. Peak cumulative process RSS was 2,096.95 MiB. [Teacher cache](evidence/teacher-cache-summary.json): 465.78 wall seconds. Verification and scoring: 44.63 wall seconds. These are separate execution measurements, not cost or end-to-end elapsed time; archival, validation checks between windows and the independent arithmetic audit add overhead.

## Check this package without model files

Keep this directory intact in a new results location. Do not overwrite the project's root README, the earlier protocol or the original results. From this directory:

```sh
sha256sum -c SHA256SUMS
python verify_results.py
python -m unittest -v test_verify_results
```

The standard-library checker verifies the public file bindings, plan and arm identities, paired RNG metadata, endpoint arithmetic and anonymous change counts. It cannot independently verify private tensor bytes or recover the exact row ordering from the anonymous histograms. No model, optimizer, per-row output, training text or private storage reference is included.
