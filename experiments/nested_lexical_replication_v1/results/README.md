# Nested lexical supervision improved standalone Transformer accuracy on all four replication folds

**Aligned targets produced 101 more correct decisions than ordinary training and 139 more than the rotated control.** The aligned student was ahead in every one of the eight fold–start comparisons against both controls. It passed all four conditions in the [locked replication design](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5434751dbc3ecc568a87c6356d404b96e2be99ce). The improvement over ordinary training cleared the required count by only **three decisions**. The effect replicated within this training corpus; the minimum effect size is not established with statistical confidence.

**These are standalone Transformer results on omitted training roots, not independent benchmark accuracy.** The [pilot](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5ab90ad67a707bc23f84482186c55eadfc0fcf1d) is excluded from the outcome. There was no ensemble, lexical classifier, pretrained neural teacher or reranker at prediction time. We retained the pretrained WordPiece vocabulary, random student initialization and training-only supervision from freshly fitted linear classifiers. No historical internal split, official development set or SST, IMDb or Yelp test data were used. No nomination, release or deployment change.

## Standalone accuracy and log loss

Each of the 4,872 distinct training sentences was omitted from the folds that predicted it. Each policy was evaluated at two fixed starts (601 and 607). The denominator of 9,744 counts **paired decisions**, not independent sentences. Each model was scored once on its own query fold.

| Training policy | 601 correct / 4,872 | 607 correct / 4,872 | Total / 9,744 | Accuracy | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Aligned lexical targets | 4,009 | 4,045 | 8,054 | 82.656% | 0.39484 |
| Rotated lexical targets | 3,941 | 3,974 | 7,915 | 81.229% | 0.43719 |
| Ordinary training | 3,952 | 4,001 | 7,953 | 81.619% | 0.49173 |

| Left minus right | Correct only on left / right | Δ accuracy | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Aligned − rotated (primary)** | 426 / 287 | +1.427 pp | [+0.842, +2.011] | −0.04235 |
| Aligned − ordinary | 384 / 283 | +1.037 pp | [+0.482, +1.580] | −0.09689 |
| Rotated − ordinary | 303 / 341 | −0.390 pp | [−0.903, +0.133] | −0.05454 |

The primary comparison asks whether assigning each row its own lexical probability mattered beyond assigning a different row's probability from the same stratum. The ordinary comparison measures the gain relative to the unmodified recipe. The rotated condition reduced log loss but did not improve accuracy over ordinary training. Some of the loss reduction could reflect the changed target distribution rather than alignment alone. The rotated control is not a competing deployment candidate.

### Every fold, no pilot outcomes

| Outer fold | Roots | Aligned 601 / 607 | Rotated 601 / 607 | Ordinary 601 / 607 | Aligned − rotated | Aligned − ordinary |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,244 | 1,005 / 1,019 | 993 / 1,001 | 997 / 1,016 | +1.206 pp | +0.442 pp |
| 2 | 1,205 | 996 / 999 | 975 / 982 | 994 / 979 | +1.577 pp | +0.913 pp |
| 3 | 1,209 | 986 / 1,002 | 963 / 973 | 964 / 989 | +2.151 pp | +1.447 pp |
| 4 | 1,214 | 1,022 / 1,025 | 1,010 / 1,018 | 997 / 1,017 | +0.783 pp | +1.359 pp |

The comparison with ordinary training was smaller than the pilot's +1.87 points. Against ordinary training, 48 sentences switched from wrong to correct on both starts and 26 went the other way on both; 24 had opposing changes. Against rotation the equivalent counts were 61, 32 and 22. These come from [anonymous joint change patterns](evidence/audit.json), not per-example data. The study does not imply the same sentences always improve or that another architecture will benefit equally.

### Prespecified replication decision

| Requirement | Observed | Decision |
|---|---|---|
| More correct at both pooled starts against each control | +68 and +71 vs rotated; +57 and +44 vs ordinary | Pass |
| At least +1.00 pp against each control (98 net decisions) | +139 and +101 | Pass |
| Pooled log loss no worse than either control | Lower than both | Pass |
| Positive in at least three folds against each control | Four of four for both | Pass |

The +1.00 pp criterion concerns the observed pooled change. Both descriptive intervals include improvements below one point. In particular, a gain of 101 rather than 98 is not strong evidence that the underlying improvement necessarily exceeds one point. The next question is whether the intervention generalizes beyond these compact, repeatedly studied training folds. This result alone cannot support a 90% claim.

## What was controlled

1. **Fresh outer fits.** Folds 1–4 were used, with 1,175 fold-0 pilot roots excluded from evaluation, not from all training rosters. The pilot was not pooled into the result. The [earlier matched-block rosters](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) retained 2, 2, 1 and 1 qualifying phrase incidences. We removed those six before learning, checked each [fully purged PR53 membership](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be), then trained fresh ordinary controls on the same slots. There was no historical control inference or reuse of old decisions.
2. **Inner teachers.** The [pilot design](https://github.com/maxxie114/sentiment-transformer-experiment/commit/59f6bdc906c650b332a5fa29e8d3146dc1ef3ef9) and [ordered-bigram solver](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) were unchanged. Each of the four distinct fit rosters was divided into five new inner folds by connected components of qualifying complete token containment (at least four WordPieces) and equal token multisets. A linear classifier for a given component was fitted entirely on the other inner folds, including its vocabulary and class statistics. An independent span search and graph algorithm checked the partitions. There were 20 inner fits and 227,770 target assignments across the four rosters, not 227,770 independent examples. Both solvers agreed on every hard sign, maximum margin gap below 2.39 × 10⁻⁶.
3. **Target assignment.** For training label `y` and omitted-component lexical probability `p`, the aligned positive target was `0.65 × (0.965 y + 0.0175) + 0.35 × p`. Rotation retained the probability multiset within each inner fold, true training label, root/phrase role and exact length. It reassigned confidence to different examples, without crossing inner folds. A total of 227,345 assignments changed probability by more than 10⁻⁵. Mean absolute change by outer fold ranged from 0.239 to 0.244. The ordinary arm used the original 0.035 label smoothing only. All 20 target sets were sealed before student training. No query label was used to fit a model that predicted that query.
4. **Matched optimization.** The same two pristine starts, model architecture (two blocks, 64-wide, 1,062,786 parameters), four passes, batch schedule and optimizer settings were used. The three policies matched in true labels, example order, lengths, masks, learning rates and dropout streams at every update of each fold–start triplet. Each supervision stream was committed separately. Only the training target changed. At inference each method used the identical plain student class.
5. **Uncertainty.** Twenty thousand paired root resamples with replacement were stratified by outer fold, preserving fold sizes and all starts and policies together (NumPy default RNG 20270110). Paired percentiles were independently checked by a second implementation of the seeded draws. Numerical convolution of the empirical joint changes also reproduced the limits to within one net decision. Use the prespecified seeded limits. These conditional intervals omit retraining variation, overlapping fit datasets, related reviews, repeated method development and selection on the same corpus. The span rule is not proof of tree, author, film or source disjointness. This is not a new rights-cleared human evaluation.

## Execution and integrity

One two-thread CPU training worker completed all 24 fresh arms without a restart. All 28,536 optimizer updates and 72 closed reservations checked. Charged training time was 1,288.39 seconds, including setup; summed training segments 1,278.59 wall seconds / 2,521.41 CPU seconds. Maximum arm charge was 65.07 seconds out of 180. Peak reported student-training RSS was 819.63 MiB. The 20 inner classifier fits took 101.98 summed wall seconds separately. Preparation, verification, archival and scoring were separate. Midpoints are trace records, not restorable states. Each terminal state includes model, optimizer, RNG and history. All 24 states (310,274,112 bytes) were verified before any score and then individually verified against their private recovery copies. The private recovery index matched 349 original members. No states or private storage pointers appear here.

All 24 models were jointly frozen before query prediction. The audit independently checked every one of 29,232 new hard decisions, log losses (maximum float64 discrepancy below 1.12 × 10⁻¹⁶), three contrasts, 20,000 paired draws and the pass/fail criteria. No changes to seed201, v0.5 or the ≥90% independent release requirement.

[Pre-fit ZIP](https://pub.hyperagent.com/api/published/pbf01MAW2M3SN_0PK1A3ADK6YQ4S49/sst-nested-replication-prefit-v1.zip) · [Protocol](protocol.json) · [Target commitments](evidence/targets.json) · [Execution ledger](evidence/execution.json) · [Freeze](evidence/freeze.json) · [Complete results](evidence/report.json) · [Audit](evidence/audit.json) · [Tests](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_replication.py
python -B -m unittest -v test_replication
# Optional explicit comparisons with original extracted files:
python -B verify_replication.py --protocol /path/to/PR66/protocol.json \
  --pilot /path/to/PR64/protocol.json --student /path/to/PR54/protocol.json \
  --sparse /path/to/PR53/aggregate.json --lexical /path/to/PR63/prefit/protocol.json
```

The standard-library verifier and 29 tests check public commitments, pooled and fold-level accounting, distributions and the decision. Without private training records they cannot regenerate predictions or reconstruct the original row-ordered resamples. `verify_rep_lock.py` and `protocol.json` are verbatim PR66 copies. The `token_commitment` fields in that protocol are hashes of ordered training token sequences, not credentials. No scanner exception is requested. Suggested additive location: `experiments/nested_lexical_replication_v1/results/`.
