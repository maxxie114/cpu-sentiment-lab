# Changing the lexical ranking did not improve standalone accuracy on fold 1

**The new ordering repaired 54 decisions and broke 55 relative to the original ratio ordering.** That is one fewer correct decision in 2,488, a change of −0.040 percentage points. The paired interval spans −0.884 to +0.804 points. Mean log loss was slightly lower. Neither outcome establishes an accuracy advantage or equivalence. We are not changing the recipe or the evaluation nominee on this evidence.

This is one previously inspected training fold, not an independent benchmark. The 1,244 omitted training sentences were each evaluated at two starts. All eight endpoints are individual Transformers. The six reference endpoints came from the [previously frozen replication](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b) and were not run again. No student used a lexical model, teacher or ensemble for prediction. No pilot, development, historical internal or official SST, IMDb or Yelp test outcomes entered this comparison.

## The matched intervention

The [prior cache diagnostic](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e224022160b532f5096a3fb0729e37a88970c3c1) showed that both plain and ratio-weighted lexical rules tracked changes in the student. Their **outer-fold** predictions were not used as training targets. Instead, we used the [fixed design and source](https://pub.hyperagent.com/api/published/pbf01MAW4WYXC_R7D9MAP1VWM7MTSW/sst-plain-rank-prefit-v1.zip) to isolate the *ordering* of confidence values.

- **Original ratio order:** each example kept its own probability from the archived ratio-weighted inner classifier that omitted its overlapping component.
- **Plain order:** five new logistic classifiers used the same inner fit rows, vocabulary, binary unigrams and bigrams, normalization, penalty and intercept, but with unit feature scales. Within each stratum the highest plain score received the highest original ratio probability, and so on. The sorted set of probability values stayed identical. This is not a student trained on raw plain-model probabilities.
- **Rotation and ordinary:** the former matches the original probability distribution but rotates the assignments; the latter uses only smoothed training labels.

The study held the 56,718-row training roster, outer exclusion, 18,591 linked inner components, fold-specific shuffles, dropout, masks, labels, optimizer and random starts fixed. The 1,070 strata matched on inner fold, training label, root/phrase role and exact length. Donors and recipients shared the same inner omission. Each was therefore excluded from the classifier supplying the other's score. No outer query answer informed any assignment. These exact rules do not guarantee separation by movie, review, or shorter shared phrases.

**The reassignment was substantial.** Both solvers gave identical probability assignments for all 56,718 slots, including 112 immovable singletons. A second sort verified the exact multiset in every group. The assignment changed 52,951 slots (93.36%) by more than 10⁻⁵, above the 14,180 required. Before mixing with gold labels, the mean absolute change was 0.070101 versus a floor of 0.024043: 29.16% of the original rotation's displacement, above the locked minimum of 10%. These checks admitted the neural comparison; they did not test accuracy.

All three lexical treatments mix 65% smoothed gold and 35% lexical probability. The changed ordering can alter batch-level probability distributions even when the within-stratum multiset is unchanged. No pretrained neural parameters or pretrained neural teacher outputs were used. WordPiece segmentation was inherited. Each randomly initialized student has 1,062,786 parameters and ran four passes, 1,184 updates per start.

## Accuracy and loss

| Training | 601 correct / 1,244 | 607 correct / 1,244 | Total / 2,488 | Accuracy | Log loss |
|---|---:|---:|---:|---:|---:|
| Plain order, new | 1,004 | 1,019 | 2,023 | 81.310% | 0.41276 |
| Ratio order | 1,005 | 1,019 | 2,024 | 81.350% | 0.41426 |
| Rotated | 993 | 1,001 | 1,994 | 80.145% | 0.45741 |
| Ordinary | 997 | 1,016 | 2,013 | 80.908% | 0.51634 |

| Plain order minus | Repairs / regressions | Δ accuracy | Descriptive paired 95% interval (pp) | Δ log loss |
|---|---:|---:|---:|---:|
| **Ratio order (primary)** | 54 / 55 | -0.040 pp | [-0.884, +0.804] | -0.00150 |
| Rotated | 103 / 74 | +1.166 pp | [+0.121, +2.251] | -0.04464 |
| Ordinary | 93 / 83 | +0.402 pp | [-0.683, +1.487] | -0.10358 |

The near tie is **not** the same as learning the same classifier. Relative to the original ratio order, start 601 repaired 27 and lost 28; start 607 repaired 27 and lost 27. One hundred distinct sentences changed on at least one start. Three improved on both starts, four worsened on both and two changed in opposite directions. The 109 changed decisions therefore came from 91 single-start and nine two-start changes. The positive secondary result against rotation does not overturn the primary comparison. This screen cannot tell whether ratio-derived probability *values* can be removed, because they were retained in both treatments.

Uncertainty uses the complete empirical paired-resampling distribution conditional on this fold. For each sentence, sum its two correctness changes (−2 to +2); take 1,244 draws with replacement from that distribution and divide the sum by 2,488. The polynomial power and independent direct convolution gave identical 2.5% and 97.5% inverse-CDF quantiles. These are not bounds on changes for new random starts, different folds, related reviews or future examples. The earlier four-fold result used a different population; do not compare this single-fold 81.310% directly to the pooled 82.656%.

## Execution and review

Both new students completed under one two-thread CPU writer, without restart. All 2,368 step traces matched the corresponding ratio controls; committed midpoint and terminal traces also matched the two other controls per start. All six time reservations closed, totaling 98.659 seconds. The training segments used 97.135 summed wall seconds and 191.371 CPU seconds, peak RSS 623.57 MiB. The five new inner fits took 29.167 wall seconds separately. The unchanged [PR66 runner](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5434751dbc3ecc568a87c6356d404b96e2be99ce) calls its input slot `aligned`; the new run's arm paths, protocol and score records say `plain_rank`. The input hashes and joint freeze distinguish it from the original aligned treatment.

Both complete terminal states were frozen together before any new prediction. The operator independently checked the 2,488 new and 7,464 cached decisions, accuracy, paired switches, losses and all three intervals. Each private terminal state was separately downloaded and verified against the original; the two states total 25,855,152 bytes. The private index matched 91 original members. No public state, per-example outputs, private identifiers or raw data are included. The fixed seed201 independent candidate, v0.5 deployment recommendation and independent ≥90% model-release requirement are unchanged.

[Protocol](protocol.json) · [Assignments](evidence/assignment.json) · [Execution](evidence/execution.json) · [Joint freeze](evidence/freeze.json) · [Results](evidence/report.json) · [Audit](evidence/audit.json) · [Test record](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_rank_results.py
python -B -m unittest -v test_rank_results
# Optional cross-check of six earlier inputs:
python -B verify_rank_results.py --protocol /path/to/plain-rank/prefit/protocol.json \
  --parent /path/to/PR67/results --proposal /path/to/PR68/NEXT.md \
  --baseline /path/to/PR54/protocol.json --nested /path/to/PR64/protocol.json \
  --lexical /path/to/PR63/prefit/protocol.json
```

The public standard-library verifier and 27 tests check aggregate commitments, the displacement rule, paired arithmetic, timings and state links. With public parents it also matches feature dictionaries, earlier controls, inherited trace commitments and original counts. It cannot reconstruct the private per-row reassignment, training run or predictions from these aggregate records. A negative synthetic pre-fit test exposed a missing call to the independent interval check; this was fixed and all 30 pre-fit tests rerun before any actual fit. The included protocol and lock verifier are verbatim pre-fit copies. Suggested location: `experiments/nested_plain_rank_v1/results/`.
