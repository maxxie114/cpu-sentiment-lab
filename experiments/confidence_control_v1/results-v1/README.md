# SST root-confidence study | Better log loss, one more correct prediction

**One extra correct prediction across three runs is not an accuracy breakthrough.** Assigning confidence to its own training sentence rather than rotating it among similar sentences fixed 26 errors and introduced 25. Only one seed gained accuracy. Mean accuracy was **79.82% aligned vs 79.78% rotated**, a **+0.038 percentage-point** difference. The paired descriptive 95% interval spans **−0.497 to +0.573 pp**. This is not an equivalence test.

**The probability outputs changed more consistently.** Alignment lowered log loss relative to rotation at all three seeds (mean **0.7382 vs 0.7886**). It also beat capped teacher targets on log loss at all three seeds. But gold-only replay still had lower log loss than any teacher-supervised root variant at every seed. The largest accuracy observed among the new branches was **701/872 (80.39%)**, tied by two branches. No model was selected, promoted or released.

These are adaptive results on the **repeatedly reused original binary SST development set**, not fresh validation. No original SST, IMDb or Yelp test set was accessed. Keep seed201 for the planned independent evaluation and v0.5 as the deployment recommendation.

## What changed, and what stayed fixed

Each of the three clean-replay models in the [parent experiment](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) contributed its saved state after 4,830 expansion updates. A, B, C and D for one seed share this origin, the same 6,047 genuine training roots per pass, four passes, 252 updates, optimizer settings, batch order and stochastic trace. A is the already scored gold-only endpoint. We used its original prediction cache; **it was neither retrained nor scored again**. B, C and D are new root-only branches. There is no feature loss, edited input or synthetic human label in this phase.

| Condition | Root training objective |
|---|---|
| A · replay | Original smoothed gold cross-entropy only |
| B · capped | Gold plus teacher probabilities with the original ±5 margin cap |
| C · aligned | Gold plus ordered teacher confidence assigned to each original sentence; mean matched to B by stratum |
| D · rotated | As C, but confidences shifted among roots within each stratum; same histogram and same teacher class |

B–D mix 58% smoothed gold CE and 42% temperature-scaled KL (T = 2.5). Strata separate gold class, teacher sign and token-length band. The [target audit](evidence/target-check.json) shows that C and D differed on **all 6,047 rows** after float32 conversion, with a mean absolute probability change of 0.03646. Mean matching was performed in float64. All three seeds use the **same single deterministic rotation**, not three independent randomizations. The comparison does not isolate every possible confidence transformation. B versus A changes both the teacher term and CE weighting.

The three-block, width-256 student lineage started with random weights. It uses a pretrained WordPiece vocabulary and inherits supervision from a pretrained SST-2 DistilBERT. No teacher is used at student inference. This is not a pretraining-free comparison. The root study was designed before the parent scores became available, but the execution lock binds them and the parent results were known before fitting these branches.

## Every final endpoint

Each cell is **correct out of 872 · accuracy · log loss**. Means are across the three seeds, not an ensemble.

| Seed | A · replay | B · capped | C · aligned | D · rotated |
|---|---:|---:|---:|---:|
| 503 | 695 · 79.70% · 0.6816 | 700 · 80.28% · 0.7867 | 701 · 80.39% · 0.7287 | 695 · 79.70% · 0.7672 |
| 509 | 694 · 79.59% · 0.6844 | 695 · 79.70% · 0.7929 | 700 · 80.28% · 0.7342 | 701 · 80.39% · 0.7815 |
| 521 | 690 · 79.13% · 0.7072 | 691 · 79.24% · 0.8082 | 687 · 78.78% · 0.7517 | 691 · 79.24% · 0.8171 |
| **Mean** | **79.47% · 0.6911** | **79.74% · 0.7959** | **79.82% · 0.7382** | **79.78% · 0.7886** |

## Locked paired comparisons

Seed columns show **fixed / newly wrong** when moving from the second condition to the first. Accuracy estimates and sample SDs are in percentage points (pp); negative log-loss change is better. Values come from the [locked report](evidence/branch/report.json), with differences computed before rounding.

| Difference | 503 | 509 | 521 | Mean pp [descriptive 95%] | Seed SD pp | Mean Δ log loss |
|---|---:|---:|---:|---:|---:|---:|
| **C − D, primary** | 8 / 2 | 10 / 11 | 8 / 12 | **+0.038 [−0.497, +0.573]** | 0.588 | −0.05044 |
| C − B | 5 / 4 | 10 / 5 | 9 / 13 | +0.076 [−0.459, +0.612] | 0.517 | −0.05777 |
| B − A | 13 / 8 | 11 / 10 | 18 / 17 | +0.268 [−0.420, +0.956] | 0.265 | +0.10487 |

The primary net changes were **+6, −1 and −4**. Of 872 unique normalized sentences, 822 never changed correctness between C and D. On 49 sentences only one of the three seed pairs changed, and one sentence changed in two pairs. None changed in the same direction at all three seeds. The net difference was 2,088 vs 2,087 correct **seed–sentence observations**, not 2,616 independent sentences.

The locked estimator used 20,000 shared normalized-sentence bootstrap draws (NumPy default RNG 20261228), preserving paired predictions across seeds and contrasts. Every normalized sentence key was unique. These intervals are conditional on these fitted models, this one rotation and the reused split. They do not account for sampling different seeds, repeated adaptive research, review or film clustering. They do not establish independent generalization. All three intervals include zero.

## Additional diagnostics, not selection criteria

The [supplement](evidence/supplement.json) summarizes the recorded inference probabilities with no refitting or threshold optimization. Confidence means the larger of the two **unscaled inference** probabilities. Counts are sums over 3 × 872 seed–sentence observations; Brier is mean squared error of the positive-class probability. These calculations are supplemental, not part of the locked accuracy decision.

| Measure | A · replay | B · capped | C · aligned | D · rotated |
|---|---:|---:|---:|---:|
| Mean confidence | 95.63% | 96.58% | 96.24% | 96.62% |
| Wrong at ≥95% confidence | 366 | 386 | 348 | 382 |
| Binary Brier score | 0.17978 | 0.18282 | 0.17789 | 0.18293 |

All four variants were substantially overconfident on average. C had 34 fewer high-confidence mistakes than D, not 34 more correct predictions. C's Brier score was slightly lower than A's while its log loss was higher. The two scores penalize individual errors differently. The evidence supports a change in probability quality relative to rotation, **not** a general claim that alignment solves calibration or materially improves accuracy.

The public checker also derives the conditional bootstrap distribution from anonymous `+`, `-`, `0` correctness patterns in seed order 503/509/521. A single group contributes an integer from −3 to +3 across seeds. Convolving that empirical law 872 times using double precision and dividing sums by 2,616 gives a deterministic quantile check without row identities. Here both percentile endpoints match the original Monte Carlo result in each of the three comparisons. That agreement is not guaranteed on other data. The locked report, not this supplemental calculation, is authoritative.

## Execution and provenance

The [execution lock](https://pub.hyperagent.com/api/published/pbf01MAVBKVHA_BWRA3E8113YQRVGD/sst-confidence-execution-lock-v1.zip) was verified before fitting. The five reviewed source files were unchanged. [PR34](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6d0a9dccb8ca409b58f645b1b3c36b3c1e73c313) recorded the lock; the study still ran on the [pinned PR27 tree](https://github.com/maxxie114/sentiment-transformer-experiment/tree/8300039993b851443c2954937e7c1fd6b98653f7), not a newer checkout. Integrate this package under a **new results directory**, separate from source, execution-lock-v1 and earlier results. Preserve all previous evidence.

- **Nine new branches**, 2,268 updates total, 36 checkpoint payloads verified. Every trace prefix matched its paired replay origin at steps 63, 126, 189 and 252. All endpoints froze together before scoring. The branch ledgers charged 464.63 summed wall seconds, excluding shared checks. Segment process CPU time totaled 906.14 s. Peak recorded process RSS was 1,902.41 MiB. The scorer used 54.26 wall seconds including prerequisite checks, excluding the separate arithmetic audit.
- The [independent arithmetic implementation](evidence/branch/audit.json) verified **10,464 predictions**: 7,848 new and 2,616 reused. It recomputed integer argmaxes, correctness, log loss, seed differences and paired intervals from stored logits without another model pass. This is an implementation check, not an independent dataset or independent laboratory replication.

| Record | SHA-256 |
|---|---|
| [Protocol](evidence/branch/protocol.json) | `2802244c6a219f0f71c4fe9f9648028b1db56eb43d5084314eec70041d47822b` |
| [Freeze](evidence/branch/freeze.json) | `e0b79f49aa7731fe75afed3360aae9defdfd5b422f0273d01690fc474cf76295` |
| [Report](evidence/branch/report.json) | `85514bf1645ce67b9f30b5a12edebed8f95189a093c6fc07ae97b459171309ce` |
| [Receipt](evidence/branch/receipt.json) | `af50c6a0fc45dd15840c9f5d933ae75f5d8d4b2befe9fd8c307c745844011ed6` |
| [Audit](evidence/branch/audit.json) | `f4802d99f1dff40cbb2e54abbc8ca466b963a6347c363fe3db7e12c7a95cc949` |

### Offline public checks

Run from the extracted directory. The checker and its eight tests require only the Python standard library.

```sh
sha256sum -c SHA256SUMS
python verify_confidence.py
python -m unittest -v test_verify_confidence
```

The public verifier checks parent/branch bindings, all 36 checkpoint record links, matched trace prefixes, per-seed endpoint arithmetic, anonymous changes and discrete quantiles. It checks ranges and means of the supplemental summaries, not private probabilities. The supplementary generator `supplement.py` is included for review; only an operator with the private parent and branch caches, authorized train/dev-only SST directory and pinned PR27 Python environment can invoke it. Its arguments are `--parent`, `--branch`, `--sst`, `--audit-sha` and a fresh `--out`. No weights, per-row predictions, optimizer tensors, texts, training target arrays or private storage IDs are distributed here.
