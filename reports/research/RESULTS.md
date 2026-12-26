# Research cycle 1: full IMDb reviews and SST ordinal transfer

**Official IMDb full-review test:** frozen classical model **91.97%** (22,993/25,000); independently trained random-init neural model **91.76%** (22,941/25,000). These are not SST sentence-Transformer scores.

## Original SST sentence Transformer: development only

Historical starting checkpoint on original SST dev: **81.65%** (712/872). The original SST test was not opened in this cycle. Historic v0.5.0 secondary 82.76% remains unchanged.

| Fixed final arm | Original SST dev | Internal SST | Update wall seconds |
|---|---:|---:|---:|
| binary-replay | 81.42% (710/872) | 92.71% | 147.8 |
| anchored-replay | 80.96% (706/872) | 92.71% | 151.3 |
| ordinal-polar | 81.31% (709/872) | 92.59% | 145.0 |
| ordinal-all | 81.19% (708/872) | 92.48% | 141.4 |
| dropout-control | 81.77% (713/872) | 91.90% | 156.6 |
| paired-detokenization | 81.08% (707/872) | 91.90% | 150.9 |

Dev-only experimental nomination: **dropout-control** at 81.77%. Delta versus the unchanged starting checkpoint: **+0.11 pp**. This repeatedly used development set cannot establish a new held-out improvement. The ordinal head is training-only.

## External transfer: UCI Yelp sentence polarity

Pre-frozen prior Transformer **82.60%** (826/1,000); pre-frozen SST-dev experiment `dropout-control` **81.30%** (813/1,000). This is a different domain with deliberately clear labels, not an original SST held-out score. Known exact original SST train matches: 0.

Paired difference **-1.30 pp**, grouped bootstrap 95% **[-2.30, -0.30] pp**. Retain the existing Transformer recommendation.

## IMDb development: all candidates

Duplicate-grouped training partition: 21,902 fit and 3,098 dev rows, 94 exact normalized duplicate groups, and 0 conflicting groups. Vocabulary and supervised transforms were fit only on the fit side.

| Run | Dev accuracy | BCE |
|---|---:|---:|
| word-tfidf-c2 | 91.25% | 0.2880 |
| word-tfidf-c8 | 91.61% | 0.2370 |
| word-nb-c2 | 92.03% | 0.2303 |
| word-nb-c8 | 92.54% | 0.2007 |
| word-nbneg-c2 | 92.45% | 0.2263 |
| word-nbneg-c8 | 93.00% | 0.1976 |
| char-tfidf-c2 | 89.74% | 0.2836 |
| char-tfidf-c8 | 90.12% | 0.2620 |
| char-nb-c2 | 90.03% | 0.2621 |
| char-nb-c8 | 90.19% | 0.2536 |
| lexical-blend-char-0.00 | 93.00% | 0.1976 |
| lexical-blend-char-0.35 | 92.87% | 0.2017 |
| lexical-blend-char-0.65 | 91.87% | 0.2183 |
| train-replay | 92.93% | 0.1957 |
| unlabeled-pseudo | 92.93% | 0.1972 |
| sparse seed 20261226, E1 | 92.19% | 0.2074 |
| hybrid seed 20261226, E1 | 92.06% | 0.2100 |
| sparse-reduced-lr, E1 | 92.06% | 0.2078 |
| sparse-oof-kd, E2 | 92.22% | 0.2122 |

The SST surface-pair iteration changed token IDs in 663/6,047 fit sentences while preserving labels. The IMDb cross-fitted teacher is a new train-only lexical model fitted separately inside three exact-review-group folds, not an imported pretrained model.

Matched semisupervised stage accepted 11,000 balanced unlabeled IMDb reviews at weight 0.40; the replay control duplicated the same number of fit examples with identical weights. These are heuristic train-derived pseudo-labels.

## IMDb one-shot official review test

Freeze SHA256: `9b091b7fbdd2f9baa1aadd260e87aa0972d4fd1d884ce0e5201b5735df666c34`. The freeze selects a standalone classical and a random-init standalone neural model by dev before download; an optional lexical blend is evaluated only if selected under the predeclared rule.

| Frozen arm | Dev | All IMDb test rows | Wilson 95% | Exact-no-known-overlap slice |
|---|---:|---:|---:|---:|
| classical: `word-nbneg-c8` | 93.00% | 91.97% (22,993/25,000) | 91.63%–92.30% | 91.91% (24,810) |
| neural: `sparse-oof-kd` | 92.22% | 91.76% (22,941/25,000) | 91.42%–92.10% | 91.73% (24,810) |

Neural minus classical paired effect: **-0.21 pp**, exact-review-group bootstrap 95% **[-0.43, +0.01] pp**; neural-only correct 360, classical-only correct 412. The interval conditions on selected models and does not imply independent examples across near-duplicates, domains or collection sources.

Exact normalized test overlap: 112 rows with fit, 11 with model-selection dev, 67 with the selected pseudo pool; 24,799 distinct test groups. All rows remain in the primary evaluation. Exact normalization does not detect paraphrases or hidden overlap.

| Review size | Classical | Neural |
|---|---:|---:|
| at most 128 words (n=6,735) | 92.16% | 92.50% |
| 129 to 320 words (n=13,426) | 92.04% | 91.63% |
| over 320 words (n=4,839) | 91.53% | 91.11% |

## Resource use and corrections

Lexical successful invocation: 234.8 s; pseudo stage: 59.2 s; report-scored IMDb holdout: 45.0 s. Neural checkpointed arm times: sparse 12.9 s, hybrid 89.1 s. Times are process wall time, not account billing; overlapping one-CPU-quota jobs and initial failed invocations are not a summed bill.

- Alternate five-class teacher pilot on reused SST dev: primary 90.94%, synthetic-trained alternate 76.95%, best fixed mixture 90.94%; alternate-only correct 41. Gate passed: **False**. These are teacher diagnostics, not student results.
- Concurrent training and testing briefly exceeded the 4 GiB sandbox limit. Both SST arms resumed from their last committed batch checkpoints under sequential execution. Uncommitted updates were not retained, and time in the uncommitted tails is not included in checkpointed-arm timing.
- Lexical initialization initially fitted an arm but could not serialize NumPy vocabulary indices as JSON. Converted vocabulary indices to Python ints; the failed run made no valid checkpoint and no test access.
- First SST launch passed strings to a row-based tokenizer adapter and failed before optimization. Corrected the input adapter; no completed training was rerun.

[Protocols](../../docs/research/PROTOCOL.md) · [Model card](../../docs/research/MODEL_CARD.md).
