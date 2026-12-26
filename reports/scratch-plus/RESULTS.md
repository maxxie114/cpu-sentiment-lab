# Supervised scratch upgrade — measured CPU results

See [methods and reproduction](../../docs/scratch-plus.md). Historical reports are unchanged.

## Complete candidates

| Recipe | Seed | Best phase | Phase epoch | Dev correct | Dev accuracy | Dev macro-F1 | Parameters |
|---|---:|---|---:|---:|---:|---:|---:|
| roots | 17 | roots | 6 | 674/872 | 77.29% | 77.25% | 1,307,138 |
| expanded | 17 | consolidate | 3 | 710/872 | 81.42% | 81.38% | 1,307,138 |
| expanded | 29 | expanded | 2 | 708/872 | 81.19% | 81.16% | 1,307,138 |
| expanded | 43 | expanded | 1 | 717/872 | 82.22% | 82.19% | 1,307,138 |

## Phase results and compute

| Run / phase | Epochs | Best dev | Final train acc. | Final dev acc. | Final dev CE | Train loop seconds |
|---|---:|---:|---:|---:|---:|---:|
| expanded-s17/consolidate | 4 | 81.42% | 98.60% | 81.31% | 0.549 | 12.3 |
| expanded-s17/expanded | 5 | 81.19% | 97.24% | 80.05% | 0.552 | 108.6 |
| expanded-s29/consolidate | 4 | 80.16% | 97.93% | 79.36% | 0.568 | 12.6 |
| expanded-s29/expanded | 4 | 81.19% | 96.47% | 79.59% | 0.545 | 80.7 |
| expanded-s43/consolidate | 4 | 81.88% | 96.41% | 81.88% | 0.505 | 12.0 |
| expanded-s43/expanded | 4 | 82.22% | 96.45% | 80.50% | 0.547 | 74.2 |
| roots-s17/roots | 10 | 77.29% | 99.88% | 76.83% | 0.837 | 43.9 |

[Validation curves](validation-curves.svg). [Input audit](data-audit.json).

Across all three winner seeds: **81.61% mean dev accuracy** (sample SD 0.54 pp), **81.58% mean macro-F1** (sample SD 0.54 pp). Median-ranked frozen checkpoint: **expanded seed 17**, 81.42% (710/872), macro-F1 81.38%.
Study wall time: 361.6 s (through freeze, excluding dependency installation/download); peak process RSS 718.5 MiB. Two CPU threads, 4 GiB cgroup memory limit.
Selected train-fitted vocabulary leaves 1,013/18,278 eligible dev tokens unknown (5.54%). Dev confusion matrix (actual negative/positive × predicted negative/positive): `[[335, 93], [69, 375]]`.

Reloaded safetensors reproduced the exact dev metrics. Descriptive [lexical cue and class slices](dev-reload.json) are for development only and are not causal error labels.

## Secondary evaluation on previously used benchmark

One frozen checkpoint, one read of the original test split: **80.29%** (1462/1821), macro-F1 **80.28%**, Wilson 95% accuracy CI **78.40%–82.05%**. No test-based tuning. Freeze SHA-256: `cb6d2dfcb27cae78d5b89647ee4463a35c29d1e36cb461747bb207c30be14d00`.
Confusion matrix (actual negative/positive × predicted negative/positive): `[[721, 191], [168, 741]]`. The original test has two previously recorded train–test duplicate groups; no post-hoc exclusions. Warm forward-only batch-1 CPU latency, 11 tokens: median 0.720 ms, p95 0.773 ms (2 threads; no tokenization or model load).

| Input slice | Errors / rows | Error rate |
|---|---:|---:|
| length:13-24 | 151/797 | 18.95% |
| length:25+ | 143/601 | 23.79% |
| length:<=12 | 65/423 | 15.37% |
| oov:no | 137/739 | 18.54% |
| oov:yes | 222/1082 | 20.52% |

## Interpreting the results

The original scratch sweep peaked at 77.41% dev; fine-tuned BERT-Tiny got 81.65% and TF-IDF + logistic regression 80.28%. Original scratch seed 17 train CE fell from 0.757 to 0.141 over 10 epochs; dev accuracy peaked at epoch 9 then fell to 76.72%. Three scratch seeds peaked at 77.41%, 76.83%, and 75.34%. This is consistent with fitting a small labeled set more easily than generalizing, not a measured architectural ceiling. The historical RFT comparison did not reliably beat matched cross-entropy and frequently had essentially uniform within-group reward.
BERT starts fine-tuning with language representations built from much more upstream text, including contextual and lexical information that a random model must learn with limited labels. Model size, tokenization, label supervision and total compute are not matched. Do not read a narrow score gap or Wilson interval as an equivalence test.

Original train: 6,920 full sentences, 143,794 tokens before truncation, 3,310 negative and 3,610 positive. Dev has 428 negative and 444 positive. Original vocabulary missed 1,358 of 18,278 retained dev tokens (7.43%); truncation removed only 8 dev tokens. Source train shard: 67,349 rows. Merged effective train: 67,079 rows (29,690 negative, 37,389 positive), after 7,180 duplicate rows, 10 rows in 5 conflicting groups, and 0 dev-text overlap rows were removed. No raw corpus samples are in this report.
