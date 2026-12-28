# IMDb transfer evaluation of all 30 archived SST Transformers

Completed 2026-12-28T05:41:07Z. Local CPU only; no new training, Hyperagent calls, paid API inference or purchases.

## Results

Every checkpoint was evaluated once on all 25,000 official IMDb test reviews. The means below average ten fixed models per treatment; these are not ensembles.

| Treatment | Mean accuracy | Lowest / highest checkpoint |
|---|---:|---:|
| aligned | 69.1340% | 68.0000% / 70.0320% |
| rotated | 67.9716% | 66.7640% / 68.6880% |
| uniform | 67.6824% | 65.8840% / 68.9800% |

Aligned distillation exceeds the ordinary supervised Transformer by **1.4516 percentage points** on this transfer diagnostic. No best-scoring checkpoint is promoted or selected for further tuning.

## What this means

These are SST sentence-trained, 1.06M-parameter models using their native **64-token input window: 62 content WordPieces plus two special tokens**. Reviews are right-truncated; there is no chunking or full-review aggregation. The evaluation does not isolate the effect of truncation from training-domain differences.

The earlier **91.972%** IMDb classical baseline was trained on IMDb and uses full reviews. It is a historical comparison, not an equal-training or equal-input control. This result does not contradict the earlier IMDb score or replace it. IMDb test results were already used in the project history, so this is not fresh project-level confirmation.

On the directly comparable SST held-out folds, the plain lexical baseline scored **82.52%**, ratio-weighted baseline **82.29%**, aligned Transformer **80.85%**, and uniform Transformer **80.02%**. Their fit/query hashes match across all five blocks. [SST comparison](../final_archive_evaluation_v1/README.md).

## All endpoints

| Endpoint | Correct / 25,000 | Accuracy | Cross-entropy |
|---|---:|---:|---:|
| 0-601-aligned | 17236 | 68.9440% | 0.612705 |
| 0-601-rotated | 16877 | 67.5080% | 0.645012 |
| 0-601-uniform | 16781 | 67.1240% | 0.780799 |
| 0-607-aligned | 17386 | 69.5440% | 0.595580 |
| 0-607-rotated | 17172 | 68.6880% | 0.633329 |
| 0-607-uniform | 17102 | 68.4080% | 0.741006 |
| 1-601-aligned | 17000 | 68.0000% | 0.640662 |
| 1-601-rotated | 16797 | 67.1880% | 0.667456 |
| 1-601-uniform | 16562 | 66.2480% | 0.839933 |
| 1-607-aligned | 17358 | 69.4320% | 0.603724 |
| 1-607-rotated | 17139 | 68.5560% | 0.630208 |
| 1-607-uniform | 17203 | 68.8120% | 0.750789 |
| 2-601-aligned | 17068 | 68.2720% | 0.647329 |
| 2-601-rotated | 16691 | 66.7640% | 0.690346 |
| 2-601-uniform | 16571 | 66.2840% | 0.898988 |
| 2-607-aligned | 17472 | 69.8880% | 0.596688 |
| 2-607-rotated | 17125 | 68.5000% | 0.634433 |
| 2-607-uniform | 17245 | 68.9800% | 0.735428 |
| 3-601-aligned | 17069 | 68.2760% | 0.624228 |
| 3-601-rotated | 16959 | 67.8360% | 0.644289 |
| 3-601-uniform | 16471 | 65.8840% | 0.846239 |
| 3-607-aligned | 17412 | 69.6480% | 0.595354 |
| 3-607-rotated | 16952 | 67.8080% | 0.632799 |
| 3-607-uniform | 17040 | 68.1600% | 0.740753 |
| 4-601-aligned | 17326 | 69.3040% | 0.603740 |
| 4-601-rotated | 17058 | 68.2320% | 0.637176 |
| 4-601-uniform | 17022 | 68.0880% | 0.773897 |
| 4-607-aligned | 17508 | 70.0320% | 0.601933 |
| 4-607-rotated | 17159 | 68.6360% | 0.628894 |
| 4-607-uniform | 17209 | 68.8360% | 0.758943 |

## Evidence

All 30 weight identities and the pinned dataset checksum were checked. Saved logits were independently re-read; scalar correct counts and cross-entropy matched every recorded result. No model was rerun during verification. The 750,000 decisions reuse 25,000 reviews and are not 750,000 independent examples.

- [Protocol](PROTOCOL.md)
- [Evaluation source](evaluate.py)
- [Pre-inference freeze](results/freeze.json)
- [Full report](results/report.json)
- [Per-model CSV](results/per-arm.csv)
- [Verification](results/verification.json)

Raw reviews, labels and logits remain outside git in the private local archive. Weights remain in the existing archive release. Training remains stopped.
