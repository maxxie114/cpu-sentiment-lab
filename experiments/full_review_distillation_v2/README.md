# Full-review classical-teacher distillation: completed

Two random-weight 2.30M-parameter hierarchical Transformers trained on the Jetson Orin. No paid inference API, Jev or Hyperagent calls.

The archived teacher supplied soft targets for **48,870** retained new reviews, alongside **21,694** gold training reviews and **3,078** validation reviews.

## Frozen official IMDb results

| Model | Correct / 25,000 | Accuracy | Log loss |
|---|---:|---:|---:|
| classical_teacher | 22993 / 25,000 | 91.9720% | 0.208422 |
| distilled | 22036 / 25,000 | 88.1440% | 0.291483 |
| gold_replay | 21652 / 25,000 | 86.6080% | 0.323453 |

## Paired comparison

| Contrast | Accuracy difference (pp) | Exact-review-group bootstrap 95% (pp) |
|---|---:|---|
| distilled_minus_classical_teacher | -3.8280 | [-4.1974, -3.4491] |
| distilled_minus_gold_replay | +1.5360 | [+1.1393, +1.9325] |

Both students read every review token. Validation selected one checkpoint per arm before test scoring. The teacher reproduces its historical official test count. Recounting all saved predictions independently verifies all three accuracies and losses.

## Learning curve

Two epochs at 5k pseudo reviews, two at 20k, two at the complete retained pool. This is a progressive curriculum: larger pools come later, so data volume and training duration are not isolated. Controls match batch slots and optimizer-update counts, not exact FLOPs.

| Arm | Epoch | Added reviews | Validation accuracy | Loss |
|---|---:|---:|---:|---:|
| gold_replay | 1 | 5000 | 88.6290% | 0.286099 |
| gold_replay | 2 | 5000 | 88.4990% | 0.301615 |
| gold_replay | 3 | 20000 | 87.4594% | 0.426610 |
| gold_replay | 4 | 20000 | 87.8168% | 0.603459 |
| gold_replay | 5 | 48870 | 87.0695% | 0.767139 |
| gold_replay | 6 | 48870 | 86.8421% | 0.991443 |
| distilled | 1 | 5000 | 87.8168% | 0.305498 |
| distilled | 2 | 5000 | 88.0117% | 0.302641 |
| distilled | 3 | 20000 | 89.1488% | 0.272455 |
| distilled | 4 | 20000 | 88.7914% | 0.298259 |
| distilled | 5 | 48870 | 89.0188% | 0.265274 |
| distilled | 6 | 48870 | 89.4737% | 0.264410 |

## Artifacts and reproducibility

- [Download both selected students and all 12 epoch checkpoints](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-full-review-kd-v2)
- [Frozen protocol](PROTOCOL.md)
- [Data exclusion and teacher reproduction audit](results/data-audit.json)
- [Hardware benchmark](results/hardware.json)
- [Training freeze](results/training-freeze.json)
- [Full test report and no-exact-original-train-overlap slice](results/test-report.json)
- [Independent verification](results/verification.json)
- [Learning curves CSV](results/learning-curves.csv)

The private pseudo_reviews.jsonl.gz contains all retained review texts, probabilities and labels. It stays outside git alongside token arrays, optimizer resume states and row-level predictions. All neural weights are retained, including unsuccessful checkpoints.

## Limits

This is one seed and a fixed progressive curriculum. The teacher and earlier project work have already used IMDb; its official test is not fresh independent confirmation. Approximate near-duplicate filtering cannot remove every paraphrase. Filtering student inputs does not erase the teacher’s original training history. Do not interpret test differences as proof of performance on other domains. No claim of 100% accuracy is made. Training is complete; no automatic extra rounds are launched.

## Amendment history

The original v1 run stalled near chance and was stopped without official test scoring. This v2 changes only positional amplitude to 0.05, selected through a training-only diagnostic. The original dataset and exact minibatch/update plans are unchanged. Both versions and the diagnostic results are preserved. [Stalled v1](../full_review_distillation_v1/README.md).

## SST transfer follow-up

The frozen distilled checkpoint scored **74.52% (1,357/1,821)** on the reused official SST test; control **65.18%**. [Full transfer results and evidence](../full_review_sst_transfer_v1/README.md). These are separate from the IMDb scores above.
