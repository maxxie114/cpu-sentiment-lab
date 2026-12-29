# Frozen classical teacher versus joint Transformer

Evaluated December 29, 2026 UTC. **The classical teacher reaches an equal-dataset mean of 85.4973%; the joint Transformer reaches 83.4258%. The student has not beaten its teacher.**

| Official reused test | Classical teacher | Joint SFT + DPO Transformer | Student minus teacher |
|---|---:|---:|---:|
| IMDb: 25,000 full reviews | **91.9720% (22,993/25,000)** | 87.8840% (21,971/25,000) | -4.0880 pp |
| SST: 1,821 sentences | **79.0225% (1,439/1,821)** | 78.9676% (1,438/1,821) | -0.0549 pp |
| Equal-dataset mean | **85.4973%** | **83.4258%** | **-2.0715 pp** |

SST differs by only one correct answer, which is not evidence of a meaningful performance difference. The aggregate gap is overwhelmingly IMDb. This is the arithmetic average of two accuracies, not accuracy pooled across 26,821 examples.

## Exactly which teacher?

The original frozen `word-nbneg-c8` classical model used to label reviews for full-review distillation. It uses negation-aware word 1–3-grams, Naive-Bayes-derived feature weights, normalization, and a learned linear decision function (C=8). It is not a Transformer and is more specific than the generic “TF-IDF baseline” label. Its metadata, vocabulary and coefficient hashes match the original teacher freeze.

The **parent Transformer** (88.144% IMDb, 74.5195% SST) is a separate model. The joint continuation improved on that parent's average, but not on the classical teacher's average. These should not be called the same baseline.

## Evaluation protocol and verification

- Frozen teacher: no retraining, SST fitting, feature changes, calibration, threshold tuning, or model selection.
- The teacher's original normalization, negation tokenizer, vocabulary, feature scaling and zero-margin decision threshold are preserved. All review/sentence text is processed; no truncation.
- Fresh CPU inference over all 25,000 IMDb test reviews and 1,821 official SST test sentences. Pinned data hashes are verified.
- IMDb reproduces **all 25,000 archived teacher decisions exactly**, including its 22,993-correct result.
- Joint Transformer predictions are reused from the completed experiment. Prediction-file checksums and row-by-row labels are checked, so both models are compared on exactly the same examples.
- Both models' correct counts are independently recounted from the saved prediction archive. No paid API calls or GPU training.
- SST confusion matrices use rows=true [negative, positive], columns=predicted [negative, positive]: teacher `[[667,245],[137,772]]`; student `[[741,171],[212,697]]`. Similar accuracy does not imply identical decisions or class behavior.
- On SST, teacher alone gets 199 sentences correct and student alone gets 198. On IMDb, teacher alone gets 1,748 correct and student alone gets 726. The models therefore make different errors despite the nearly identical SST aggregate score.

## Limits

These are reused project benchmarks, not fresh independent confirmation. The teacher was trained on IMDb only, while the joint student additionally learned from SST training sentences and phrases. This compares the actual frozen models, not an equal-training-data architecture trial. Historical teacher IMDb training/test overlap remains as disclosed in the original experiment; this evaluation does not retroactively remove it. No training decisions were made from these test results.

## Artifacts and reproduction

[Evaluation freeze](results/freeze.json) · [Full metrics and confusion matrices](results/results.json) · [Independent verification](results/verification.json) · [Joint model experiment](../joint_sft_dpo_v1/README.md)

The comparison evidence archive is attached to the [joint-model release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-joint-sft-dpo-v1) as `classical-teacher-joint-evaluation-v1.zip`. It contains logits, labels and JSON evidence without raw corpus text. No model weights changed.

Using the existing local archive layout and full-review experiment environment:

```bash
python experiments/classical_teacher_joint_evaluation_v1/evaluate.py \
  --archive /path/to/archive \
  --out /path/to/new-output
```

The output directory must be fresh. Dependencies are the existing NumPy, SciPy, scikit-learn and PyArrow environment; no network or inference API access is needed.
