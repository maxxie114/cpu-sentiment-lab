# Jev versus the archived sentiment Transformers

Jev 1.14.0, zero-shot, fixed prompt. No fine-tuning, model selection or prompt tuning.

## SST: same 6,047 sentences

| Model | Accuracy |
|---|---:|
| Jev 1.14.0 | 95.0389% (5747/6047) |
| Plain lexical baseline (historical same folds) | 82.5203% |
| Ratio-weighted lexical baseline (historical same folds) | 82.2887% |
| Transformer aligned (two starts averaged) | 80.8500% |
| Transformer uniform (two starts averaged) | 80.0232% |
| Transformer rotated (two starts averaged) | 79.5932% |

The lexical and Transformer fits use exactly the same original fit/query assignments. Jev is a pretrained API model with unknown benchmark overlap, not a model trained from scratch on those folds. Jev receives complete sentence text; the student caps input at 62 content WordPieces.

## IMDb: identical fixed 1,000-review sample

500 positive and 500 negative reviews were selected before Jev inference using a frozen deterministic hash rule. This is **not a full 25,000-review Jev score**. The following Transformer results are recomputed from saved predictions on these exact 1,000 reviews, rather than copied from full-test percentages.

| Model / input | Accuracy |
|---|---:|
| Jev: full review | 96.3000% (963/1000) |
| Jev: same 62-WordPiece prefix | 87.6000% (876/1000) |
| Transformer aligned: native prefix, ten-model average | 67.7500% |
| Transformer uniform: native prefix, ten-model average | 66.6000% |
| Transformer rotated: native prefix, ten-model average | 67.1300% |

The historical IMDb-trained full-review classical score is 91.972% on 25,000 reviews. It is not scored on this 1,000-review subset here and must not be treated as a paired comparator. The full versus prefix Jev conditions directly change available context for Jev, but do not isolate why different architectures perform differently.

## Coverage and cost

| Condition | Successful | Errors |
|---|---:|---:|
| imdb_full | 1000 | 0 |
| imdb_prefix | 1000 | 0 |
| sst | 6047 | 0 |

Recorded API attempts: **8,047**. Reported input tokens: **3,146,393**. Estimated usage cost at $0.042/M input tokens: **$0.1321** (not a billing invoice; the synthetic access probe and any unreported failed-request charges are excluded).

Errors count as incorrect in primary accuracy. No failed cases are silently dropped. No Hyperagent calls, training, fallback providers, purchases or top-ups occurred. The existing chatbot key was read into memory through SSH and was never printed, stored in the repository or included in artifacts.

## Verification and scope

An independent offline script recounted every Jev decision and scalar argmax from the saved Transformer logits, checked row alignment, and reconciled token totals. It made no additional API calls or model forward passes. Confusion matrices are in the verification receipt.

SST folds and IMDb test results have already informed this project. Jev pretraining overlap is unknown. These are descriptive comparisons, not fresh independent confirmation or a claim that equal training resources were used. No training is resumed and no checkpoint is promoted.

- [Frozen protocol](PROTOCOL.md)
- [Fixed prompt, sample and model](results/freeze.json)
- [Aggregate report](results/report.json)
- [Independent verification](results/verification.json)
- [Evaluator](run.py)
- [Verifier](verify_results.py)
- [Official Jev model and pricing reference](https://docs.typesafe.ai/models)

Private row-level artifacts remain outside git.
