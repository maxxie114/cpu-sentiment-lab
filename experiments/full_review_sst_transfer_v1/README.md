# Frozen full-review Transformer: SST transfer evaluation

Evaluated December 29, 2026 UTC (December 28 Pacific), after completing IMDb training. No retraining, paid inference, threshold tuning, or SST-based checkpoint selection.

## Results

| Dataset | Distilled | Matched gold-replay control | Difference |
|---|---:|---:|---:|
| Official SST binary test (reused benchmark), 1,821 sentences | **74.5195% (1,357/1,821)** | 65.1840% (1,187/1,821) | +9.3355 pp |
| SST training-root comparison corpus, 6,047 sentences | **74.4336% (4,501/6,047)** | 66.7438% (4,036/6,047) | +7.6898 pp |
| Previously reported IMDb official test, 25,000 reviews | **88.1440% (22,036/25,000)** | 86.6080% (21,652/25,000) | +1.5360 pp |

The new IMDb-trained student improves over its matched control on both SST corpora but does not beat the earlier SST-oriented v0.5.0 model's **82.76% (1,507/1,821)** on the same official split. IMDb review accuracy and SST sentence accuracy measure different input distributions. This result demonstrates limited transfer; it does not isolate the cause of that limitation. There was no additional training after observing SST results.

## Frozen evaluation protocol

- Two 2,296,129-parameter hierarchical Transformers initialized from random neural weights; pretrained WordPiece vocabulary only.
- Endpoints selected earlier on IMDb validation: distilled epoch 6; gold replay epoch 1. Their SHA-256 hashes are recorded in the freeze. No SST endpoint sweep.
- Identical production cleaning: HTML unescape, break-tag removal, Unicode NFKC/casefold, apostrophe normalization, whitespace collapse.
- No truncation. Content is split into 126-wordpiece chunks with CLS/SEP, preserving every token. Batch budget 64 chunks and at most 64 sentences.
- Jetson Orin CUDA inference, float32, eval mode, no autocast; positive iff scalar logit > 0, ties negative. No calibration.
- Official SST data uses the repository's checksum-pinned Harvard mirror at revision `d61ded09c99c0199d8c5bca946cd65864de2b296`. The binary and fine-grained files are cross-checked for matching text/label membership.
- The 6,047-row corpus is the exact ordered SST subset in the frozen Jev comparison cases, verified by file hash. **It comes from SST training roots, not the official test.** This model was trained on IMDb, but other project models have used SST.
- Exact normalized text hashes were compared against all 70,564 student training inputs and 3,078 IMDb validation inputs: **zero exact overlaps** in either SST corpus. This does not rule out paraphrases, teacher training overlap, or other historical benchmark exposure.
- This is one seed and previously explored benchmarks, not fresh independent confirmation or a controlled comparison of all earlier methods.

## Evidence and artifacts

[Evaluation freeze](results/freeze.json) · [Machine-readable results](results/results.json) · [Independent saved-prediction recount](results/verification.json)

[Download selected weights and all epoch checkpoints](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-full-review-kd-v2). The evaluated weights are unchanged, so no duplicate weight release is necessary. Both bundles include standalone inference code and vocabulary. Raw logits/labels and overlap flags are attached as `sst-transfer-evaluation-v1.zip` to that release, without raw corpus text.

## Reproduction

Use the full-review experiment environment and private archive layout documented in the preceding experiment. `--archive` contains `full-review-distillation-v2` and the frozen `jev-comparison-v1/cases.json`/`freeze.json`; the official SST test is downloaded and hash-checked automatically. A fresh output directory is required. Archived comparison cases are not redistributed with the weights; reconstruct them using the existing Jev comparison preparation script and its original inputs.

```bash
python experiments/full_review_sst_transfer_v1/evaluate.py \
  --archive /path/to/archive \
  --out /path/to/new-sst-evaluation \
  --device cuda
```

CPU inference is supported with `--device cpu`; numerical differences near zero may occur across hardware. The frozen results above use Jetson CUDA.
