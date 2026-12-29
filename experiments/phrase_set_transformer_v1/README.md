# Standalone phrase Transformer: teacher-imitation screen and refinement

The objective is to beat the frozen classical teacher on **both** IMDb and SST, with no teacher or classical predictor at inference. Existing releases remain available; failed candidates do not replace them.

Run status: **final_evaluation_complete**.

## Architecture and supervision

A standalone set-attention Transformer with a 180,000-entry train-derived word/phrase vocabulary, learned 32-dimensional phrase embeddings, width 64, eight attention-pooling queries and two Transformer encoder blocks. It uses fixed negation-aware unigrams/bigrams/trigrams as tokens. All known phrase IDs are retained without truncation; global word order beyond those n-grams is not represented. This is a different architecture from the earlier sequential WordPiece Transformer.

All neural weights start randomly. Auxiliary regression teaches phrase representations using teacher coefficient, NB scale, contribution and scale-squared targets; document MSE teaches the teacher’s margins. These are privileged training targets, not teacher-free training. They are absent from the exported predictor. Only the vocabulary, fixed tokenizer, learned neural weights and ordinary phrase-count features are needed at inference. There is no copied coefficient table, NB transform, classical-score bypass, ensemble or dataset router in the forward pass.

The learner is inspired by [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html); it is an adaptation rather than a reproduction of that paper.

## Validation trajectory

Classical teacher: IMDb **93.0149% (2863/3078)**, SST **79.4725% (693/872)**. These validation benchmarks are reused.

| Stage | Update | IMDb accuracy | SST accuracy | IMDb teacher agreement | SST teacher agreement | Mean margin MSE |
|---|---:|---:|---:|---:|---:|---:|
| imitation | 500 | 93.0799% | 79.7018% | 99.2203% | 96.7890% | 0.055806 |
| imitation | 1000 | 92.9825% | 79.5872% | 98.8629% | 97.1330% | 0.040073 |
| imitation | 1500 | 93.0474% | 79.7018% | 99.3177% | 97.9358% | 0.026983 |
| imitation | 2000 | 93.0799% | 80.0459% | 99.0903% | 97.8211% | 0.037221 |
| imitation | 2500 | 93.1449% | 79.9312% | 99.4152% | 97.9358% | 0.022361 |
| imitation | 3000 | 93.1124% | 79.5872% | 99.4477% | 98.7385% | 0.016546 |
| imitation | 3500 | 93.1774% | 79.4725% | 99.4477% | 98.6239% | 0.018210 |
| imitation | 4000 | 93.2424% | 79.3578% | 99.5127% | 98.7385% | 0.015702 |
| refine-0.25 | 500 | 93.0474% | 80.7339% | 99.2528% | 97.5917% | 0.029777 |
| refine-0.25 | 1000 | 93.2099% | 80.9633% | 99.3502% | 96.6743% | 0.029784 |
| refine-0.25 | 1500 | 93.1124% | 80.9633% | 99.2528% | 97.1330% | 0.030791 |
| refine-1.0 | 500 | 93.1774% | 80.2752% | 99.4477% | 98.2798% | 0.017137 |
| refine-1.0 | 1000 | 93.2749% | 80.3899% | 99.4802% | 98.1651% | 0.017286 |
| refine-1.0 | 1500 | 93.1449% | 80.5046% | 99.4152% | 98.2798% | 0.016549 |

## Frozen official test comparison

Validation nominated **refine-1.0 at update 1000** before final test scoring. Both strict teacher thresholds did not pass.

| Dataset | Classical teacher | Standalone Transformer | Difference |
|---|---:|---:|---:|
| IMDB | 91.9720% (22993/25000) | **91.9600% (22990/25000)** | -0.0120 pp |
| SST | 79.0225% (1439/1821) | **79.9012% (1455/1821)** | +0.8786 pp |

Student equal-dataset mean: **85.9306%**. The average is secondary: success requires both individual scores to beat the teacher.

[Download standalone model and saved core checkpoints](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-phrase-set-transformer-v1). Teacher and auxiliary supervision arrays are not included.

## Verification, limits and reproduction

Saved predictions were independently recounted, and the data/source/weight hashes were checked. Tests cover tokenizer equivalence, permutation invariance, padding invariance, gradients through attention and embeddings, and absence of teacher/auxiliary state in the core model.

This is one seed, a teacher-informed tokenizer and supervision, and reused movie-sentiment benchmarks. The teacher’s historical training/test overlap is inherited rather than erased. Small count differences are not evidence of general statistical superiority. No claim about unrelated domains or guaranteed future non-regression is made. No paid APIs or external training resources were used.

[Prespecified plan](PLAN.md) · [Configuration](config.json) · [Freeze](results/training-freeze.json) · [Imitation gate](results/imitation-gate.json) · [Independent recount](results/recount.json)

```bash
python experiments/phrase_set_transformer_v1/test_model.py
python experiments/phrase_set_transformer_v1/prepare.py --archive /path/to/archive --out /path/to/new-run/data
python experiments/phrase_set_transformer_v1/train.py --work /path/to/new-run
# Only if nomination.json exists:
python experiments/phrase_set_transformer_v1/finalize.py --archive /path/to/archive --work /path/to/new-run
python experiments/phrase_set_transformer_v1/report.py --work /path/to/new-run
```
