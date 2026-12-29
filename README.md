# Sentiment Transformer Experiment

**Experiment concluded.** The accepted standalone Transformer scores **91.960% IMDb / 79.901% SST**, practically matching the classical teacher (91.972% / 79.023%). The owner accepted this result; the stricter both-dataset win was not achieved. No further training is scheduled.

[**Final results and last iterations**](docs/FINAL_RESULTS.md) · [**Download final model**](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/final-2026-12-29) · [Final model identity](docs/final-model.json)

**Original Hyperagent research archived December 27, 2026; local Jetson follow-ups are recorded below.** [Final code and checkpoint inventory](docs/ARCHIVE.md) · [30 archived Transformer weights](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27) · [Final 30-model evaluation](experiments/final_archive_evaluation_v1/README.md). Hyperagent training remains stopped; v0.5.0 remains the recommended SST checkpoint.

**IMDb transfer follow-up:** [All 30 SST models evaluated](experiments/imdb_archive_transfer_v1/README.md): aligned mean 69.13%, supervised mean 67.68%, using the native first-64-token window. These are distinct from the IMDb-trained full-review baseline.

**Full-review distillation:** [Jetson experiment and weights](experiments/full_review_distillation_v2/README.md): distilled 88.14%, matched gold replay 86.61% on the reused IMDb official test; all review tokens retained.

**SST transfer of the new IMDb-trained model:** [Evaluation and evidence](experiments/full_review_sst_transfer_v1/README.md): distilled **74.52%** vs matched control **65.18%** on the reused official SST test; below the earlier SST model’s 82.76%.

**Joint SST/IMDb adaptation:** [Matched SFT vs SFT + DPO](experiments/joint_sft_dpo_v1/README.md): selected joint_sft_dpo scores **87.88% IMDb**, **78.97% SST**, equal-dataset mean **83.43%**; 85% target not met.

**Classical-teacher comparison:** [Frozen teacher vs joint Transformer](experiments/classical_teacher_joint_evaluation_v1/README.md): teacher **91.97% IMDb / 79.02% SST**, average **85.50%**, versus student **83.43%**. The student has not beaten the teacher.

**Phrase Transformer:** [Full results](experiments/phrase_set_transformer_v1/README.md): 91.96% IMDb, 79.90% SST; does not beat both teacher thresholds.

**Validation-only follow-ups:** [Checkpoint averaging](experiments/phrase_checkpoint_stability_v1/README.md) and [phrase-dropout robustness](experiments/phrase_robustness_v1/README.md) failed their stronger gates. No additional test-set evaluations or model promotions.

**Common patterns and experts:** [Five-arm local study](experiments/common_pattern_experts_v1/README.md): authored-pattern accuracy rose from 68.70% to 70.20%, but none passed both real-data validation gates. No official-test reopening or promotion. All weights retained.

**Detailed research history:** [Read the chronological report](docs/research/CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete Markdown book](docs/research/CHRONOLOGICAL_RESEARCH_REPORT.md). Methods, results, failed experiments, corrections, costs and a timestamped 74-milestone timeline.

A reproducible, CPU-first NLP portfolio project exploring how small Transformers learn sentiment, with later local Jetson GPU follow-ups. It compares training from scratch, pretrained fine-tuning, reward-based fine-tuning, and knowledge distillation against a TF-IDF baseline, with published checkpoints, matched controls, and complete experiment logs.

The offline chat CLI classifies English movie-review sentences as positive or negative; it is a sentiment classifier, not a generative assistant.

[Results and run records](reports/RESULTS.md) · [Data card](docs/DATA_CARD.md) · [Model card](docs/MODEL_CARD.md) · [Pre-test protocol](reports/protocol.md)

## v0.6.0 research cycle: separate IMDb, SST and Yelp results

On the newly opened official IMDb **review** test, the frozen train-only classical model scored **91.97% (22,993/25,000)** and the randomly initialized sparse neural model scored **91.76% (22,941/25,000)**. Neither is a Transformer or an SST result. The grouped paired 95% bootstrap interval for neural minus classical was **−0.43 to +0.01 pp**.

The SST **sentence Transformer** continuation nominated on SST development scored **81.77% (713/872)** versus **81.65% (712/872)** for its starting checkpoint. On the separate UCI **Yelp sentence** evaluation, the continuation scored **81.3%** versus **82.6%** for the incumbent. The original SST test was not reopened and the incumbent remains recommended. None of these runs reached 100%.

[Research results](reports/research/RESULTS.md) · [Protocols](docs/research/PROTOCOL.md) · [Model card](docs/research/MODEL_CARD.md)

## CPU representation distillation: 82.76% on the previously used test

A standalone 9.61M-parameter student initialized from random weights was trained with projected DistilBERT features and logits. A pre-test rule selected the IMDb continuation at **81.65% SST dev** (712/872). It scored **82.76%** (1,507/1,821) when the original, previously used test was opened once; the 90% target was not reached. The matched seed-17 arms scored **81.71%** with features, **80.56%** with cross-entropy and **79.85%** with logits only. The IID paired bootstrap interval for the feature-versus-CE difference of **+1.15 percentage points** was **−0.55 to +2.80 pp**. IMDb and matched SST replay differed by two correct predictions on SST dev; only the preselected IMDb continuation, not SST replay, was tested. These results are secondary, not a fresh independent evaluation.

[Download v0.5.0 checkpoints](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.5.0) · [Full results and curves](reports/repr/RESULTS.md) · [Protocol, amendments and commands](docs/repr/PROTOCOL.md) · [Model card](docs/repr/MODEL_CARD.md)

## Knowledge distillation: higher dev, no test gain

Starting with random weights, the 1.31M-parameter student learned from a pretrained DistilBERT SST-2 teacher. KD raised three-seed mean dev accuracy to **82.15%**, versus **81.61%** for matched cross-entropy. On the previously used 1,821-row test, the frozen KD student scored **79.96%**, versus **80.29%** for matched CE (paired difference **−0.33 percentage points**, 95% paired bootstrap **−1.87 to +1.21 pp**). The teacher scored **90.94% dev** and **92.26% test**. This run does not establish a test gain from distillation.

The [v0.3.0 supervised checkpoint](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.3.0) remains recommended over this experimental distilled student. [Download both distillation-study students](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.4.0).

[Full results and validation curves](reports/kd/RESULTS.md) · [Protocol and commands](docs/kd/PROTOCOL.md) · [Model card](docs/kd/MODEL_CARD.md) · [Run the bundle offline](docs/kd/RELEASE.md)

## Scratch Transformer now exceeds 80%

The new **1.31M-parameter model trained from random initialization** scores **80.29%** (1,462/1,821) on a secondary evaluation of the previously used test set, up from 78.64%. Three seeds average **81.61% dev accuracy** (0.54 percentage-point sample SD); the frozen median seed scores 81.42% dev. No pretrained weights, teacher labels, or inference API were used.

The expanded recipe uses **67,079 deduplicated labeled training phrases and sentences**, compared with 6,920 original sentences. The revised sentence-only control reaches 77.29% dev; more supervision and additional optimizer updates provide the clearest improvement. This is not an architecture-only comparison. Fine-tuned BERT-Tiny still scores 81.27% test. The new test estimate has a 78.40–82.05% Wilson interval and is not fresh independent confirmation.

[Download the v0.3.0 scratch checkpoint](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.3.0) · [Full results and all seeds](reports/scratch-plus/RESULTS.md) · [Reproduce the study](docs/scratch-plus.md)

## Original measured result

The two-thread CPU study timed 479.9 seconds of fitting and benchmark steps. The test comparison was frozen from development metrics before opening any held-out labels.

| Model | Parameters | Dev accuracy | Held-out accuracy | Held-out macro F1 |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 18,372 | 80.28% | 81.33% | 0.8132 |
| Transformer trained from scratch | 1,295,874 | 77.41% | 78.64% | 0.7863 |
| Fine-tuned Google BERT (selected chat model) | 4,386,178 | 81.65% | 81.27% | 0.8125 |

BERT was the strongest validation model. The baseline classified one more of the 1,821 held-out sentences correctly; this study does not establish a practically meaningful advantage for either. BERT measured 2.54 ms median and 4.88 ms p95 for warm batch-one inference including tokenization. The audit found two normalized exact train–test duplicate groups in the original splits; we report them and keep the official split intact. The [full results](reports/RESULTS.md) include Wilson intervals, confusion matrices, seed variability, and model failure examples.

## Run the chat

Linux x86-64 instructions for the tested CPU wheels; the experiment used Python 3.9.25. CI is configured for Python 3.11. No CUDA, inference service, or credentials are used.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-scratch-plus.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -m pytest -q
```

Download a trained checkpoint from [GitHub Releases](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.1.0), verify it against the release SHA-256 manifest, and unzip it beside the repository; replace `<bundle-dir>` with the extracted directory containing `model.safetensors` and `model.json`:

```bash
sentiment --threads 2 chat --model <bundle-dir>
sentiment --threads 2 chat --model <bundle-dir> --text 'The cast made every quiet scene count.'
```

Type `/quit` to exit. One-line mode outputs JSON. `uncalibrated_score` is the winning softmax value, **not** a calibrated probability or evidence that the sentiment is obvious. The model is forced to pick a side, even on neutral or conflicted text. No input is saved by the program.

## Reproduce the experiment

Run from the repository root in the same environment. `lab-work/` is ignored by Git. The download step checks the pinned SHA-256 hashes of each SST file and, if requested, of the upstream BERT assets. All fit and benchmark paths load only train/dev labels; the test files stay on disk unopened by the training code.

```bash
sentiment prepare --data lab-work/sst --bert lab-work/bert --audit lab-work/train-dev-audit.json
./scripts/run_study.sh benchmark lab-work
./scripts/run_study.sh pilot-scratch lab-work
./scripts/run_study.sh pilot-pretrained lab-work
./scripts/run_study.sh replicate lab-work
./scripts/run_study.sh freeze lab-work
./scripts/run_study.sh evaluate lab-work
```

The final command is an explicit test unseal. For further tuning, use **only** train/dev and do not reopen the provided held-out comparison. The same output directory refuses a second unseal. Store `frozen.json` and `final/test-opened.txt` with results. This is a local guardrail, not an access-control system. Test data is public; the protocol, logged commands, and freeze file document the order of operations.

A standalone scratch training command:

```bash
sentiment --threads 2 train --kind scratch --data lab-work/sst \
  --out lab-work/runs/scratch-example --seed 17 --lr .002 --dropout .15 \
  --epochs 10 --batch 64 --max-len 48 --patience 3
```

For an interrupted run, rerun the identical command with `--resume` and the same `--out`. It restarts from the last completed epoch boundary, not the last minibatch. `--max-seconds` limits training time per invocation and is checked between epochs; subprocess time and other stages are separate. The local `resume-training.pt` is a Torch optimizer snapshot loaded with `weights_only=True`; do not use a snapshot from an untrusted source. Exportable chat bundles use only safetensors, JSON, and the BERT vocabulary text file, never this snapshot. Epoch metrics and safetensors checkpoints are kept locally. See [commands](reports/commands.md) and the traced report logs for the actual experiment.

## What the models learn

| Model | Input and architecture | Initialization |
|---|---|---|
| TF-IDF + logistic regression | Train-only word unigrams/bigrams, minimum document frequency 2, L2 regularization; fixed hyperparameters | Fitted locally |
| Scratch Transformer | Train-only deterministic word/punctuation vocabulary capped at 8,000 IDs; learned token/position embeddings; two pre-norm 128-wide encoder blocks, four attention heads, 256-wide GELU FFNs; masked mean pooling and a binary linear head | All parameters initialized and trained here |
| Pretrained BERT | Google small BERT variant with two 128-wide layers, two heads, 512-wide FFNs and original uncased WordPiece tokenizer; BERT pooler and a new two-class classifier | Language pretraining supplied by Google; all encoder and classifier parameters fine-tuned here |

Both neural models use explicit CPU tensors, sequence cap 48 for the study, length-bucketed batches, cross-entropy and AdamW. Tuning ranks validation accuracy and then macro F1. Short reviews are padded per batch and padding is masked. Long reviews are truncated. The benchmark, pilot variants, seed replications, and test observations are labeled separately in the reports. Results on this corpus do not establish performance on another language, domain, or review length.

## Repository and licensing

- `src/cpu_sentiment/`: split loader, models, trainer, selection, evaluation, and chat.
- `tests/`: authored synthetic fixtures, offline CPU tests; no download in tests. CI installs dependencies before entering offline test mode.
- `reports/`: actual metrics, commands, provenance, audit, run logs, and the development curves. No corpus text or raw dataset is bundled.
- `LICENSE`: MIT for authored **source code only**. SST, Google BERT assets and dependencies are governed separately; see both cards. This project does not grant rights to the SST text or represent that its authors permit unrestricted redistribution of trained derivatives.

## Follow-up experiments

A completed **validation-only** reward-refinement study compares continued cross-entropy and categorical GRPO-style objectives on the 1.30M scratch model. All methods start from the same frozen weights and use three paired seeds and 346 optimizer updates. The original test set was not reopened.

| Follow-up method | Mean dev accuracy at matched final update |
|---|---:|
| Frozen scratch reference | 77.41% |
| Continued cross-entropy | **77.56%** |
| Pure GRPO-style | 76.95% |
| Faster GRPO-style | 77.37% |
| GRPO + CE anchor | 77.37% |

Continued CE wins at the matched endpoint. A dev-selected earlier GRPO checkpoint reaches **77.87%** for one seed, but this is exploratory selection, not evidence of a held-out improvement. In the faster arm, 93.69% of sampled reward groups have zero variance; sampling adds no labels beyond the existing supervision.

See [reward design and reproduction commands](docs/reward_design.md), [full paired results](reports/rft/RESULTS.md), [machine-readable metrics](reports/rft/metrics.json), and [the exploratory checkpoint release](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/v0.2.0). The original [experiment protocol](docs/experiment-protocol.md) and test results remain unchanged.

### Supervised scratch upgrade (separate experiment)

See [reproduction and data boundaries](docs/scratch-plus.md) and [results](reports/scratch-plus/RESULTS.md). Use the same local `chat` command for the versioned `scratch_plus_v1` bundle and the original bundles. Historical results above are unchanged.
