# Final experiment result and closeout

**Concluded at the owner's request on December 29, 2026 UTC (December 28 in California).** No further training, tuning or official-test evaluation was performed for this closeout. The accepted final artifact is the standalone phrase Transformer, `refine-1.0-1000`. Later unsuccessful iterations are retained as research evidence, not replacements.

## Accepted result

| Model | IMDb official test | SST binary official test | Equal-dataset mean |
|---|---:|---:|---:|
| Classical teacher | 91.9720% (22,993/25,000) | 79.0225% (1,439/1,821) | 85.4973% |
| **Accepted standalone Transformer** | **91.9600% (22,990/25,000)** | **79.9012% (1,455/1,821)** | **85.9306%** |
| Transformer minus teacher | −0.0120 percentage points; 3 fewer correct | +0.8786 percentage points; 16 more correct | +0.4333 percentage points |

The owner accepted this as a satisfactory practical match to the classical model. The earlier strict objective of beating the teacher on both datasets was not met; this acceptance does not rewrite the recorded outcome. These small differences do not establish formal statistical equivalence, general superiority, or a global optimum. Both official benchmarks were reused during the wider research program.

[Download the final standalone model](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/final-2026-12-29) · [Machine-readable final record](final-model.json) · [Original measured result and frozen selection](../experiments/phrase_set_transformer_v1/README.md).

## What the final model is

- **5,887,937 learned parameters**, trained from random neural weights with teacher supervision; it is not teacher-free learning.
- A phrase-token Set Transformer: 180,000 train-derived negation-aware unigram/bigram/trigram vocabulary entries, 32-dimensional embeddings, width 64, eight learned pooling queries and two Transformer encoder blocks. All known phrase IDs are retained without review truncation.
- Training transfers classical document margins and per-feature explanations into learned neural representations, then applies joint supervised refinement. The auxiliary explanation head is training-only.
- Inference needs only the fixed tokenizer, vocabulary, learned Transformer and dependencies. **No classical teacher, coefficient lookup, API, expert ensemble or dataset-ID router runs at inference.**
- It is a binary English sentiment classifier, not a generative chatbot or a neutral/mixed-sentiment classifier. Its phrase-set representation does not preserve global order beyond its local n-grams.
- The final dual-dataset choice is distinct from the earlier SST-focused v0.5.0 model. The latter's separate 82.76% SST result remains available and is not overwritten.

Accepted weights SHA-256:

```text
9e18e8e264775b777da22dbcf705dd356d87e3e98fd0c66adefb76b72fc77b1e
```

The final release repackages those exact existing weights; it does not retrain, average additional checkpoints, recalibrate thresholds or rescore tests.

## Chronology of the final research phase

This table records the actual sequence. Dates for the local continuation are December 28 California / December 29 UTC; historical runs retain their own original timestamps in the linked reports.

| Stage | Method and question | Measured outcome | Decision |
|---|---|---|---|
| Full-review distillation | Train a small hierarchical Transformer with classical supervision and full review coverage; compare matched gold replay. | IMDb 88.144% vs gold replay 86.608%. Frozen SST transfer 74.5195% vs 65.1840%. | Better IMDb learning, but weak sentence transfer. |
| Joint SFT / DPO | Mix SST roots/phrases and IMDb replay; compare matched supervised training against SFT plus a DPO term. | Validation selected DPO. Official IMDb 87.884%, SST 78.9676%, mean 83.4258%. | Improved SST but lost IMDb; did not meet the then-85% joint target. |
| Teacher audit | Evaluate the unchanged classical teacher on both official sets and reproduce its historical IMDb decisions. | IMDb 91.972%, SST 79.0225%, mean 85.4973%. All 25,000 historical IMDb decisions reproduced. | Established the exact comparator. |
| Phrase Transformer | Align the student's token representation with teacher lexical evidence; learn auxiliary explanations and margins, then refine on both datasets. | Validation selected `refine-1.0-1000`: IMDb 2,871/3,078, SST 701/872. Official tests: 91.960% / 79.9012%. | Accepted final model at project closeout; original strict both-dataset goal remained a near miss. |
| Checkpoint stability | Three fixed averages of aligned refinement weights; no new training. | All failed the stronger development gate. | No official-test access. |
| Phrase dropout | Two fixed 1,200-update continuations, dropping 10% or 25% of phrase IDs during training; average steps 600/900/1,200. | Both failed the stronger development gate. | No official-test access. |
| Common patterns / experts / compression | Five fixed 1,000-update continuations: replay control, shared synthetic patterns, two dense specialist heads, combined, and one-head compression. | Synthetic diagnostic rose 68.70% → 70.20%; no candidate improved both real development sets enough to pass. | No official-test access; preserve the previous model. |
| Closeout | Verify existing release assets, retain the accepted model and all failed iterations, publish this consolidated record. | Exact original accepted weight hash retained. | Research concluded by owner satisfaction, not because optimality was proved. |

Sources: [full-review distillation](../experiments/full_review_distillation_v2/README.md), [SST transfer](../experiments/full_review_sst_transfer_v1/README.md), [joint SFT/DPO](../experiments/joint_sft_dpo_v1/README.md), [teacher audit](../experiments/classical_teacher_joint_evaluation_v1/README.md), [phrase Transformer](../experiments/phrase_set_transformer_v1/README.md).

## Last iterations: complete development comparison

The follow-ups required **at least 2,873/3,078 IMDb and 702/872 SST** correct before any new official evaluation. The gate was not lowered after seeing failures. Starting Transformer: 2,871 IMDb / 701 SST; classical teacher: 2,863 / 693. The following numbers are **development results, not official-test results**.

| Study / candidate | IMDb correct / 3,078 | SST correct / 872 | Passed both gates? |
|---|---:|---:|---|
| Stability: strong late average | 2,869 | 701 | No |
| Stability: all strong-teacher checkpoints | 2,869 | 701 | No |
| Stability: all refinement checkpoints | 2,866 | 702 | No |
| Robustness: 10% phrase dropout | 2,867 | 703 | No |
| Robustness: 25% phrase dropout | 2,868 | 703 | No |
| Matched replay control | 2,868 | 701 | No |
| Common patterns | 2,868 | 700 | No |
| Two specialist heads | 2,867 | 703 | No |
| Patterns + specialists | 2,868 | 702 | No |
| Compressed one-head student | 2,868 | 701 | No |

### What the last study taught us

The generator authored 10,000 rule-labelled examples across direct evaluation, contrast, negation, changed expectations and irrelevant context, with 0/2/12 neutral context sentences. It retained 9,943 training examples and 2,000 held-template diagnostics after filtering. These were combinatorial weak-label examples, not independently annotated natural reviews or samples from a paid model.

| Candidate | Authored-pattern diagnostic accuracy |
|---|---:|
| Starting Transformer | 68.70% |
| Replay control | 69.00% |
| Patterns | 70.15% |
| Experts | 69.00% |
| Combined | 70.15% |
| Compressed | 70.20% |

The small synthetic gains did not transfer to both real datasets. Longer synthetic inputs were neutral-padded templates, not genuine long reviews. Synthetic diagnostic scores did not select the official-test candidate.

The specialist experiment used two dense classifier heads on one shared Transformer, initialized from the same head. It did not combine independently pretrained full Transformers. The learned gate favored the intended heads (about 0.817 SST-head weight on SST and 0.92 IMDb-head weight on IMDb), but the heads agreed on **99.3–99.9%** of predictions across measured slices. They offered little complementary behavior. Compression used the combined model selected by the frozen development rule and did not recover an advantage.

Six contradictory phrase-token classes affected 12 synthetic training rows: some different sentences became identical model inputs. Both sides were excluded. This demonstrates a representation limitation, but the small affected fraction does not establish the cause of most remaining errors. Preflight stops and the synthetic formatting correction are retained; neither led to candidate selection or official-test access.

These results support closing this specific research cycle. They do not prove that common-pattern training, larger independent experts, different representations, or other optimization methods cannot work.

Detailed evidence: [stability](../experiments/phrase_checkpoint_stability_v1/README.md), [dropout](../experiments/phrase_robustness_v1/README.md), [patterns/experts/compression](../experiments/common_pattern_experts_v1/README.md), [all 50 training-progress records](../experiments/common_pattern_experts_v1/results/training-history.csv), [routing audit](../experiments/common_pattern_experts_v1/results/routing-audit.json).

## Download and run the accepted model

Download `final-sentiment-transformer.zip` and `SHA256SUMS.txt` from the final release. Verify the archive checksum, unzip it, install PyTorch and safetensors in your environment, and run:

```bash
cd final-sentiment-transformer
python predict.py --text "An engaging story and a wonderful performance." --device cpu
```

`--device cuda` is optional on a supported installation. The bundle contains the exact accepted Safetensors, architecture configuration, tokenizer, vocabulary and standalone Python predictor. No credentials, remote inference service or teacher model are needed. Safetensors integrity and exported CPU inference were checked previously; closeout verifies identity rather than rerunning benchmark evaluation.

## Retained artifacts and scope

| Release | Contents / purpose |
|---|---|
| [Final accepted model](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/final-2026-12-29) | Small standalone handoff bundle, final result record, per-file manifest and checksum. |
| [Phrase Transformer and early follow-ups](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-phrase-set-transformer-v1) | Original selected model plus core phrase checkpoints; three stability averages; six dropout checkpoints and two dropout averages. |
| [Common patterns and experts](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-common-pattern-experts-v1) | All 15 endpoint checkpoints and five averaged candidates, inference support, generated examples and evaluation evidence. Validation-only artifacts. |
| [Joint SFT/DPO](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/experiment-joint-sft-dpo-v1) | Earlier joint adaptation weights and evidence; not the accepted final model. |
| [Historical 30-model archive](https://github.com/maxxie114/sentiment-transformer-experiment/releases/tag/archive-2026-12-27) | Original Hyperagent archival phase; later evaluation is documented separately. |

Archives overlap: copies of a selected checkpoint and its original checkpoint are not distinct trained models. Raw IMDb/SST reviews, private optimizer/recovery state and credentials are not added to the closeout bundle. Existing data/model-card provenance and licensing qualifications remain applicable; this closeout grants no new upstream rights.

The final phase used the authorized local Jetson, with no paid inference calls. This is not a retrospective billing audit of the earlier Hyperagent work. The full historical research report, successes, failures, corrections and original releases remain available. The repository remains usable; concluding research does not disable GitHub access or erase history.

[Complete chronological research book](research/CHRONOLOGICAL_RESEARCH_REPORT.md) · [Historical archive](ARCHIVE.md) · [Data card](DATA_CARD.md).
