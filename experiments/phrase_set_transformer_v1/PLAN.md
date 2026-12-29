# Beat the classical teacher on BOTH datasets, with a standalone Transformer

Plan fixed before training, December 29, 2026 UTC.

## User requirements and success rule

The user clarified that an average improvement is insufficient. The candidate must outperform the frozen classical teacher on both official reused benchmarks: IMDb >22,993/25,000 (91.972%) and SST >1,439/1,821 (79.0225%). Its inference must be a standalone Transformer. No classical predictor, hybrid residual, ensemble, teacher API, or dataset-dependent routing is allowed. Teacher supervision during training is allowed. Existing released models remain unchanged; an unsuccessful experiment is not promoted as a replacement.

## Evidence and hypothesis

The latest student won over the parent on SST but achieved only 87.884% IMDb versus the teacher's 91.972%. On validation, the teacher alone gets 186 IMDb reviews correct, the joint student alone 79. Of 2,211 reviews with teacher absolute margin >=2, the teacher gets 2,172 correct and the student 2,138. The gap is therefore not only low-confidence decision noise. Joint SFT and DPO changed the objective without fully transferring the teacher's lexical capability. DPO's small validation advantage also came with worse log loss.

The teacher uses 180,000 negation-aware word unigrams, bigrams and trigrams. The previous Transformer instead learned from a 30,522-entry WordPiece vocabulary. This motivates testing a better-aligned input representation; it does not prove tokenization is the cause. Earlier lexical-sharing experiments used pretrained WordPiece bases on SST, a different setup, and did not establish robust wins.

## Proposed student

A random-initialized phrase-token attention classifier inspired by [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html). The tokenizer emits unique word/phrase IDs using the existing train-derived vocabulary and fixed negation rules. No teacher coefficient, Naive Bayes scale, probability or prediction is an inference input. Every known phrase ID is retained; there is no length truncation.

Learned 32-dimensional phrase embeddings project to width 64. Eight learned attention queries read all phrase tokens; two Transformer encoder blocks model interactions among the summaries. A neural classification head produces the only score. Generic phrase-count features expose set cardinality. There is no additive classical/linear-score bypass. This is a set-attention Transformer over phrases, not the previous sequential WordPiece architecture. It does not retain global word order beyond the local n-grams.

Teacher explanation supervision is training-only: an auxiliary head learns per-phrase coefficient, NB scale, contribution and scale-squared targets, standardized over the training vocabulary. This transfers rare-phrase evidence through gradient training from random weights. No teacher arrays are copied into neural parameters or packaged for inference; the auxiliary head is removed from the exported predictor. Document-level distillation learns the teacher's score on real training and unlabeled reviews, then supervised refinement tries to correct its mistakes.

## Stages and bounded resource use

1. Build audited phrase-ID caches from the same excluded/deduplicated IMDb gold and unlabeled pool and SST training roots/phrases. Keep original development partitions separate. Teacher test text is used only for the already-established contamination screen; test labels never train or select candidates.
2. Warm the phrase embeddings/auxiliary head for 2,000 batches of 2,048 vocabulary entries. Train only auxiliary regression; random model initialization is retained elsewhere.
3. Distill full document scores for 4,000 logical updates, checking both development sets every 500. Same fixed 50/50 domain loss weighting, half SST roots/phrases and half IMDb gold/pseudo reviews. Retain the best imitation checkpoint by minimum per-domain teacher agreement, then mean margin MSE, then earlier step.
4. Proceed to supervised refinement only if imitation reaches >=98% teacher agreement on IMDb and >=97% on SST and loses no more than 0.5 percentage points of teacher accuracy on either development set. A failed screen stops before official test scoring.
5. Two prespecified refinement strengths from the same imitation checkpoint: teacher MSE weights 0.25 and 1.0, plus domain-balanced supervised BCE (soft teacher BCE on unlabeled slots), 1,500 updates each. This tests preservation pressure. All updates and checkpoints are retained; no PPO/GRPO/DPO expansion or paid APIs.
6. Nominate only a checkpoint that strictly beats the teacher on BOTH development sets (teacher IMDb 2,863/3,078; SST 693/872). Rank eligible candidates by the smaller per-domain accuracy improvement, then mean accuracy, then lower mean loss, then earlier step. No eligible candidate means no final test and no replacement.
7. Freeze one nominee and score the official tests once. Independently recount both results. Claim success only if both strict official-test thresholds pass. Passing development cannot guarantee this; failure is reported honestly, without changing thresholds or selecting a different test-scored checkpoint.

Local Jetson GPU only, two CPU threads, a 30% CUDA allocation ceiling, and a two-hour ceiling for this run. No purchases or external paid inference. This is one seed and reused research benchmarks, not fresh independent evidence. Teacher history and its original IMDb overlap are inherited and disclosed. No new pretrained neural teacher is introduced in this experiment.
