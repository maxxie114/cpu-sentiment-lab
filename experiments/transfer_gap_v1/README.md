# Where the SST teacher–student gap comes from, and what we can test

**The pretrained teacher is not the 84% model.** The project recorded **793/872 (90.94%)** for a frozen, SST-2-fine-tuned DistilBERT on original binary SST development sentences. **Seed201**, the starting student for many earlier experiments, recorded **729/872 (83.60%)** on that same, repeatedly reused split. That is **64 net correct classifications, or 7.34 percentage points**, not a list of 64 errors the teacher would necessarily fix.

**Two new findings narrow the investigation.** The teacher's longer context window truncated **zero** additional examples on this split. By contrast, the current binary loss maps **61,862 of 66,215 training inputs** to just two teacher probability vectors. That is demonstrable loss of teacher confidence information; it is not a demonstrated cause of the accuracy gap. A controlled test below asks whether matching the right confidence to the right sentence actually helps.

This is a diagnostic, not a model release, a new accuracy measurement or a change to the active nine-arm comparison. No original SST, IMDb or Yelp test examples or answers were opened. No current-study dev predictions, hidden states or intermediate accuracies were computed. The input-only length audit used the already reused dev texts, ignoring polarity; the fine-grained mirror's neutral indicator was used to reproduce binary membership. The previous test figures below are **published historical summaries**, not new test evaluations.

## 1. Separate the teacher, the parent checkpoint and the endpoint

| Model | Original binary SST dev | What it represents |
|---|---:|---|
| [Pretrained DistilBERT SST-2 teacher](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/reports/kd/teacher-dev.json) | 793/872, 90.94% | External task-fine-tuned model, not the student's initial weights |
| [Seed201](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/docs/research/SST_RDROP_RESULTS.md#L16) | 729/872, 83.60% | Already-trained student; also used as a frozen self-anchor |
| [Symmetric source screen, broad/467](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md) | 735/872, 84.29% | Best of those four exploratory continuations; 58 net correct behind the teacher |
| [Full-root matched study](https://pub.hyperagent.com/api/published/pbf01MATZKN0G_8KDVPG4T97366652/sst-full-root-pr27-source-results.zip) | 731/872, 83.83% | Highest of those eight endpoints; 62 net correct behind the teacher |

The [historical project README](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/README.md#L17-L27) separately reports **92.26%** for the teacher and **82.76%** for the v0.5 deployment student on the previously used original test. Neither number belongs to seed201 or to the current nine arms. Do not subtract a student dev score from a teacher test score. The older 1.31M scratch model also used a different tokenizer and cap; it is not the three-layer student audited here.

The full-root implementation used **70% smoothed gold CE + 30% seed201 self-anchor KL** on roots, plus gold-phrase KL and a **zero-weight** external phrase-teacher term. Its L2-SP penalty pulled toward seed201. It was a retention experiment, not a fresh transfer of all the teacher's knowledge. The new [nine-arm protocol](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) instead starts from three new random initializations. The teacher supervises training; it is not an inference ensemble.

## 2. Measured bottlenecks versus hypotheses

### Context length: ruled out as a direct explanation on this split

The [historical KD configuration](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/configs/kd-prespecified.json) used a teacher cap of 128. The [representation protocol](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/docs/repr/PROTOCOL.md#L9) used 64 for both sides of training. Using pinned local tokenizers on the same 872 sentences, **the maximum was 60 WordPieces including CLS and SEP; the 95th percentile was 44**. Historical teacher-at-128, teacher-at-64 and student-at-64 produced identical input IDs on all 872 rows. The two dev mirrors also agreed on the uncapped token multiset. [Measurement](lengths.json) · [Code](lengths.py)

For a fixed classifier with unchanged behavior on identical inputs, changing only the cap can change predictions on at most the fraction of rows whose tokens differ: here **0/872**. This is not a bound on the effects of retraining, a change in architecture or other corpora. Only seven primary training rows even reached length 64 after capping; the stored lengths alone cannot distinguish exactly-full from truncated. Expanding the input cap alone is not the next experiment.

### Capacity: the encoder comparison is more revealing than total parameters

| Tensor-header count | DistilBERT | Student |
|---|---:|---:|
| Total | 66,955,010 | 9,610,754 |
| Word embeddings | 23,440,896 | 7,813,632 |
| All contextual encoder blocks | 42,527,232 | 1,581,312 |
| Other tensors | 986,882 | 215,810 |
| Blocks / width / heads | 6 / 768 / 12 | 3 / 256 / 4 |

The teacher is **6.97×** as large overall and has **26.89×** as many parameters inside the contextual encoder blocks. The student's 30,522-row input embedding table alone accounts for **81.30%** of its deployable parameters. Counts exclude the train-only feature head. This is a real architectural asymmetry, **not** evidence that capacity causes a specific number of lost points. Block counts are not a FLOP ratio or information-theoretic ceiling. [Pinned teacher configuration](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/blob/714eb0fa89d2f80546fda750413ed43d93601a13/config.json) · [Student implementation](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/src/cpu_sentiment/repr_model.py#L12-L42) · [Header audit](signal-audit.json)

### Pretraining: knowing a token ID is different from having learned its contexts

The teacher arrived pretrained and already fine-tuned on SST-2. The student's token vectors, positional vectors and encoder weights start randomly. It inherits the WordPiece vocabulary and teacher knowledge through logits, projected contextual states and projected lexical features, **not** through copied teacher layers. The exact contribution of pretraining cannot be separated from capacity, upstream exposure and optimization by these historical comparisons.

[Token coverage audit](coverage.json): of 20,469 non-special dev token occurrences, none were `[UNK]`, but 471 (2.30%) used one of **440** WordPiece IDs absent from the 66,215-row clean training roster. **312/872 sentences** contained at least one such piece. The edits added no new token types. This is corpus exposure, not a measure of teacher familiarity or an error attribution. The lexical objective can still sample those IDs, the tokens may be compositional, and no errors were stratified by these rows. The finding applies to this training roster, not every earlier continuation.

### Teacher information: the logit path is demonstrably compressed

For a binary teacher, a shared offset cancels from softmax. With margin `m = logit_positive − logit_negative`, the [actual loss](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/src/cpu_sentiment/repr_model.py#L61-L67) uses `q = sigmoid(clip(m, −5, 5) / 2.5)`. Every positive margin above 5 maps to **0.880797**; every negative margin below −5 maps to **0.119203**. Temperature changes softness but cannot recover distinctions discarded by the cap.

| Pinned training roster | Outside ±5 | Outside ±5 and agrees with gold | Teacher vs gold disagreements, any margin |
|---|---:|---:|---:|
| All 66,215 primary examples | 61,862 (93.43%) | 61,728 (93.22%) | 761 |
| 6,047 root examples (subset) | 5,792 (95.78%) | 5,784 (95.65%) | 50 |

For those 61,728 examples the **class-probability target alone** is reproducible from the human label and a fixed confidence. The gradients are not the same as ordinary smoothed CE: temperature and weighting still matter. The teacher has upstream training exposure, so those disagreement counts are not validation statistics. Clipping may help by limiting overconfidence, including on the 134 saturated examples where the teacher disagrees with gold. We have measured signal compression, **not** shown that removing the cap helps. [Code and measurements](signal_audit.py) · [Aggregate data](signal-audit.json)

Among 8,534 edited pairs, none had identical raw logit margins, yet **8,086 (94.75%)** had identical margins after clipping. The teacher switched class only 26 times. Edits still change representations: the [pre-fit cache audit](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip) found median projected cosine distance at the edited piece of 0.142 in teacher layer 3 and 0.016 in layer 6. The contextual path uses two projected 96-dimensional targets from 768-wide teacher states. It does not transfer every hidden dimension, attention relation or pretraining objective. The compression ratio does not tell us how much sentiment information survives.

### Optimization: pressure changes sharply by phase

During the first 4,830 updates, clean replay and edit use 0.58 primary CE plus 0.42 primary KL, auxiliary KL, projected contextual matching and a lexical term. The annealed arm reduces the teacher contribution linearly. All arms then reset AdamW and use **252 gold-only updates**. A phase transition could change or erase some transfer, but there is no intermediate dev evaluation to establish that.

The [first completed initialization's training logs](phase.json) show a different type of clipping: global gradient norm above 1.0 on **98.1–98.4%** of first-pass updates, **5.1–16.8%** in the seventh pass and **0.4–1.2%** in the final root phase. This scales the combined gradient, not the teacher confidence. Loss coefficients also change across passes. These rates neither demonstrate an optimizer failure nor justify disabling clipping. No study checkpoint was run forward for this audit.

### Earlier controls do not establish automatic transfer

From [historical representation dev records](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/reports/repr/dev.json), seed 17 obtained 673/872 with CE, 680 with logits and 699 with features plus logits. Seed 29 tied at 688/872 for CE and features. Checkpoint selection differed by internal performance. The [previous teacher-root ablation](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/docs/research/SST_TEACHER_ROOT_ABLATION.md) scored 726/872 twice against 731 and 727 for frozen-student targets. Neither comparison isolates the margin cap. These results make “just increase teacher weight” a poor default. They do not prove the teacher is unhelpful.

## 3. Decision: test whether sentence-specific confidence matters

**First finish the existing nine arms unchanged.** The next comparison should reuse the three preselected clean-replay states at step 4,830 in a separate study, after the current lock and report are complete. No choice of starting state depends on new scores. These are new continuations, not a reinterpretation of the original final-only endpoints.

1. **A: gold-only.** Use the already completed clean-replay final endpoints as the historical reference for the same 252 root updates. Do not refit A. Recheck hashes, plans, schedules and RNG before using it.
2. **B: capped teacher.** Match the root phase and mix 0.58 smoothed CE with 0.42 temperature-squared KL under the original ±5 cap.
3. **C: aligned confidence.** Same objective and temperature, but retain the within-group ranking of raw absolute teacher margins. Within each group of gold class × teacher sign × length (≤16, 17–32, 33–64), solve a monotone scaling so the group's **mean winning-class probability** equals B's. Keep ties separate. This restores variation without raising mean confidence. It is not a calibrated probability estimate.
4. **D: rotated confidence.** Same as C, but rotate the confidence values by a fixed seeded cycle within each group. Teacher sign, gold class, length band and the entire within-group confidence histogram are unchanged. Do not use the auxiliary labels of edited rows; this experiment uses only real root labels.

**Primary: C − D**, the value of assigning confidence to the corresponding sentence rather than the same group of sentences at random. **Secondary: C − B** tests the practical change in target shape; **B − A** tests retaining teacher KL through consolidation, not solely a target swap. Three seeds, three new branches per seed, 252 matched updates each: **2,268 additional updates**. Use the same dropout, fresh root optimizer, learning-rate schedule, batches and final-only evaluation; freeze all new branches first. Report each seed, corrected/newly wrong counts, mean accuracy difference, cross-entropy and shared group-bootstrap intervals. No promotion on reused dev.

[Train-only feasibility](contrast.json) · [Target construction](root_contrast.py). All 6,047 rows can be rotated in 12 non-singleton strata. Ordered and rotated targets differ for every row in float32, with mean absolute positive-probability difference **0.03646**. Maximum group-mean mismatch to the capped reference was `3.33e−16` in float64. The targets are already softened; do **not** pass them through the old clipping function again. These are target diagnostics, not training results. A single fixed rotation is a control, not a population randomization test.

If C improves over D but not B, the alignment carries some signal without improving the deployed recipe. If both contrasts are negligible or inconsistent, do not keep tuning the cap. The next larger comparison should vary contextual capacity (e.g. three versus six 256-wide blocks) while holding the WordPiece table, objective, matched inputs and seeds fixed; report additional compute, and control the intermediate-layer matching rule. Such a test can identify an architectural effect at equal exposure, **not** the effect of upstream pretraining. Separately, broader authorized **train-only** context under a paired, equal-budget replay control would test exposure without replacing the randomly initialized student with a pretrained model. No extra corpus acquisition is part of this audit.

## Reproduction and boundaries

This folder is a standalone diagnostic supplement, not a modification of the pinned execution tree. `python -m pytest -q -p no:cacheprovider test_transfer_audit.py` runs the synthetic tests with NumPy and pytest. The original runs used Python 3.9.25, PyTorch 2.5.1+cpu, NumPy 2.0.2, Transformers 4.48.3, Tokenizers 0.21.0 and pytest 8.3.5. The measurements require local authorized assets whose identities are pinned in the scripts. All JSON files are aggregates. Scripts refuse to replace an output file; choose new outputs when reproducing.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python lengths.py --data "$SST" --teacher "$TEACHER" --out new-lengths.json
python context_coverage.py --sst "$SST" --teacher "$TEACHER" --cache "$CACHE" --out new-coverage.json
python signal_audit.py --cache "$CACHE" --teacher "$TEACHER/model.safetensors" --student "$SEED201/model.safetensors" --out new-signal.json
python phase_audit.py --run "$RUN" --out new-phase.json
python root_contrast.py --cache "$CACHE" --out new-contrast.json
```

No external model API, test inference or new accuracy claim. The user’s original test results, existing recommendation and independent evaluation nominee are unchanged. Neither the dev comparison nor this diagnostic meets the evidence requirement for a new weights release.
