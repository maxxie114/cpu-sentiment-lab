[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-v-rebuilding-the-student"></a>

# Part V. Rebuilding the student

## 19. The full-root L2-SP result: less drift, a small gain, worse loss

**27 Dec · 05:34 report UTC · Reused SST dev.** The first substantive result in the new window came from **recovering** the frozen eight models, not training eight more. The original execution plan and checkpoints were checked before scoring. This measured how much a preservation penalty changes an already competent decision boundary, conditional on a particular source and starting student. It did not test the same strategy at random initialization.

**Evidence:** [PR29](https://github.com/maxxie114/sentiment-transformer-experiment/pull/29) · [docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md) · [reports/full-root-penalty/report.json](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/full-root-penalty/report.json) · [src/cpu_sentiment/full_root_penalty.py](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/src/cpu_sentiment/full_root_penalty.py)

The primary quantity was the mean of the four paired differences in binary accuracy. Each row compares two **new 126-update** continuations, not a historical 24-update control. “Fixed” and “lost” count correct classifications gained and lost by L2-SP relative to its own control. All columns use the same repeatedly reused original SST development split.

| Phrase source / continuation seed | Sham | L2-SP | Difference (pp) | Fixed / lost | Final distance from seed201, sham → L2-SP |
|---|---:|---:|---:|---:|---:|
| Old / 461 | 723 (82.91%) | 727 (83.37%) | +0.459 | 4 / 0 | 1.842 → 1.035 |
| Broad / 461 | 730 (83.72%) | 731 (83.83%) | +0.115 | 1 / 0 | 1.627 → 0.931 |
| Old / 467 | 729 (83.60%) | 731 (83.83%) | +0.229 | 3 / 1 | 1.835 → 1.034 |
| Broad / 467 | 727 (83.37%) | 731 (83.83%) | +0.459 | 4 / 0 | 1.679 → 0.965 |

The net change is `(12 − 1) / (4 × 872)`. These are **not 3,488 independent observations**. The anonymous change histogram records one character per table row, in order: `+` fixed, `-` newly wrong, `0` unchanged. Of 872 sentences, 862 never changed correctness, seven improved in just one pair, one improved in two, one improved in three and one became wrong in one pair. The histogram is a post-run diagnostic, not a new endpoint.

The predeclared descriptive 95% percentile interval was **[+0.086, +0.602] pp**. All 872 normalized sentence keys were distinct. A single draw of keys was shared across the four paired differences in each of 10,000 replicates (NumPy default RNG, seed 20270103). This conditions on these fixed runs. It does not cover seed-to-seed uncertainty, prior selection using this split, or generalization to unseen reviews. The two continuation seeds and two related phrase sources share one starting model. A positive interval here is not independent confirmation.

Mean final parameter distance fell from 1.746 to 0.991. Mean cross-entropy went **up** slightly, 0.56595 → 0.56629; the accuracy gain was not accompanied by better mean log loss. Earlier shorter continuations reached 735/872. That historical figure is useful context, not a matched estimate of the effect of training longer.

- The model is a three-block, width-256, 9,610,754-parameter student with originally random weights. It inherits pretrained SST-2 DistilBERT supervision and WordPiece vocabulary. These were **not** eight fresh initializations. There is no inference ensemble.
- Each arm used one shuffled pass over the **6,047 eligible** training roots, not all SST trees, and 4,032 draws from its 756-phrase cohort. Same-source pairs shared the plan, initial model, optimizer configuration, pre-forward RNG trace and final RNG state. Across sources the texts and difficulty differ. Exact-key screens cannot exclude ancestry or upstream teacher exposure. See cohort history, metadata correction and timing qualification.
- The precise loss in the frozen code is `0.70 × smoothed root CE + 0.30 × seed201 root KL + 0.40 × gold phrase KL + b × 0.005 × ||θ − θ201||²`. Both arms compute the penalty and a zero-weight phrase teacher KL. Only `b` changes, from 0 to 1. Global clipping can change the effective task gradient. Both arms use fused AdamW, LR 0.000065 and decay 0.02. The L2-SP paper motivates the penalty, not a promised effect for SST.
- The plan inspection found concatenated shuffled permutations, **not** 16 positive and 16 negative slots per batch. Positive counts ranged from 9–25 (461) and 10–23 (467); one batch for seed 461 duplicated a slot. Each phrase still appeared five or six times. With a batch mean, the last 47 roots each have 48/47 the coefficient of a root in a full batch. Both conditions share these details.
- The inherited split builder reads reused dev rows before fit for exclusion. No new dev predictions were made until all eight endpoints were frozen. **No original SST, IMDb or Yelp test input or answer was opened** for this study. A reused-dev result cannot clear the independent evidence gate for new weights. No weights, raw data or per-row predictions accompany this report.

The public handoff used a protocol ZIP at SHA-256 `79a65405883ae47eb4770e51dd37f426ce9c86229375960266fa894d808702fd`; the eight-model freeze was `cf19e88b8bddef919e9cbb70838b33e93ea5e7a064074f1a906d35d61b7a303b`. The later study readout covered 6,976 decisions and the retained result overlay reported 71 focused tests within 217 total. The repository integration record for the readout was PR29. PR numbers here describe integration, not the order in which the experimental ideas were conceived.

## 20. Fresh seeds and bounded edits: a different source of variation

**27 Dec · 05:34–05:49 UTC · Design and train-only measurements.** The project changed direction because repeated continuations of seed 201 could be insensitive to their starting point in precisely the wrong way: the same errors survived. The new study used three genuinely fresh starts, **503, 509 and 521**. Its primary question was edits minus clean replay. Annealing minus edits was secondary. Without an annealed clean-replay arm, the design could not estimate a complete two-by-two interaction. The feasibility history also records why the initially proposed 48:48 batch did not become the production recipe.

**Evidence:** [PR28](https://github.com/maxxie114/sentiment-transformer-experiment/pull/28) · `sst-fresh-seed-feasibility.zip → README.md` · `sst-fresh-seed-prefit-v1.zip → study/DESIGN.md`

`edit_screen.py` uses train trees aligned to all 8,544 canonical text/grade roots from the approved mirrors. It retains unambiguous eligible root witnesses, recovers the original expanded split, and excludes historical internal and dev matches under normalized keys and input tokenization. The inherited split routine also reads dev labels when reconstructing its historical exclusion; no dev inference or metric was used for this screen. It found **8,534** clean → edit pairs from **2,177 distinct witnessing train roots**, at most 19 per witness. Source labels were 3,764 negative and 4,770 positive. **Edited inputs have no human label.** `edit-screen.json` is an aggregate record, including the roster commitment. A second construction in the paired probe reproduced the exact digest.

One listed noun is substituted with another member of its class. Require a locally neutral leaf at the changed position and a neutral witness for the donor word elsewhere in eligible train data. Exclude nearby protected cues, invalid article transitions, very short rows, unknown WordPieces, length changes, more than one token difference, duplicate edited keys or token sequences, and matches to the screened clean/held inventories. The edit need not be grammatical or label-preserving: e.g. a genre change can materially alter the statement. No claim of full review/family disjointness, clean teacher pretraining, general linguistic neutrality, or absence of matches to unexamined text. No original test data were consulted, even for overlap checks. Future cache generation must report sign changes and margin shifts without dropping teacher-disagreeing edits.

The original 48:48 proposal would have consumed half of the supervised slots and given each available auxiliary pair about 27.2 exposures on average. The replacement schedule below kept the labeled data and reduced that repetition.

The selected training-only edits altered the teacher's top class in **26 of 8,534 pairs (0.305%)**: 18 negative-to-positive and eight positive-to-negative. These 26 changes came from 23 witnessing training trees. No edited example has a human label. This is neither a student score nor a measure of human agreement.

For a student, the unmodified teacher logits are not the actual training targets. Although all 8,534 pairs had different raw logits, **8,086 pairs (94.75%) had exactly identical two-class soft targets** after the specified ±5 margin cap and temperature 2.5. The median absolute probability change was zero. Among all pairs, the mean absolute change was 0.00248, or 0.248 percentage points. The edited token's median projected cosine distance was 0.14175 at teacher layer 3 and 0.01645 at layer 6. The CLS medians were only 0.00407 and 0.00142. See signal diagnostic and analysis code.

The cached panel contained 74,749 inputs across 37 shards: 66,215 genuinely labeled clean inputs and 8,534 teacher-only edits. It occupied 444,995,552 private array bytes. Spot checks re-scored 1,184 rows across the shards; that was a consistency check using the same teacher, not a second teacher. All 74,749 input mappings and 1,066,211 unpadded token positions were checked. Five same-label clean-input collision groups were retained but were neither edit sources nor root-only examples. The cache writer reported 465.78 seconds of wall time and 846.76 process CPU seconds; two threads and some overlapping test work make those different measures.

### The production update schedule

Each arm traverses seven 690-update expanded passes. Every primary row appears once per pass. Append 12 unlabeled views to up to 96 labeled examples (one batch has 71 labeled rows in each pass). Each pass includes 8,280 different auxiliary indices. Each index appears six or seven times across passes. Ordering aligns batch widths by rank to limit padding. The two examples of a pair have identical token lengths. Some examples can occur in both the main stream and a replay view. A changed view also changes the observed token types in the lexical loss. This contrast does not isolate text diversity from changes in teacher targets.

For step `j` starting at zero, `w = 1` in replay and edit, `w = 1 − j/4829` in anneal. Expansion loss:

```text
(1 − 0.42w) CE_primary + 0.42w KL_primary
+ w [0.125 KL_auxiliary + feature_schedule × (context + 0.36 lexical)]
```

Only the primary examples receive smoothed CE (0.035). The two KL terms use temperature 2.5, clipped teacher margin ±5 and temperature-squared scaling. The auxiliary coefficient is fixed on the short batch. Context loss averages two projected student heads and uses all unpadded positions plus a CLS term. Lexical loss uses observed unique IDs plus 256 sampled IDs. The context/type schedule is 1.80 for passes 1–2, 0.62 for 3–4 and 0.27 thereafter. Both auxiliary views and feature heads are omitted in the final four passes over gold roots, 63 updates each, using smoothed CE alone.

The expansion and root phases started separate fused AdamW optimizers, at 0.0012 and 0.00032 respectively, with weight decay 0.045 and norm clipping at 1. Each phase had 7% warmup and a cosine fall to 19% of peak. The fixed endpoint was 4,830 + 252 = 5,082. There was no intermediate accuracy selection. Checkpoints every 230 expansion updates and 63 root updates gave 25 states per arm. CPU random-state traces bound the lexical sampling and paired updates.

## 21. Why the teacher was not a score the student could inherit

**27 Dec · 07:39 diagnostic UTC · Historical inputs and training-cache analysis, no new endpoint.** The nine-arm program was already running when a separate audit examined the gap. The teacher’s **793/872** dev score and the student parent’s **729/872** were measured on the same split, but represented different resources. The audit tested several explanations against existing evidence rather than treating all of the gap as a single distillation failure. The controls that follow address only parts of this explanation.

**Evidence:** [PR31](https://github.com/maxxie114/sentiment-transformer-experiment/pull/31) · `sst-transfer-gap-audit-v1.zip → README.md` · `lengths.json` · `lengths.py`

### Context length on the recorded development inputs

The historical KD configuration used a teacher cap of 128. The representation protocol used 64 for both sides of training. Using pinned local tokenizers on the same 872 sentences, **the maximum was 60 WordPieces including CLS and SEP; the 95th percentile was 44**. Historical teacher-at-128, teacher-at-64 and student-at-64 produced identical input IDs on all 872 rows. The two dev mirrors also agreed on the uncapped token multiset.

### Capacity: the encoder comparison is more revealing than total parameters

| Tensor-header count | DistilBERT | Student |
|---|---:|---:|
| Total | 66,955,010 | 9,610,754 |
| Word embeddings | 23,440,896 | 7,813,632 |
| All contextual encoder blocks | 42,527,232 | 1,581,312 |
| Other tensors | 986,882 | 215,810 |
| Blocks / width / heads | 6 / 768 / 12 | 3 / 256 / 4 |

The teacher is **6.97×** as large overall and has **26.89×** as many parameters inside the contextual encoder blocks. The student's 30,522-row input embedding table alone accounts for **81.30%** of its deployable parameters. Counts exclude the train-only feature head. This is a real architectural asymmetry, **not** evidence that capacity causes a specific number of lost points. Block counts are not a FLOP ratio or information-theoretic ceiling.

The teacher had language pretraining and upstream task fine-tuning. Identity of the tokenizer is a much weaker condition than identity of learned contextual representations.

Token coverage audit: of 20,469 non-special dev token occurrences, none were `[UNK]`, but 471 (2.30%) used one of **440** WordPiece IDs absent from the 66,215-row clean training roster. **312/872 sentences** contained at least one such piece. The edits added no new token types. This is corpus exposure, not a measure of teacher familiarity or an error attribution. The lexical objective can still sample those IDs, the tokens may be compositional, and no errors were stratified by these rows. The finding applies to this training roster, not every earlier continuation.

### Teacher information: the logit path is demonstrably compressed

For a binary teacher, a shared offset cancels from softmax. With margin `m = logit_positive − logit_negative`, the actual loss uses `q = sigmoid(clip(m, −5, 5) / 2.5)`. Every positive margin above 5 maps to **0.880797**; every negative margin below −5 maps to **0.119203**. Temperature changes softness but cannot recover distinctions discarded by the cap.

| Pinned training roster | Outside ±5 | Outside ±5 and agrees with gold | Teacher vs gold disagreements, any margin |
|---|---:|---:|---:|
| All 66,215 primary examples | 61,862 (93.43%) | 61,728 (93.22%) | 761 |
| 6,047 root examples (subset) | 5,792 (95.78%) | 5,784 (95.65%) | 50 |

For those 61,728 examples the **class-probability target alone** is reproducible from the human label and a fixed confidence. The gradients are not the same as ordinary smoothed CE: temperature and weighting still matter. The teacher has upstream training exposure, so those disagreement counts are not validation statistics. Clipping may help by limiting overconfidence, including on the 134 saturated examples where the teacher disagrees with gold. We have measured signal compression, **not** shown that removing the cap helps.

The first completed initialization's training logs show a separate kind of clipping: global gradient norm above 1.0 on **98.1–98.4%** of first-pass updates, **5.1–16.8%** in the seventh pass and **0.4–1.2%** in the final root phase. This scales the combined gradient, not the teacher confidence. Loss coefficients also change across passes. These rates neither demonstrate an optimizer failure nor justify disabling clipping. No study checkpoint was run forward for this audit.

## 22. Nine full trajectories: clean replay, edited views and annealing

**27 Dec · 08:55 result; 09:00 delivery UTC · Reused SST dev.** The first recovery check stopped at update 230 rather than discarding a completed arm. Seed 503 replay subsequently finished from the saved state. At 06:51 three arms were complete; by 07:35 five were complete; the sixth, seed 509 replay, closed at 07:53:45. Seed 521 annealing finished by 08:12, replay at 08:35:47 and editing at 08:53:31. Those are training milestones, not nine validation looks. The freeze and audit covered all **45,738 optimizer updates**. A pre-fit verifier, a prepublished evaluator and the result package were separate deliveries.

**Evidence:** [PR28](https://github.com/maxxie114/sentiment-transformer-experiment/pull/28), [PR30](https://github.com/maxxie114/sentiment-transformer-experiment/pull/30), [PR33](https://github.com/maxxie114/sentiment-transformer-experiment/pull/33) · `sst-nine-arm-results-v1.zip → README.md` · `evidence/report.json` · `evidence/primary-audit.json` · `evidence/timing.json`

Cells give correct predictions out of 872, accuracy and cross-entropy (lower is better). The final row gives arithmetic means across the three initializations, not an ensemble score.

| Initialization | Clean replay | Rescored edit | Edit + annealing |
|---|---:|---:|---:|
| 503 | 695 · 79.70% · 0.6816 | 690 · 79.13% · 0.6811 | 692 · 79.36% · 0.7212 |
| 509 | 694 · 79.59% · 0.6844 | 692 · 79.36% · 0.7302 | 706 · 80.96% · 0.7315 |
| 521 | 690 · 79.13% · 0.7072 | 690 · 79.13% · 0.7111 | 685 · 78.56% · 0.7951 |
| **Mean** | **79.47% · 0.6911** | **79.20% · 0.7075** | **79.63% · 0.7493** |

The highest endpoint was 706/872, or 80.96%. Neither the fresh starts nor the more elaborate objective outperformed the earlier seed-201 research candidate on this familiar split.

### Paired changes

“Fixed / lost” counts cases the first method got right and the second got wrong, then the converse. A tie in total accuracy need not mean the predictions were identical: the two seed-521 models in the primary comparison exchanged 42 errors in each direction.

| Contrast | 503: pp · fixed / lost | 509: pp · fixed / lost | 521: pp · fixed / lost | Mean pp [descriptive 95%] | Seed SD, pp |
|---|---:|---:|---:|---:|---:|
| **Primary: edit − replay** | −0.573 · 42 / 47 | −0.229 · 46 / 48 | 0.000 · 42 / 42 | **−0.268 [−1.414, +0.879]** | 0.289 |
| **Secondary: anneal − edit** | +0.229 · 41 / 39 | +1.606 · 48 / 34 | −0.573 · 42 / 47 | **+0.420 [−0.765, +1.606]** | 1.102 |

- **Editing:** 130 corrections and 137 regressions across the three pairs. Across 189 distinct sentences, at least one seed changed correctness. The edits altered decisions without a net benefit in these runs.
- **Annealing:** 131 corrections and 120 regressions. Seed 509 contributed a net **+14**, more than the entire three-seed net **+11**. Cross-entropy increased relative to the edit arm on all three seeds. The mean accuracy alone conceals this instability.
- Both contrasts reuse the same 872 rows. One common vector of normalized-sentence group draws was used per bootstrap replicate for both contrasts and all seeds (20,000 draws; NumPy default RNG 20261227). All 872 normalized keys were distinct. Percentile intervals condition on these fixed fits. They do not resample initialization seeds, correct adaptive reuse of dev or establish review-level independence. The seed SD is the sample SD of the three paired effects. No confirmatory significance claim follows.

## 23. What if confidence was assigned to the wrong sentence?

**27 Dec · 09:11 outcome; 09:16 integration record UTC · Reused SST dev.** The previous edit experiment altered the input without changing most clipped class targets. Here the intervention acted on the assignment of teacher confidence itself. A rotated control was more informative than simply turning the entire teacher off: it could retain a distribution of targets while breaking their sentence-level association. Interpret this as an experiment on an already constrained continuation, not as an estimate of the total value of all teacher information.

**Evidence:** [PR32](https://github.com/maxxie114/sentiment-transformer-experiment/pull/32), [PR34](https://github.com/maxxie114/sentiment-transformer-experiment/pull/34), [PR35](https://github.com/maxxie114/sentiment-transformer-experiment/pull/35) · `sst-confidence-control-source-v1.zip → confidence-v1/DESIGN.md` · `sst-confidence-execution-lock-v1.zip` · `sst-confidence-results-v1.zip → README.md`

Each of the three clean-replay models in the parent experiment contributed its saved state after 4,830 expansion updates. A, B, C and D for one seed share this origin, the same 6,047 genuine training roots per pass, four passes, 252 updates, optimizer settings, batch order and stochastic trace. A is the already scored gold-only endpoint. We used its original prediction cache; **it was neither retrained nor scored again**. B, C and D are new root-only branches. There is no feature loss, edited input or synthetic human label in this phase.

| Condition | Root training objective |
|---|---|
| A · replay | Original smoothed gold cross-entropy only |
| B · capped | Gold plus teacher probabilities with the original ±5 margin cap |
| C · aligned | Gold plus ordered teacher confidence assigned to each original sentence; mean matched to B by stratum |
| D · rotated | As C, but confidences shifted among roots within each stratum; same histogram and same teacher class |

B–D mix 58% smoothed gold CE and 42% temperature-scaled KL (T = 2.5). Strata separate gold class, teacher sign and token-length band. The target audit shows that C and D differed on **all 6,047 rows** after float32 conversion, with a mean absolute probability change of 0.03646. Mean matching was performed in float64. All three seeds use the **same single deterministic rotation**, not three independent randomizations. The comparison does not isolate every possible confidence transformation. B versus A changes both the teacher term and CE weighting.

### Every final endpoint

Each cell is **correct out of 872 · accuracy · log loss**. Means are across the three seeds, not an ensemble.

| Seed | A · replay | B · capped | C · aligned | D · rotated |
|---|---:|---:|---:|---:|
| 503 | 695 · 79.70% · 0.6816 | 700 · 80.28% · 0.7867 | 701 · 80.39% · 0.7287 | 695 · 79.70% · 0.7672 |
| 509 | 694 · 79.59% · 0.6844 | 695 · 79.70% · 0.7929 | 700 · 80.28% · 0.7342 | 701 · 80.39% · 0.7815 |
| 521 | 690 · 79.13% · 0.7072 | 691 · 79.24% · 0.8082 | 687 · 78.78% · 0.7517 | 691 · 79.24% · 0.8171 |
| **Mean** | **79.47% · 0.6911** | **79.74% · 0.7959** | **79.82% · 0.7382** | **79.78% · 0.7886** |

Seed columns show **fixed / newly wrong** when moving from the second condition to the first. Accuracy estimates and sample SDs are in percentage points (pp); negative log-loss change is better. Values come from the locked report, with differences computed before rounding.

| Difference | 503 | 509 | 521 | Mean pp [descriptive 95%] | Seed SD pp | Mean Δ log loss |
|---|---:|---:|---:|---:|---:|---:|
| **C − D, primary** | 8 / 2 | 10 / 11 | 8 / 12 | **+0.038 [−0.497, +0.573]** | 0.588 | −0.05044 |
| C − B | 5 / 4 | 10 / 5 | 9 / 13 | +0.076 [−0.459, +0.612] | 0.517 | −0.05777 |
| B − A | 13 / 8 | 11 / 10 | 18 / 17 | +0.268 [−0.420, +0.956] | 0.265 | +0.10487 |

The primary net changes were **+6, −1 and −4**. Of 872 unique normalized sentences, 822 never changed correctness between C and D. On 49 sentences only one of the three seed pairs changed, and one sentence changed in two pairs. None changed in the same direction at all three seeds. The net difference was 2,088 vs 2,087 correct **seed–sentence observations**, not 2,616 independent sentences.

Log loss told a more favorable but narrower story: alignment improved on rotation at every start, 0.7382 versus 0.7886 on average. Yet gold-only replay had lower loss than any of the three teacher-supervised root branches at every start. The best new count was 701/872, reached by two variants. Nine new 252-update branches and three archived replay references answered this question; they were not twelve new 5,082-step fits.

## 24. The six-block comparison and the cost of depth

**27 Dec · 09:19 launch record to 11:17 delivery UTC · Reused SST dev, paired fresh starts.** The source and pre-fit measurements preceded an actual resource failure. Seed 503 committed step 230 at 09:20:59. The original trainer exited 137; the first recovery attempt also hit the memory limit before step 460. The retained 230-step state, not an initial seed reset, was the recovery point. At 09:31 the new worker had committed step 460; it reached 2,990 at about 09:48. The three terminal completions were recorded at 10:04:52, 10:39:08 and 11:14:31 respectively. Completion evidence for a subset was never the whole-panel accuracy result.

**Evidence:** [PR36](https://github.com/maxxie114/sentiment-transformer-experiment/pull/36), [PR37](https://github.com/maxxie114/sentiment-transformer-experiment/pull/37), [PR38](https://github.com/maxxie114/sentiment-transformer-experiment/pull/38), [PR39](https://github.com/maxxie114/sentiment-transformer-experiment/pull/39) · `experiments/depth_six_v1/` · `completion-503/README.md` · `results-v1/README.md`

Each accuracy uses the same 872 dev sentences. Changes are six minus three, computed before rounding. “Fixed / lost” are paired correctness changes, not changes in confidence. Lower log loss is better.

| Seed | Three blocks | Six blocks | Change, pp | Fixed / lost | Log loss, three → six |
|---|---:|---:|---:|---:|---:|
| 503 | 695 · 79.70% | 673 · 77.18% | −2.523 | 47 / 69 | 0.6816 → 0.6419 |
| 509 | 694 · 79.59% | 697 · 79.93% | +0.344 | 49 / 46 | 0.6844 → 0.6903 |
| 521 | 690 · 79.13% | 675 · 77.41% | −1.720 | 43 / 58 | 0.7072 → 0.7225 |
| **Mean** | **79.47%** | **78.17%** | **−1.300** | **139 / 173 total** | **0.6911 → 0.6849** |

Across the three pairs, the net changes were −22, +3 and −15, or **34 fewer correct seed–sentence decisions**. They are not 2,616 independent sentences. At least one seed changed correctness on 230 distinct sentences. Two sentences improved for all three seeds; no sentence worsened for all three. The aggregate deficit came from many changes, not one common set of failures. Log loss decreased by 0.00620 on average, driven by seed 503. The other two seeds had higher log loss. This does not establish a general calibration benefit.

**Uncertainty.** The sample SD of the three paired accuracy effects is 1.479 pp. Each of 20,000 prespecified draws resampled normalized-sentence groups with replacement and used the same draw for all seed pairs (NumPy default RNG 20261229). All 872 groups were distinct. The reported percentile interval includes zero; a small positive effect cannot be excluded on this analysis. It conditions on these models and does not account for seed sampling, adaptive reuse, possible film/review clustering or prior teacher exposure. It is not a confirmatory population interval.

- Both student lineages began from random weights and used the pretrained WordPiece vocabulary and supervision from pretrained SST-2 DistilBERT. No teacher weights or trained three-block tensors were loaded into the new starts. The teacher is not an inference component. Width 256, input limit 64, data, batch plans, objectives and learning-rate schedules stayed fixed.
- Common blocks were placed at six-block positions 1, 3 and 6. Blocks 2, 4 and 5 were independently initialized, with separate dropout random streams. Teacher features at layers 3 and 6 were matched to student layers 2 and 3 of three, or 3 and 6 of six. All 25 stochastic trace prefixes per seed and terminal RNG states matched their paired replay controls. This pairs sampling and shared random draws, not hidden activations or gradients.
- Contextual parameters doubled from 1,581,312 to 3,162,624, while total deployed parameters rose from 9,610,754 to 11,192,066. Each student had 4,830 expansion updates over seven passes of 66,215 labeled inputs, with extra clean teacher-only replay, then 252 updates over four gold-only passes on 6,047 roots. No seed substitution, intermediate scoring, best-checkpoint selection or architecture-specific retuning. These are **equal-update, not equal-compute** results; extra depth also changes optimization.

A separate, exploratory coverage analysis divided the 872 dev sentences by whether every content piece appeared in the clean training roster. The three-block references were correct on 1,365/1,680 covered start–sentence decisions. Even a perfect score on the other 312 sentences at all three starts would leave those observed covered errors. Simply repairing the missing-context cases without losing or improving anything else would not have carried the observed mean to 90%. This conditional calculation is not a general performance bound.

### Recovery and compute

| Seed | Three-block segment wall, s | Six-block segment wall, s | Six-block ledger, s | Six-block process peak, MiB |
|---|---:|---:|---:|---:|
| 503 | 1,109.68 | 2,020.12 | 2,394.59 | 2,250.10 |
| 509 | 1,026.69 | 1,943.92 | 1,946.64 | 2,060.14 |
| 521 | 1,136.87 | 1,896.36 | 1,899.20 | 2,095.91 |
| Total | 3,273.24 | 5,860.40 | 6,240.43 | — |

Seed 503 had two OOM interruptions. Both open reservations (0002 and 0004) charged 180 seconds each, with **no refund**. The successful recovery used the installed jemalloc allocator and left 5.4073 seconds on the original ledger. Seeds 509 and 521 used that same process-local allocator throughout. There were no further observed memory kills. No model, optimizer, batch size, thread count, seeds or precision changed. The synthetic checks were not proof of invariance of all floating-point operations.

## 25. Residualizing the teacher’s type-specific context

**27 Dec · 11:21 diagnostic to 12:33 delivery UTC · Reused SST dev; auxiliary diagnosis training-only.** The depth result left open whether the additional teacher targets were asking for features a compact network could already predict from type identity. A training-only decomposition motivated changing what each content-token target meant rather than increasing the number of layers. The 503 state recorded at 2,760 was a planned boundary, not an accuracy-bearing checkpoint. Seed 503 finished at 11:46:12, seed 509 at 12:05:47 and the final worker at 12:29:09. This was another 15,246 task updates, not a cumulative continuation of the deeper models.

**Evidence:** [PR40](https://github.com/maxxie114/sentiment-transformer-experiment/pull/40), [PR41](https://github.com/maxxie114/sentiment-transformer-experiment/pull/41), [PR42](https://github.com/maxxie114/sentiment-transformer-experiment/pull/42) · `experiments/type_context_v1/` · `training-503-509/README.md` · `results-v1/README.md`

Every row compares two three-block, width-256, randomly initialized students with the same seed-specific starting tensors, batch plan, random streams and learning rates. They use a pretrained WordPiece vocabulary and training supervision from a pretrained SST-2 DistilBERT. Neither student needs the teacher at inference. No learned control tensors initialized a treatment. Only the three new endpoints were scored; the existing replay predictions were reused by hash.

| Seed | Replay | Type-context | Δ pp | Corrected / newly wrong | Log loss: replay → treatment |
|---|---:|---:|---:|---:|---:|
| 503 | 695/872 · 79.70% | 702/872 · 80.50% | +0.803 | 46 / 39 | 0.6816 → 0.6705 |
| 509 | 694/872 · 79.59% | 685/872 · 78.56% | −1.032 | 40 / 49 | 0.6844 → 0.7495 |
| 521 | 690/872 · 79.13% | 686/872 · 78.67% | −0.459 | 36 / 40 | 0.7072 → 0.7548 |
| **Mean** | **79.47%** | **79.24%** | **−0.229** | **122 / 128 total** | **0.6911 → 0.7249** |

Net changes were +7, −9 and −4, giving 2,073 versus 2,079 correct seed–sentence decisions. The 2,616 decisions per condition are **not independent sentences**. At least one seed changed correctness on 183 of the 872 sentences. Only two sentences changed from wrong to right for all three seeds, and one changed the other way for all three. The mean log-loss change was +0.03386.

The primary estimate is the arithmetic mean of paired `context − replay` accuracy differences. Their sample SD was 0.939 pp. The prespecified percentile interval used 20,000 shared draws over normalized-sentence groups with NumPy RNG seed 20261230. All 872 keys were distinct. It conditions on the fitted models and does not address model selection across earlier experiments, seed sampling, upstream exposure or possible clustering by film or review. The earlier controls and earlier development findings were known before designing this study.

For each non-special content occurrence, let `u` be its unit projected layer-3 teacher vector, `S[w]` the sum of such vectors for its token ID, and `n[w]` that ID’s count. Training used `u − 0.90 × S[w] / (n[w] + 16)` in the inherited cosine loss. The fitted table used all 745,920 content occurrences from 66,215 genuine clean training rows, with no dev labels or tokens used to fit the table. The teacher’s class logits and upper-layer targets, lexical supervision, boundary tokens, model, optimizer and final gold-only phase stayed unchanged. The change perturbed decisions, but the high train-only lookup cosine did **not** translate into a reliable gain from subtracting the mean. Removing useful lexical evidence is one possible explanation; it was not isolated as a cause.

The post hoc coverage split did not localize all errors to missing contexts: 51 of the 83 sentences missed by every one of these six endpoints were in the covered group. A token being present somewhere in training is a weak form of contextual knowledge. That observation motivated the next investigation.
