[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-viii-teaching-a-compact-model"></a>

# Part VIII. Teaching a compact model

The next branch used a different notion of “teacher.” Earlier it meant a pretrained neural model already fine-tuned on SST-2, or sometimes an already trained student used as an anchor. Here it meant a small supervised **lexical classifier newly fitted on authorized training inputs**. There was no need to copy its coefficients into the Transformer or deploy an ensemble. The feasibility question was whether both methods made sufficiently different errors, followed by the harder question of whether a standalone student could learn from that difference.

## 42. Lexical complementarity preceded transfer

**27 Dec · 15:21–15:26 UTC · Sparse fits and cached students on omitted training roots.** A fixed probability average is a diagnostic of available complementarity, not a solution to a standalone-inference requirement. The count-based models and the Transformer saw matched training rows in the principal comparison. The full-purge sensitivity fits were a different population of fits. The combined study reported 18 fits; do not treat all 18 as different nominated endpoints.

**Evidence:** [PR63](https://github.com/maxxie114/sentiment-transformer-experiment/pull/63) · `experiments/training_lexical_complement_v1/prefit/` · `results/README.md` · `nb-complement/linear.py`

| Method | Correct / decisions | Agreement | Mean log loss |
|---|---:|---:|---:|
| Cached compact student | 9,747 / 12,094 | 80.594% | 0.52079 |
| Plain lexical classifier | 5,066 / 6,047 | 83.777% | 0.38152 |
| Log-count-ratio lexical classifier | 5,068 / 6,047 | 83.810% | 0.37065 |
| Student + plain, equal weights | 9,979 / 12,094 | 82.512% | 0.37984 |
| Student + ratio, equal weights | 10,008 / 12,094 | 82.752% | 0.37842 |

Each lexical classifier predicts once per root. The student and each average have two decisions per root, one per start. The same lexical probability enters each average. No pooling across starts. For lexical-versus-student switches, the one lexical decision is compared to each student separately; it is not a second independent lexical fit.

| Left minus right | Left-only / right-only correct | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Ratio average − student (primary)** | 395 / 134 | +2.158 pp | [+1.745, +2.563] | −0.14237 |
| Ratio lexical − plain lexical | 261 / 259 | +0.033 pp | [−0.695, +0.777] | −0.01088 |
| Plain average − student | 328 / 96 | +1.918 pp | [+1.563, +2.274] | −0.14094 |
| Ratio average − plain average | 171 / 142 | +0.240 pp | [−0.074, +0.562] | −0.00142 |
| Ratio lexical − student | 1,032 / 643 | +3.216 pp | [+2.365, +4.076] | −0.15014 |
| Plain lexical − student | 1,065 / 680 | +3.183 pp | [+2.315, +4.068] | −0.13926 |

The ratio probability average improved on the student at both starts and in all five folds. As a practical classifier the lexical model alone did better than the average. This is why the next step in the chronology was not to rename the blend a Transformer.

### Residual-overlap sensitivity

The primary comparison uses exactly the PR55 `matched_block` memberships. These remove 40,364 of 40,370 fold–phrase incidences: exact contained non-root inputs of at least four content WordPieces. The six unmatched incidences are distributed 0, 2, 2, 1, 1. Using the PR53 complete purge **on the lexical side only** yielded 5,069/6,047 for ratio and 5,066/6,047 for plain. The ratio average changed three decisions, reaching 10,011/12,094 and **+2.183 pp** versus the same student [+1.769, +2.588]. The plain average changed one, reaching 9,980/12,094. Fold zero was reused by fit-index digest rather than refit.

All required conditions passed: at least +1.00 pp, positive direction on both starts and at least four folds (observed five), lower log loss, more correct than the plain average, and positive lexical-side purge sensitivity. Passing this heuristic is not a statistical decision about deployment. The most useful follow-up is a prospectively controlled **single-student transfer** test against both ordinary training and a matched sham. Auxiliary targets must be built from permitted fit data only, never from an omitted root's true label or a model that trained on it. Do not use any inference-time blend in the student evaluation.

## 43. First nested distillation from a lexical teacher

**27 Dec · 15:29 design; 15:34 result UTC · Five inner lexical teachers; one outer training fold.** If a teacher predicts examples it trained on, a student may inherit little more than an encoded answer key. Cross-fitting withholds the receiving group from the teacher used to predict it. The pilot nested this inside the outer study fit: each training row could receive an out-of-group soft probability, while the outer query remained outside both the teacher and the student fit. Only the student was needed for inference. The ordinary model and the rotated-target arm answered two different counterfactual questions.

**Evidence:** [PR64](https://github.com/maxxie114/sentiment-transformer-experiment/pull/64), [PR65](https://github.com/maxxie114/sentiment-transformer-experiment/pull/65) · `experiments/nested_lexical_student_v1/prefit/` · `results/README.md` · `nested-student/components.py` · `nested-student/transfer.py`

| Standalone student training | Seed 601 correct | Seed 607 correct | Total / 2,350 | Agreement | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Aligned lexical targets | 939 | 949 | 1,888 | 80.340% | 0.43361 |
| Rotated lexical targets | 915 | 937 | 1,852 | 78.809% | 0.47187 |
| Ordinary training, cached | 911 | 933 | 1,844 | 78.468% | 0.58080 |

| Left minus right | Correct only on left / right | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Aligned − rotated (primary)** | 125 / 89 | +1.532 pp | [+0.170, +2.851] | −0.03826 |
| Aligned − ordinary | 116 / 72 | +1.872 pp | [+0.681, +3.064] | −0.14719 |
| Rotated − ordinary | 84 / 76 | +0.340 pp | [−0.766, +1.447] | −0.10893 |

The aligned condition gained 24 and 12 correct decisions against rotation, and 28 and 16 against ordinary training. The pre-fit rule required a strict gain over both alternatives on both starts, at least 24 net correct out of 2,350 over each in aggregate, and no worse pooled log loss. The observed net gains were 36 and 44. The rotated comparison also reduced loss relative to ordinary training; the full reduction cannot be attributed to sentence-specific alignment alone.

The intervals are percentile descriptions from 20,000 paired draws of roots with replacement, retaining both starts and all policies together (NumPy default RNG 20270109). Independent numerical convolution of the joint changes gave the same endpoints except for the primary upper limit, one net decision higher (+2.894 rather than +2.851 pp). The prespecified seeded interval is reported. These intervals condition on these particular fits and roots: they do not incorporate variation across folds, training runs, related reviews or prior adaptive research. Both gains describe a pilot, not a population guarantee.

### How the training signal was isolated

1. **Outer exclusion.** Use the original PR54 student roster for fold 0. It was the sole matched-block roster identical to the PR53 complete containment purge. The 56,863 fit examples exclude all 1,175 query roots and all qualifying contained non-roots. Example order, lengths and labels are fixed. Query content had been used only to form the outer exclusion. No query labels or prior outer model scores were used as training targets.
2. **Nested supervision.** Reusing lexical margins from previous outer folds could import information from the current evaluation fold. Instead, group the actual fit rows by transitive links: one complete input with at least four content WordPieces occurring within another, or identical sorted content multisets. Independent trie/slice and graph/union-find implementations agreed. The 146,750 directed containment links and 26 bag links yielded 18,611 components, largest 182 rows. These are exact token rules, not proof of common ancestry. Shorter spans, paraphrases and shared reviews can remain.
3. **Fresh fits.** Assign whole components to five balanced inner folds. For each, fit the fixed log-count-ratio logistic learner on the other four with a new fit-only unigram and ordered-bigram vocabulary. Each soft target therefore comes from a learner that saw neither that row nor another member of its identified component. No teacher was trained on the outer query roots. Each of the 56,863 fit rows got exactly one probability. Two solvers agreed on all hard signs, maximum absolute margin difference below 1.61 × 10⁻⁶. In a synthetic regression test, flipping a held inner fold’s labels left that fold’s aligned scores bitwise unchanged.
4. **Matched assignment.** The positive target was `0.65 × (0.965 y + 0.0175) + 0.35 × p`, for binary training label `y` and inner lexical probability `p`. The control rotated `p` within the same inner fold, root/phrase role, exact length and training label. It preserved each stratum's probability multiset and the exclusion of the receiving row. Across 1,066 strata, 56,758 slots changed probability by more than 10⁻⁵; mean absolute change was 0.24055. 97 singleton strata were immovable. Alignment changes which example receives which confidence, not the overall soft-target distribution in a stratum. Batch effects and correlated text remain possible.
5. **Single-model scoring.** All four fresh students started from the original two pristine random draws. Initial identities, four training passes, minibatches and the midpoint and terminal mask, label, learning-rate and dropout traces matched the archived unweighted controls. Target commitments were checked separately. No family weighting, spelling feature, teacher embedding or lexical side-channel was used. All four endpoints were jointly frozen before scoring, and the two old controls were read from their original receipts, never rerun.

Five lexical fits took 23.14 summed wall seconds. The four new students completed 4,752 updates and 12 reservations. The readout checked 4,700 new and 2,350 cached decisions. These are counts of decisions, not counts of independently sampled sentences.

## 44. Replication on the other four folds

**27 Dec · 15:38 changeover; 16:09 outcome; 16:11 delivery UTC · Four omitted training cohorts, two starts each.** This was the most consistent positive result of the late compact-student program. It is important to keep its denominator intact. Fold 0, which had generated the decision to continue, was not added to the four-fold replication statistic. There were **20 fresh inner teachers, 227,770 supervision slots, 24 new students, 28,536 optimizer updates and 72 closed reservations**. The 9,744 decisions per policy were made on 4,872 distinct training roots with two starts. Control predictions were not used to select a preferred start.

**Evidence:** [PR66](https://github.com/maxxie114/sentiment-transformer-experiment/pull/66), [PR67](https://github.com/maxxie114/sentiment-transformer-experiment/pull/67) · `experiments/nested_lexical_replication_v1/prefit/` · `results/README.md` · `nr-code/replicate.py` · `nr-code/rep_eval.py`

Each of the 4,872 distinct training sentences was omitted from the folds that predicted it. Each policy was evaluated at two fixed starts (601 and 607). The denominator of 9,744 counts **paired decisions**, not independent sentences. Each model was scored once on its own query fold.

| Training policy | 601 correct / 4,872 | 607 correct / 4,872 | Total / 9,744 | Accuracy | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Aligned lexical targets | 4,009 | 4,045 | 8,054 | 82.656% | 0.39484 |
| Rotated lexical targets | 3,941 | 3,974 | 7,915 | 81.229% | 0.43719 |
| Ordinary training | 3,952 | 4,001 | 7,953 | 81.619% | 0.49173 |

| Left minus right | Correct only on left / right | Δ accuracy | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Aligned − rotated (primary)** | 426 / 287 | +1.427 pp | [+0.842, +2.011] | −0.04235 |
| Aligned − ordinary | 384 / 283 | +1.037 pp | [+0.482, +1.580] | −0.09689 |
| Rotated − ordinary | 303 / 341 | −0.390 pp | [−0.903, +0.133] | −0.05454 |

The primary comparison asks whether assigning each row its own lexical probability mattered beyond assigning a different row's probability from the same stratum. The ordinary comparison measures the gain relative to the unmodified recipe. The rotated condition reduced log loss but did not improve accuracy over ordinary training. Some of the loss reduction could reflect the changed target distribution rather than alignment alone. The rotated control is not a competing deployment candidate.

| Outer fold | Roots | Aligned 601 / 607 | Rotated 601 / 607 | Ordinary 601 / 607 | Aligned − rotated | Aligned − ordinary |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,244 | 1,005 / 1,019 | 993 / 1,001 | 997 / 1,016 | +1.206 pp | +0.442 pp |
| 2 | 1,205 | 996 / 999 | 975 / 982 | 994 / 979 | +1.577 pp | +0.913 pp |
| 3 | 1,209 | 986 / 1,002 | 963 / 973 | 964 / 989 | +2.151 pp | +1.447 pp |
| 4 | 1,214 | 1,022 / 1,025 | 1,010 / 1,018 | 997 / 1,017 | +0.783 pp | +1.359 pp |

### Prespecified replication decision

| Requirement | Observed | Decision |
|---|---|---|
| More correct at both pooled starts against each control | +68 and +71 vs rotated; +57 and +44 vs ordinary | Pass |
| At least +1.00 pp against each control (98 net decisions) | +139 and +101 | Pass |
| Pooled log loss no worse than either control | Lower than both | Pass |
| Positive in at least three folds against each control | Four of four for both | Pass |

The +1.00 pp criterion concerns the observed pooled change. Both descriptive intervals include improvements below one point. In particular, a gain of 101 rather than 98 is not strong evidence that the underlying improvement necessarily exceeds one point. The next question is whether the intervention generalizes beyond these compact, repeatedly studied training folds. This result alone cannot support a 90% claim.

1. **Fresh outer fits.** Folds 1–4 were used, with 1,175 fold-0 pilot roots excluded from evaluation, not from all training rosters. The pilot was not pooled into the result. The earlier matched-block rosters retained 2, 2, 1 and 1 qualifying phrase incidences. We removed those six before learning, checked each fully purged PR53 membership, then trained fresh ordinary controls on the same slots. There was no historical control inference or reuse of old decisions.
2. **Inner teachers.** The pilot design and ordered-bigram solver were unchanged. Each of the four distinct fit rosters was divided into five new inner folds by connected components of qualifying complete token containment (at least four WordPieces) and equal token multisets. A linear classifier for a given component was fitted entirely on the other inner folds, including its vocabulary and class statistics. An independent span search and graph algorithm checked the partitions. There were 20 inner fits and 227,770 target assignments across the four rosters, not 227,770 independent examples. Both solvers agreed on every hard sign, maximum margin gap below 2.39 × 10⁻⁶.
3. **Target assignment.** For training label `y` and omitted-component lexical probability `p`, the aligned positive target was `0.65 × (0.965 y + 0.0175) + 0.35 × p`. Rotation retained the probability multiset within each inner fold, true training label, root/phrase role and exact length. It reassigned confidence to different examples, without crossing inner folds. A total of 227,345 assignments changed probability by more than 10⁻⁵. Mean absolute change by outer fold ranged from 0.239 to 0.244. The ordinary arm used the original 0.035 label smoothing only. All 20 target sets were sealed before student training. No query label was used to fit a model that predicted that query.
4. **Matched optimization.** The same two pristine starts, model architecture (two blocks, 64-wide, 1,062,786 parameters), four passes, batch schedule and optimizer settings were used. The three policies matched in true labels, example order, lengths, masks, learning rates and dropout streams at every update of each fold–start triplet. Each supervision stream was committed separately. Only the training target changed. At inference each method used the identical plain student class.
5. **Uncertainty.** Twenty thousand paired root resamples with replacement were stratified by outer fold, preserving fold sizes and all starts and policies together (NumPy default RNG 20270110). Paired percentiles were independently checked by a second implementation of the seeded draws. Numerical convolution of the empirical joint changes also reproduced the limits to within one net decision. Use the prespecified seeded limits. These conditional intervals omit retraining variation, overlapping fit datasets, related reviews, repeated method development and selection on the same corpus. The span rule is not proof of tree, author, film or source disjointness. This is not a new rights-cleared human evaluation.

All 24 models were jointly frozen before query prediction. The audit independently checked every one of 29,232 new hard decisions, log losses (maximum float64 discrepancy below 1.12 × 10⁻¹⁶), three contrasts, 20,000 paired draws and the pass/fail criteria. No changes to seed201, v0.5 or the ≥90% independent release requirement.

The archived execution record reported 28,536 updates under one writer with no restart. The full decision audit and the locked result are evidence of a completed internal study, not a fresh benchmark.

### Reading the replication without promoting it

The aligned method added 101 net decisions over the ordinary student. On the actual 9,744-decision denominator, an improvement of one percentage point requires at least 98 decisions. The three-decision margin above that integer cutoff is much smaller than the phrase-exposure effect observed in the earlier, deliberately different comparison. Its direction replicated across the recorded pairs, but it would have been premature to attach the observed percentage to a new production model. There were multiple layers of adaptation: selecting a promising lexical signal, choosing the pilot, and using the pilot to justify the replication. Even a positive paired interval cannot remove those selection effects. Nor can it establish that the feature-ratio formula was the unique reason the student improved.

## 45. A mechanism check: which lexical rule did the student follow?

**27 Dec · 16:15–16:18 UTC · No new fits; analysis of already saved decisions.** The analysis first compared directions of decision changes without using the root labels to decide which classifier was right. Reference-label accuracy was a separate question. Where two plausible teachers agree, a move toward one is almost automatically a move toward the other. Only the disagreement region can distinguish those explanations, and even there association is not intervention.

**Evidence:** [PR68](https://github.com/maxxie114/sentiment-transformer-experiment/pull/68) · [experiments/nested_lexical_proxy_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md) · `aggregate.json` · `summary.json`

The student replication trained a small randomly initialized Transformer with WordPiece segmentation. The **aligned** condition mixed 65% smoothed training label with 35% lexical probability from a classifier that excluded the receiving row’s overlap group. **Rotated** reassigned these probabilities within matched groups, and **ordinary** trained only on smoothed labels. Neither training intervention adds a classifier at inference. The earlier PR63 classifiers both use binary unigrams and ordered bigrams. One scales features by class log-count ratios; the other does not.

These two **proxies** were fitted on each entire purged outer training roster. They were **not** the 20 inner classifiers that generated student targets. They are useful because the exact query order and outer fit membership match the students, not because they are independent or ground truth. We compared only folds 1–4. The pilot contributes no predictions. Each of the 4,872 training sentences contributes one decision per start to each policy. All reports below preserve their pairing.

**Agreement is not accuracy.** An aligned decision that follows a wrong lexical prediction increases agreement while decreasing accuracy.

Each row compares aligned supervision with the indicated control. A move toward means that the control disagreed with the proxy and aligned agreed. A move away is the reverse. With binary outcomes each changed decision must do exactly one of these. Intervals have percentage-point units, computed over 9,744 paired decisions with starts kept together by root.

| Control | Proxy | Toward | Away | Net | Δ agreement (pp) | Paired 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Rotated | Ratio | 445 | 268 | +177 | +1.817 | [+1.232, +2.401] |
| Rotated | Plain | 429 | 284 | +145 | +1.488 | [+0.903, +2.073] |
| Ordinary | Ratio | 427 | 240 | +187 | +1.919 | [+1.365, +2.473] |
| Ordinary | Plain | 413 | 254 | +159 | +1.632 | [+1.078, +2.186] |

### Where the rules disagree

The two classifiers agreed on 4,447 sentences and disagreed on 425 (8.72%). Only that latter subset can distinguish the two directions. Of its 850 paired decisions, 162 switched versus rotation (89 toward ratio, 73 toward plain), and 150 switched versus ordinary training. For example, the net ratio agreement gain versus rotation was **161 on shared predictions plus 16 on disputed predictions**. The corresponding plain gain was 161 minus 16.

| Control | Toward ratio | Toward plain | Net toward ratio, 601 / 607 | Ratio gain minus plain gain (pp) | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Rotated | 89 | 73 | -9 / +25 | +0.328 | [-0.226, +0.903] |
| Ordinary | 82 | 68 | -14 / +28 | +0.287 | [-0.226, +0.800] |

The difference of gains counts each disputed switch twice because moving toward one rule is moving away from the other. For the first row it is `100 × 2 × (89 − 73) / 9,744`. Both intervals span zero. This is **not** evidence that the two training procedures would be equivalent: a plain-target student was not trained in either parent study.

Against ordinary training the aligned policy gained 144 net correct decisions where the ratio proxy was right. The overall net was only 101. That difference illustrates why greater agreement with a plausible teacher and more correct answers cannot be equated.

## 46. Intervening on the ranking, not the marginal target distribution

**27 Dec · 16:25–16:26 UTC · One fold; two newly trained endpoints.** A stronger test than comparing cached decisions was to preserve the values available for supervision while changing which cases received which ranks. If a particular lexical ordering were essential, a different ordering should have altered how much the student learned. The fold and endpoint set were limited by design. The comparison was not a new all-fold replication of PR67.

**Evidence:** [PR69](https://github.com/maxxie114/sentiment-transformer-experiment/pull/69), [PR70](https://github.com/maxxie114/sentiment-transformer-experiment/pull/70) · `experiments/nested_plain_rank_v1/prefit/` · `results/README.md`

- **Original ratio order:** each example kept its own probability from the archived ratio-weighted inner classifier that omitted its overlapping component.
- **Plain order:** five new logistic classifiers used the same inner fit rows, vocabulary, binary unigrams and bigrams, normalization, penalty and intercept, but with unit feature scales. Within each stratum the highest plain score received the highest original ratio probability, and so on. The sorted set of probability values stayed identical. This is not a student trained on raw plain-model probabilities.
- **Rotation and ordinary:** the former matches the original probability distribution but rotates the assignments; the latter uses only smoothed training labels.

The study held the 56,718-row training roster, outer exclusion, 18,591 linked inner components, fold-specific shuffles, dropout, masks, labels, optimizer and random starts fixed. The 1,070 strata matched on inner fold, training label, root/phrase role and exact length. Donors and recipients shared the same inner omission. Each was therefore excluded from the classifier supplying the other's score. No outer query answer informed any assignment. These exact rules do not guarantee separation by movie, review, or shorter shared phrases.

**The reassignment was substantial.** Both solvers gave identical probability assignments for all 56,718 slots, including 112 immovable singletons. A second sort verified the exact multiset in every group. The assignment changed 52,951 slots (93.36%) by more than 10⁻⁵, above the 14,180 required. Before mixing with gold labels, the mean absolute change was 0.070101 versus a floor of 0.024043: 29.16% of the original rotation's displacement, above the locked minimum of 10%. These checks admitted the neural comparison; they did not test accuracy.

### Accuracy and loss

| Training | 601 correct / 1,244 | 607 correct / 1,244 | Total / 2,488 | Accuracy | Log loss |
|---|---:|---:|---:|---:|---:|
| Plain order, new | 1,004 | 1,019 | 2,023 | 81.310% | 0.41276 |
| Ratio order | 1,005 | 1,019 | 2,024 | 81.350% | 0.41426 |
| Rotated | 993 | 1,001 | 1,994 | 80.145% | 0.45741 |
| Ordinary | 997 | 1,016 | 2,013 | 80.908% | 0.51634 |

| Plain order minus | Repairs / regressions | Δ accuracy | Descriptive paired 95% interval (pp) | Δ log loss |
|---|---:|---:|---:|---:|
| **Ratio order (primary)** | 54 / 55 | -0.040 pp | [-0.884, +0.804] | -0.00150 |
| Rotated | 103 / 74 | +1.166 pp | [+0.121, +2.251] | -0.04464 |
| Ordinary | 93 / 83 | +0.402 pp | [-0.683, +1.487] | -0.10358 |

The near tie is **not** the same as learning the same classifier. Relative to the original ratio order, start 601 repaired 27 and lost 28; start 607 repaired 27 and lost 27. One hundred distinct sentences changed on at least one start. Three improved on both starts, four worsened on both and two changed in opposite directions. The 109 changed decisions therefore came from 91 single-start and nine two-start changes. The positive secondary result against rotation does not overturn the primary comparison. This screen cannot tell whether ratio-derived probability *values* can be removed, because they were retained in both treatments.

## 47. Do gains concentrate on familiar adjacent tokens?

**27 Dec · 16:30–16:31 UTC · Post hoc stratification of the same replication.** An alternative explanation was that the lexical signal mostly fixed sentences that the fit already covered well. The audit used training-side pair familiarity and then examined the held decisions. The relevant heterogeneity comparison is the difference between subgroup gains, not whether one subgroup interval excludes zero and another does not.

**Evidence:** [PR71](https://github.com/maxxie114/sentiment-transformer-experiment/pull/71) · [experiments/training_pair_novelty_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md) · `membership.json` · `outcomes.json` · `summary.json`

**The observed gain extended to the less familiar half of the training folds.** On the half with more unfamiliar adjacent WordPiece pairs, aligned lexical supervision produced 71 more correct decisions than ordinary training: **+1.457 percentage points** (descriptive paired 95% interval +0.595 to +2.319). The gain on the more familiar half was +0.616 points. The **difference in gains** was +0.842 points, with an interval from −0.267 to +1.950. The first finding does not establish that unfamiliar combinations benefit *more*.

For each query sentence we counted how many adjacent pairs of content WordPieces never occurred together in that order in **its own outer fold's fit roster**, divided by the number of adjacent positions. The measure describes the text a student could see in training, not its learned attention or the rarity of a phrase in everyday language. A WordPiece can be punctuation or part of a word. Repeated positions count repeatedly. Special tokens and padding do not count. A pair never crosses a row boundary.

Within each fold we split the sentences in half by that fraction. No label, output, predicted confidence or error was used in the split. Each policy made two decisions for each sentence, using the two fixed starts. The average missing-pair fraction below weights each sentence equally, not each pair. A sentence with no pair would rank at zero; none occurred.

| Sample | Group | Sentences | Mean unseen-pair share | Mean pieces | Sentences with an unseen piece |
|---|---|---:|---:|---:|---:|
| Full | Less familiar | 2,436 | 44.50% | 24.29 | 1,150 |
| Full | More familiar | 2,436 | 18.89% | 21.78 | 348 |
| Balanced | Less familiar | 1,217 | 42.80% | 20.53 | 0 |
| Balanced | More familiar | 1,217 | 18.08% | 20.53 | 0 |

The full groups differ in length and individual-token coverage. To check whether the pattern survived without those two differences, we kept sentences containing only pieces previously seen in that fold's training data. We retained equal numbers in the original two groups at each exact length within each fold, using a second deterministic, outcome-blind ordering. There were 1,286 eligible less familiar and 2,088 eligible more familiar sentences. The check retained 1,217 on each side; it did not move a sentence between groups.

**On that smaller subset**, the aligned gain over ordinary training was +0.740 points for less familiar combinations and +0.247 for more familiar ones. The difference narrowed to +0.493 points. The less familiar half had a net loss in one of the four balanced folds (fold 2). These are descriptive checks, not independent replications. The changed subset cannot identify how much of the original difference was caused by length or unseen vocabulary.

Every comparison is aligned minus the listed control. A repair changes an incorrect decision to correct; a regression does the reverse. A difference row subtracts the gain for the more familiar group from that for the less familiar group. For example, the primary difference is `(71 − 30) / 4,872`, not 41 divided by all 9,744 decisions. The original PR67 net gains are recovered exactly: `71 + 30 = 101` over ordinary and `105 + 34 = 139` over rotation.

| Sample | Control | Group | Repairs / regressions | Net | Δ accuracy (pp) | Paired 95% interval (pp) | Δ log loss |
|---|---|---|---:|---:|---:|---:|---:|
| Full | Ordinary | Less familiar | 232 / 161 | +71 | +1.457 | [+0.595, +2.319] | -0.12569 |
| Full | Ordinary | More familiar | 152 / 122 | +30 | +0.616 | [-0.082, +1.314] | -0.06809 |
| Full | Ordinary | Difference | — | +41 | +0.842 | [-0.267, +1.950] | -0.05760 |
| Full | Rotation | Less familiar | 266 / 161 | +105 | +2.155 | [+1.252, +3.058] | -0.05660 |
| Full | Rotation | More familiar | 160 / 126 | +34 | +0.698 | [-0.041, +1.437] | -0.02811 |
| Full | Rotation | Difference | — | +71 | +1.457 | [+0.287, +2.627] | -0.02850 |
| Balanced | Ordinary | Less familiar | 106 / 88 | +18 | +0.740 | — | -0.11144 |
| Balanced | Ordinary | More familiar | 78 / 72 | +6 | +0.247 | — | -0.07282 |
| Balanced | Ordinary | Difference | — | +12 | +0.493 | — | -0.03862 |
| Balanced | Rotation | Less familiar | 138 / 83 | +55 | +2.260 | — | -0.06520 |
| Balanced | Rotation | More familiar | 83 / 67 | +16 | +0.657 | — | -0.02869 |
| Balanced | Rotation | Difference | — | +39 | +1.602 | — | -0.03651 |

The secondary difference against rotation was larger and its descriptive interval did not include zero. It is not interchangeable with the primary comparison. From the counts, rotation itself lost 34 decisions versus ordinary in the less familiar half and four in the more familiar half. The larger contrast therefore reflects both the aligned result and how the rotated control behaved. No uncertainty intervals were planned for the length-balanced subset.

Root resampling kept starts and treatments together within each fold and comparison half. Neither the classification of a pair as unseen nor balancing selected covariates made the comparison causal.
