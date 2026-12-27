[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-vi-lexical-and-compositional-interventions"></a>

# Part VI. Lexical and compositional interventions

## 26. A striking cosine score on tokens that were never read

**27 Dec · 12:37 report UTC · Training artifacts only.** Instead of asking whether another training recipe would help, the project first checked whether the existing lexical loss did what it appeared to do. The revealing distinction was between an unweighted average over vocabulary entries and an average reflecting the positions that students actually saw. The conclusion below refers to that historical representation space, not the later lexical teachers fitted from counts.

**Evidence:** [PR44](https://github.com/maxxie114/sentiment-transformer-experiment/pull/44) · [experiments/lexical_transfer_v1/diagnostic/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/diagnostic/README.md) · `sst-lexical-transfer-diagnostic-v1.zip`

For each non-special vocabulary ID, take the cosine of the student's **input embedding** and its own 256-dimensional target. The target is a centered principal-component projection of a pretrained, SST-2-fine-tuned DistilBERT word embedding (pinned projection code). The students started randomly. Each expansion update trained the lexical loss on observed IDs and 256 uniformly sampled IDs. An ID absent from all clean text can still get lexical updates. Unlike observed IDs, it receives no contextual sentence gradient through an input occurrence. Both arms use only clean text, with identical replay, RNG and learning rates within each pair.

| Update | Replay cosine, token-weighted | Type-context, token-weighted | Replay absent-ID cosine, type mean |
|---|---:|---:|---:|
| 230 | 0.043 | 0.038 | 0.076 |
| 690 (one pass) | 0.164 | 0.157 | 0.539 |
| 1,380 | 0.291 | 0.290 | 0.890 |
| 2,760 | 0.346 | 0.347 | 0.981 |
| 4,830 (expansion ends) | 0.372 | 0.372 | 0.996 |
| 5,082 (root phase ends) | 0.372 | 0.371 | 0.996 |

Occurrence weights count each content position in the 66,215 clean training rows once, not all its repeated presentations. Means average the three seeds equally. The root-only change in the replay mean was −0.00058. A small change in an average cannot rule out offsetting movements or changes elsewhere in the network.

| Clean occurrences per ID | IDs | Content positions | Final replay cosine | Rotated target | Mean student norm |
|---|---:|---:|---:|---:|---:|
| None | 18,873 | 0 | 0.996 | 0.142 | 0.494 |
| 1–3 | 1,310 | 2,935 | 0.677 | 0.031 | 0.876 |
| 4–100 | 9,320 | 204,133 | 0.455 | 0.033 | 0.978 |
| 101+ | 915 | 538,852 | 0.410 | 0.134 | 1.107 |

The last table weights IDs equally within bands. The rotation compares each student with the previous target in ascending ID order within its band, wrapping at the end. It is a deliberately mismatched reference, not a randomized null. Cosines depend on the chosen coordinates; useful task-specific departures can lower them. The frequency bands, time points and follow-up are exploratory, chosen after a preliminary screen. IDs 104–30,521 are eligible for uniform sampling; some are unused vocabulary slots. No inference about the subset relevant to unseen reviews follows from the absent band as a whole.

### Is there polarity information in the target geometry?

Among **1,804 distinct** WordPiece IDs with a labeled training example consisting of only that ID between the two boundaries, the closest **other** ID in the projected teacher space shared the training label **1,531 times (84.87%)**. Expected agreement for an ID chosen uniformly from all others is **52.61%**, accounting for class counts. Negative anchors linked to 555 negative and 140 positive neighbors; positive anchors linked to 133 negative and 976 positive neighbors. Each directed edge uses cosine, excludes self and breaks ties by lower ID. Duplicate IDs are collapsed; contradictory labels would fail the audit.

**This is a relation between training labels, not held-out accuracy.** The teacher was already fine-tuned on SST-2. Label exposure upstream, repeated fragments, related words, reverse edges and shared neighbors all matter. One-piece phrases are not full sentences. The result provides a reason to test lexical learning, not evidence of independent generalization.

## 27. Lexical priming changed the embeddings more than the decisions

**27 Dec · 12:40 design to 13:44 readout UTC · Reused SST dev.** A separate period of lexical learning was intended to give the input table time to align before ordinary sentence gradients competed with the vocabulary objective. The first seed finished by 12:59:01, the first two were documented at 13:19, and the last resumed from the verified step-1,380 state without repeating lexical priming. The final process ended at 13:41:14. A later expired process handle did not mean that fitting was incomplete.

**Evidence:** [PR43](https://github.com/maxxie114/sentiment-transformer-experiment/pull/43), [PR45](https://github.com/maxxie114/sentiment-transformer-experiment/pull/45), [PR47](https://github.com/maxxie114/sentiment-transformer-experiment/pull/47) · `experiments/lexical_transfer_v1/prefit/` · `training-503-509/README.md` · `results-v1/README.md`

| Seed | Replay correct | Primed correct | Δ pp | Fixed / newly wrong | Log loss, replay → primed |
|---|---:|---:|---:|---:|---:|
| 503 | 695/872 · 79.70% | 696/872 · 79.82% | +0.115 | 47 / 46 | 0.6816 → 0.6954 |
| 509 | 694/872 · 79.59% | 702/872 · 80.50% | +0.917 | 50 / 42 | 0.6844 → 0.6835 |
| 521 | 690/872 · 79.13% | 690/872 · 79.13% | 0.000 | 43 / 43 | 0.7072 → 0.7148 |
| **Mean** | **79.47%** | **79.82%** | **+0.344** | **140 / 131 total** | **0.6911 → 0.6979** |

There were 2,088 correct decisions vs 2,079 across the same 2,616 seed–sentence pairs. These are **not** 2,616 independent examples. At least one seed changed correctness for 197 sentences; 87 had a net gain across seeds, 85 a net loss, and 25 had offsetting changes. Only two sentences were corrected by all three seeds and two regressed in all three. The paired sample SD across seeds was 0.500 pp. Mean cross-entropy change was +0.006866 (lower is better).

The locked primary statistic is the mean of the three paired primed-minus-replay accuracy differences. We used 20,000 shared resamples of normalized-sentence groups (872 distinct keys; NumPy default RNG seed 20261231). The descriptive percentile interval conditions on the trained models. It does not account for the accumulated development-set reuse, possible review-level dependence, upstream exposure or selecting this experiment after seeing earlier results. The interval is compatible with a modest loss or gain, not proof of equivalence. No checkpoint, decision threshold, seed or new data split was selected by score.

### Intervention and manipulation check

Each new student began with the same random tensors as its seed-matched three-block, width-256 control. The study first trained just its 30,418 eligible input embedding rows, IDs 104–30,521, with 12 full-batch SGD steps at rate 0.06. Each step minimized the sum of cosine distances to the existing projected teacher word embeddings. The analytic update was checked against autograd. No teacher parameter tensor was assigned to the student. However, the primed students entered sentence training **after extra pretrained supervision and compute**. This is not training without pretraining and not a pure timing comparison.

The vocabulary-wide mean cosine rose from approximately zero to 0.7234 during priming. The distinct, prespecified check below weights token types by their **745,920 clean training positions**, excluding boundary tokens and padding. It measures alignment, not sentiment accuracy. Values are replay → primed.

| Seed | First task pass (690) | Expansion end (4,830) | Endpoint (5,082) |
|---|---:|---:|---:|
| 503 | 0.1542 → 0.7317 | 0.3632 → 0.7331 | 0.3623 → 0.7316 |
| 509 | 0.1761 → 0.7330 | 0.3939 → 0.7312 | 0.3935 → 0.7302 |
| 521 | 0.1605 → 0.7352 | 0.3592 → 0.7329 | 0.3588 → 0.7314 |
| **Mean** | **0.1636 → 0.7333** | **0.3721 → 0.7324** | **0.3715 → 0.7311** |

The higher alignment persisted in every run. The evidence does not show that poor lexical alignment alone explains the task gap. Higher cosine in a particular coordinate system can coexist with less useful sentence-level predictions.

A secondary coverage split was descriptive. The manipulation improved target alignment, but the accuracy comparison still had to stand on its own.

## 28. Is useful sentiment direction lost in projection?

**27 Dec · 13:47 report UTC · Readout on training folds only.** A higher cosine to an imperfect projection is not necessarily a better classifier. A simple readout asked whether the uncompressed teacher embedding space retained information about training-root polarity that the leading-coordinate representation discarded. The model used to test this hypothesis was a diagnostic head, not an exported Transformer.

**Evidence:** [PR46](https://github.com/maxxie114/sentiment-transformer-experiment/pull/46) · [experiments/lexical_transport_v1/readout/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/README.md) · `sst-lexical-readout-v1.zip`

**Full 768-coordinate input embeddings gave the ridge head 74 more correct training-fold decisions than the 256 leading coordinates.** The full view agreed with 5,028/6,047 human training labels (83.15%); the leading view agreed with 4,954 (81.92%). The difference is **+1.224 percentage points** from raw counts. The direction was the same in all five folds. Rounding the leading projection to the exact cached float16 representation did not change a single prediction.

| Frozen feature view | Correct / 6,047 | Agreement | Fixed / lost vs leading | Signed-score MSE |
|---|---:|---:|---:|---:|
| Full centered teacher (768) | 5,028 | 83.15% | 212 / 138 | 0.5435 |
| Leading PCA (256) | 4,954 | 81.92% | 0 / 0 | 0.5603 |
| Persisted float16 projection | 4,954 | 81.92% | 0 / 0 | 0.5603 |
| Remaining PCA (512) | 4,441 | 73.44% | 500 / 1,013 | 0.7224 |
| Leading PCA, token IDs shuffled | 3,862 | 63.87% | 464 / 1,556 | 0.8794 |
| Sparse WordPiece counts | 4,506 | 74.52% | 444 / 892 | 0.7344 |

The leading components retain 66.01% of centered vocabulary variance. Against that view, the full view gains **14, 15, 14, 14 and 17** correct training-fold decisions out of 1,175, 1,244, 1,205, 1,209 and 1,214, respectively. The full and leading scores are highly correlated (0.9786). The result motivates preserving task-relevant directions outside the PCA target, but does not isolate dimensionality from regularization, prove that any particular component caused the difference or warrant a new model claim. The training sets overlap across folds.

The fixed design uses 139,747 content occurrences from the 6,047 clean training roots. There were 6,047 distinct content-ID multisets. For each view, sum the token vectors and divide by the square root of content length. Fit only on the other four folds with an unpenalized intercept, targets ±1 and L2 penalty equal to the centered design's squared Frobenius norm divided by 1,024. No tuning or threshold search. The representation cannot model order. MSE uses raw scores, not probabilities. The teacher is the pinned pretrained SST-2 DistilBERT. The earlier PCA projection was reproduced exactly after rounding.

## 29. One-axis lexical transport and the 84.40% observation

**27 Dec · 13:49 pre-fit; reported by 13:56 UTC · Reused SST dev, post-training model construction.** The next intervention was deliberately small in rank, not another full training trajectory. It edited a direction of already trained embeddings and compared two source spaces. The best single accuracy in this report occurs in the **secondary** source variant. Publishing it as the winner of the primary test would reverse the actual selection rule.

**Evidence:** [PR47](https://github.com/maxxie114/sentiment-transformer-experiment/pull/47) · `experiments/lexical_transport_v1/prefit/` · `results-v1/README.md` · `sst-lexical-transport-results-v1.zip`

For each of the four full-root L2-SP parents, a regularized linear readout of input embeddings was fitted using only 6,047 labeled training roots. A separate readout was fitted on a pretrained SST-2 DistilBERT vocabulary view, either all 768 coordinates or the leading 256 principal components. Each student embedding was moved halfway toward the teacher-view **scalar polarity score** along its own fitted direction. This is a single rank-one table update before rounding. The linear readouts are discarded. Each result remains one three-block, width-256 Transformer, without an extra classifier, ensemble or inference-time teacher.

Both variants used the same four parents. “Leading” denotes the leading-coordinate projection, not the leader of a performance table.

Every count is out of 872. The parent columns are unchanged, hash-verified historical measurements. Full is primary; leading is the projection comparison. Log losses use natural logarithms (lower is better).

| Parent | Unchanged | Leading 256 | Full 768 | Log loss: unchanged / leading / full |
|---|---:|---:|---:|---:|
| Old 461 | 727 | 734 | 734 | 0.56862 / 0.55708 / 0.55758 |
| Broad 461 | 731 | 728 | 731 | 0.55941 / 0.54797 / 0.54817 |
| Old 467 | 731 | 736 | 733 | 0.57281 / 0.55965 / 0.56061 |
| Broad 467 | 731 | 734 | 732 | 0.56432 / 0.55225 / 0.55347 |
| **Mean** | **83.716%** | **84.060%** | **84.002%** | **0.56629 / 0.55424 / 0.55496** |

| Contrast | Fixed / lost | Δ accuracy (pp) | SD across parents (pp) | Descriptive 95% interval (pp) | Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Full − unchanged** | **39 / 29** | **+0.287** | **0.357** | **[−0.459, +1.061]** | **−0.01133** |
| Full − leading | 13 / 15 | −0.057 | 0.303 | [−0.459, +0.344] | +0.00072 |
| Leading − unchanged | 41 / 29 | +0.344 | 0.495 | [−0.373, +1.089] | −0.01205 |

Full vs unchanged corrected/lost 11/4, 8/8, 10/8 and 10/9 decisions in table order. The report contains all 12 endpoints and all pair-level changes. The arithmetic mean across fixed parents was resampled using 20,000 common normalized-sentence group draws for all three contrasts, NumPy RNG 20270102 (872 distinct keys). Intervals condition on these models, ignore review dependence and do not adjust for repeated development-set use or earlier design choices. None excludes zero. Improved log loss is not evidence of improved calibration by itself.

Only **34 distinct sentences** changed correctness in at least one full-vs-unchanged pair. Three were corrected for every parent and one regressed for every parent. A post-hoc anonymous joint count shows that 128 sentences were missed by all four unchanged models. Only nine of those were recovered by any of the eight variants; **119 sentences were missed by all twelve**. Conversely, 708 were correct for all twelve. This was computed from the already audited predictions without another model pass.

Even a hypothetical selector that always picked a correct binary decision whenever one was available among these fixed endpoints would get at most 753/872 (86.35%) on these rows. That is arithmetic, not a deployable result or a ceiling on other models. It applies only to picking among the existing hard decisions. No answers were used to train a routing rule. The result argues against spending the next experiment selecting among minor variants of the same backbone.

### Preserving the identity of the exploratory maximum

The specific frozen endpoint was `old-l2sp-467-leading.safetensors`, from the 467 continuation on the old cohort. Its observed 736 correct are seven more than seed 201 on the same development split, not seven additional verified generalizations on an unseen test. The scores of all eight constructed endpoints and their four parents together accounted for **10,464** decisions in that comparison; **3,488** were reused parent predictions. A retained tensor file does not by itself say which projection, control or denominator produced a published percentage. The bundle metadata and result table do.

## 30. Forty-three endpoints and the limits of an oracle

**27 Dec · 13:54 analysis; 14:12 replacement package UTC · Cached reused-dev decisions.** The first twelve-model group and the 119 rows in this analysis are defined by this study’s membership. Do not infer that a different earlier continuation audit with the same count of persistent misses necessarily identified the same sentence set. The practical issue is whether different recipes consistently solve these cases, not whether an oracle can find one successful guess among many.

**Evidence:** [PR51](https://github.com/maxxie114/sentiment-transformer-experiment/pull/51) · [experiments/error_overlap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/README.md) · `error_overlap_v1/overlap.py` · `error_overlap_v1/results.json`

**Of the 119 sentences missed by all twelve models in the previous comparison, 72 were answered correctly by at least one of the 27 other students. But just 21 were recovered by all three seeds of any one alternative recipe.** On the remaining 51 recovered sentences no single recipe succeeded at all three starts. Another **47** were missed by every one of the 43 archived endpoints.

The related block has four full-root L2-SP controls and four sham siblings, plus the eight lexical transport variants. All descend from seed201. Adding the four sham runs to the previously analyzed twelve did not reduce the 119 common misses. The other 27 use three different starts (503, 509, 521) and nine recipes. The confidence branches share early training, and variants share substantial training data, initialization, WordPiece vocabulary and pretrained SST-2 DistilBERT supervision. These are not 43 independent fits. All are students of random-initialization lineage.

| 16 related models ↓ / 27 alternatives → | All correct | Mixed | All wrong |
|---|---:|---:|---:|
| All correct | 489 | 216 | 1 |
| Mixed | 3 | 42 | 2 |
| All wrong | 0 | 72 | 47 |

Disagreement creates opportunities **and** regressions. For example, 217 sentences that all 16 related models classified correctly had at least one mistake among the alternatives. An observed correct alternative is not a rule for recognizing that answer at inference. No evaluation example is picked for training.

Of the 119 common misses, only 21 were answered correctly by all three starts of at least one alternative recipe. Fifty-one were recovered less consistently. Forty-seven were missed across the complete collection. The 903 possible pairs reuse models and sentences and do not supply 903 independent tests.

**Package correction.** The authoritative cleaned overlap archive is `sst-error-overlap-43-clean-v1.zip`, directory `error_overlap_v1/`. Use `overlap.py` and `results.json` for the **43 endpoints and 37,496 decisions**. Two extra entries reported in another extraction could not be reproduced in the original byte-identical nine-payload-plus-manifest ZIP. It was not established that the extra files came from the distributed ZIP. A fresh extraction into an empty directory avoided treating `error_overlap.py` and `report.json` from a different inventory as alternative results. This was an integration clarification, not another evaluation.

## 31. Clause order as a controlled synthetic behavior

**27 Dec · 13:57 screen UTC · Counterbalanced constructed inputs, not a labeled benchmark.** If the teacher handled a particular contrast reliably and the student did not, it seemed possible to teach that contrast directly. A training-derived screen measured the change attributable to connective choice and order rather than simply comparing the average sentiment of two clauses. A passing screen justified the transfer test. It could not certify the teacher as a human annotator of the constructed sentences.

**Evidence:** [PR48](https://github.com/maxxie114/sentiment-transformer-experiment/pull/48) · [experiments/clause_interaction_v1/screen/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/README.md) · `sst-clause-interaction-screen-v1.zip`

**The local teacher changed its response substantially with the connective. The older student barely changed on average.** In 1,133 counterbalanced training-derived sets the mean interaction was **+0.50682** for SST-2 DistilBERT and **+0.00304** for the `old-l2sp-461` Transformer. All three pre-specified screening criteria passed. This licenses a separate controlled research comparison under the design, **not a model release or an accuracy claim**.

The 4,532 newly constructed inputs had **no human sentence labels**. The source judgments were used only to pair one positive and one negative training fragment of the same WordPiece length. Both models had prior exposure to the training domain. No original development sentence, independent evaluation sentence or test sentence was scored. Original train/dev mirror text was used only for exact overlap rejection. All 284 reserved source pairs remained unscored. No previously scored input was intentionally replayed; exclusions cover the specific sources in the screening design, not unknown upstream corpora or sealed tests.

Let N and P denote negative and positive source fragments. For each connective, compare `N, connective P` with `P, connective N`. Both have exactly the same tokens in different orders. Let `D` be half the first signed score minus half the second, where the signed score is `tanh((positive_logit − negative_logit)/5)`. The main quantity is **I = (D_but − D_although)/2**. A pure token bag cannot produce it. A model can also show many order reversals without responding differently to the two connectives. This is why reversal counts alone are insufficient.

| Quantity | Teacher | Student |
|---|---:|---:|
| Mean D, “but” | +0.64845 | −0.01726 |
| Mean D, “although” | −0.36519 | −0.02335 |
| Mean I | +0.50682 | +0.00304 |
| Median I | +0.50242 | +0.00086 |
| Strictly positive I | 1,131 / 1,133 | 626 / 1,133 |
| Both D_but > 0 and D_although < 0 | 1,082 | 82 |
| Hard-label change after swapping, “but” | 904 | 212 |
| Hard-label change after swapping, “although” | 501 | 192 |

Mean teacher minus student I was **+0.50378**; median +0.50136. Teacher I exceeded student I in 1,127 pairs. The teacher exceeded the fixed mean threshold of 0.10, the 70% positive-direction threshold and the 0.05 teacher–student gap. These thresholds were fixed in a local lock before either scoring pass; this is not an independently timestamped preregistration. The teacher may itself be applying a shortcut. Some joined snippets are awkward or incoherent, and natural mixed reviews need not emphasize either clause in a fixed way. The result does not show that the teacher is right, that the student is wrong, or that matching the behavior improves SST.

## 32. Learning a connective interaction without gaining accuracy

**27 Dec · 14:01 design; 14:08 readout UTC · Reserved synthetic pairs and separate reused SST dev.** The protocol deliberately retained the same ingredients on both sides except for the targeted interaction. This let the project distinguish three possibilities: the behavior could fail to transfer; it could transfer without improving sentence accuracy; or it could transfer and improve both. The second occurred. The natural-sentence diagnostic was a later attempt to understand the failure, not a new selection rule.

**Evidence:** [PR49](https://github.com/maxxie114/sentiment-transformer-experiment/pull/49), [PR50](https://github.com/maxxie114/sentiment-transformer-experiment/pull/50) · `experiments/clause_interaction_v1/prefit/` · `results-v1/README.md` · `sst-clause-interaction-results-v1.zip`

| Shuffle | Zero interaction (`null`) | Full teacher (`true`) | Fixed / newly wrong vs null | Log loss: null → true |
|---|---:|---:|---:|---:|
| 557 | 713/872 · 81.77% | 712/872 · 81.65% | 33 / 34 | 0.48992 → 0.56711 |
| 563 | 713/872 · 81.77% | 708/872 · 81.19% | 32 / 37 | 0.46994 → 0.54324 |
| **Mean** | **81.77%** | **81.42%** | **65 / 71 total** | **0.47993 → 0.55517** |

The unchanged parent, `old-l2sp-461`, scored **727/872 (83.37%)** with log loss **0.56862**. Both new conditions reduced log loss relative to that historical value, but both made more wrong decisions. Lower loss is not itself proof of better calibration. The two null runs had the same correct count, not necessarily the same decisions.

| Contrast | Fixed / lost across shuffles | Mean Δ pp | SD pp | Descriptive 95% interval pp | Mean Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Full − null** | **65 / 71** | **−0.344** | **0.324** | **[−2.122, +1.376]** | **+0.07524** |
| Full − parent | 47 / 81 | −1.950 | 0.324 | [−3.670, −0.229] | −0.01345 |
| Null − parent | 39 / 67 | −1.606 | 0.000 | [−3.211, 0.000] | −0.08869 |

The primary comparison changed correctness for at least one shuffle on 84 distinct sentences, improving both shuffles on 23 and worsening both on 29. The same 872 rows are counted in both shuffles. Both start from the same previously trained weights, not independent random starts. Raw seed counts, precision and all secondary outcomes are in the locked report.

### Did the intended behavior change?

For an opposite-polarity source pair N and P, measure the signed sentiment score `s = tanh((positive_logit − negative_logit)/5)`. For each connective, `D` is half the difference between scores for N-then-P and P-then-N. Interaction **I = (D_but − D_although)/2** is zero for a token-bag classifier and cancels an order effect equal for both connectives on that score scale. Positive I is not a gold answer. “Both directions” counts pairs with D_but positive and D_although negative.

| On 284 reserved pairs | Mean I | Mean absolute distance from teacher I | Both directions |
|---|---:|---:|---:|
| Pretrained teacher | +0.50954 | 0 | 277 |
| Unchanged parent | +0.00516 | 0.50438 | 23 |
| Null 557 | −0.00517 | 0.51482 | 12 |
| Null 563 | −0.00753 | 0.51721 | 19 |
| Full 557 | +0.20603 | 0.33242 | 196 |
| Full 563 | +0.21382 | 0.32999 | 198 |

Full supervision moved mean I to **+0.20993** vs **−0.00635** under null. Mean absolute distance fell to **0.33121** vs **0.51601**. The change is clear in the artificial construction but did not improve the primary real-sentence metric. A learned response to this template could be a shortcut. Original source clauses can be fragments or about different films. Words such as “although” need not play the same role in authentic sentences. No human labels were transferred to the recombinations. Any inherited screen-eligibility flags in diagnostic records have no post-fit selection role.

The later natural-sentence analysis used a subset of 112 reused development items. This was an exploratory attempt to interpret the result, not a new validation population. Across all four training arms the historical ledger counted 1,136 updates and 444.66 charged seconds.

All four arms used the same three-block parent with random-initialized lineage, pretrained WordPiece vocabulary and inherited SST-2 teacher knowledge. The pretrained DistilBERT teacher supplied the same stored 4,532 training responses in both conditions. Each pass used the same 1,133 sets of four synthetic views plus 5,479 authentic gold training roots, excluding the 568 source roots for the reserved pairs. Only the target for the fourth orthogonal component changed: full interaction vs zero. The control encourages zero interaction and can alter target feasibility. Its gradients need not be as strong as the treatment's. No teacher or lexical add-on runs at student inference.

The token table stayed frozen. All 284 task traces and rates matched within each pair. The gradient norm exceeded one on 432/568 full updates vs 207/568 null updates. This is a possible optimization difference, not an identified cause. Each arm used four passes and a terminal-only endpoint. No model was chosen by the post-hoc slice.

## 33. Measuring shared drift before changing the parent

**27 Dec · 14:14–14:19 integration window UTC · Parameter geometry only.** The interaction and ablated arms both lost accuracy relative to their starting point. The post hoc geometry analysis decomposed their movement into a common component and a difference. The calculation used existing parameters, not a new forward pass. A direction can be reproducible across training shuffles yet detrimental on ordinary sentences.

**Evidence:** [PR51](https://github.com/maxxie114/sentiment-transformer-experiment/pull/51) · [experiments/clause_interaction_v1/geometry/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/README.md) · `sst-clause-geometry-v1.zip`

**The two training shuffles produced a similar full-minus-null parameter change (cosine 0.876). The change common to all four arms accounted for 76.73% of their mean squared displacement from the parent.** Those are findings about parameters, not accuracy or explanations for the earlier loss on SST. No model was run forward, modified, trained or evaluated in this audit.

For each shuffle, let T and N be the full and null displacements from `old-l2sp-461`. Measure their midpoint C and full difference D = T − N. Decompose all four displacements into the grand mean G, shuffle S, common half-contrast A and target-by-shuffle interaction X. The shares below divide each component's squared norm by the mean squared distance from the parent. They sum to 100% before rounding. They are **not** percentages of predictive performance explained.

| Update | G | S | A | X | Cosine of D across shuffles | Cosine of C across shuffles |
|---:|---:|---:|---:|---:|---:|---:|
| 71 | 85.51% | 9.48% | 4.49% | 0.53% | 0.791 | 0.800 |
| 142 | 78.68% | 6.73% | 13.52% | 1.06% | 0.855 | 0.843 |
| 213 | 76.87% | 5.25% | 16.73% | 1.16% | 0.871 | 0.872 |
| **284** | **76.73%** | **4.80%** | **17.32%** | **1.14%** | **0.876** | **0.882** |

At the terminal step the two D lengths were 3.4565 and 3.4050; the C lengths were 3.6325 and 3.5767. The within-shuffle cosines of C and D were 0.211 and 0.218. The pooled G and A had cosine **0.2155**. Removing the projection of A onto G would retain **95.36% of A's squared length**. This is an arithmetic projection, not a new checkpoint or prediction. The value of A cannot isolate semantic knowledge from the optimizer, clipping, loss scale and other consequences of changed training targets.

## 34. Subtracting the common motion did not beat the parent

**27 Dec · 14:17 design; 14:19 result UTC · Model arithmetic and reused SST dev.** This was a controlled attempt to keep the learned difference while discarding movement shared by the full and null updates. It did not retrain either endpoint. The comparison that could have justified continuing was the positive direction against the unchanged parent. Comparing only with the already degraded full-interaction arm would have set a lower bar after seeing the data.

**Evidence:** [PR52](https://github.com/maxxie114/sentiment-transformer-experiment/pull/52) · `experiments/clause_interaction_v1/center-prefit/` · `center-results/README.md` · `sst-clause-center-results-v1.zip`

Let P be the untouched `old-l2sp-461` parent, T the full-interaction continuation and N the zero-interaction continuation for one shuffle. The positive direction **P + (T − N)/2** and negative sign control **P − (T − N)/2** have the same parameter separation as T and N, but midpoint P. This subtracts each trained pair's common displacement, not a grand average or a projection. Only final step 284 was used. No training, coefficient sweep, layer selection, threshold tuning or optimizer reset. Each endpoint is one standalone three-block Transformer with a random-initialization lineage, a pretrained WordPiece vocabulary and inherited supervision from the pretrained SST-2 DistilBERT teacher. No teacher is required at inference.

| Model | Correct, shuffle 557 | Correct, shuffle 563 | Mean accuracy | Mean log loss |
|---|---:|---:|---:|---:|
| Untouched parent P | 727/872 | Same model | **83.37%** | 0.56862 |
| Positive direction | 724/872 | 722/872 | 82.91% | 0.59395 |
| Negative direction | 722/872 | 725/872 | 82.97% | 0.54156 |
| Earlier full T | 712/872 | 708/872 | 81.42% | 0.55517 |
| Earlier null N | 713/872 | 713/872 | 81.77% | 0.47993 |

All four new models fell short of P. In the primary contrast, 557 corrected 7 and lost 10; 563 corrected 6 and lost 11. Only 19 distinct sentences changed correctness for either shuffle. Five improved in both and ten worsened in both. The parent decisions are reused, not independent observations per shuffle.

| Contrast | Fixed / lost | Mean Δ pp | SD pp | Locked descriptive 95% interval pp | Δ log loss |
|---|---:|---:|---:|---:|---:|
| **Positive − P** | **13 / 21** | **−0.459** | **0.162** | **[−1.376, +0.401]** | **+0.02533** |
| Negative − P | 14 / 21 | −0.401 | 0.243 | [−1.319, +0.459] | −0.02706 |
| Positive − negative | 34 / 35 | −0.057 | 0.405 | [−1.319, +1.147] | +0.05239 |
| Positive − T | 66 / 40 | +1.491 | 0.162 | [−0.057, +3.039] | +0.03877 |
| Negative − N | 74 / 53 | +1.204 | 0.243 | [−0.516, +2.924] | +0.06163 |

The positive contrast recovered some of the lost performance relative to full transfer but did not beat the unmodified parent. Moving in the opposite direction lowered loss further without winning on accuracy. Preserving the sign of a synthetic effect was insufficient to justify searching more coefficients on the same dev data.

**Decision rule for the synthetic and natural comparisons:** both positive-direction accuracies better than P — no; positive mean log loss no worse than P — no; positive mean distance to teacher I smaller than P — yes. All three were required. This branch is closed. Any inherited screen flags inside the per-model diagnostic JSON are not selection criteria for this study.
