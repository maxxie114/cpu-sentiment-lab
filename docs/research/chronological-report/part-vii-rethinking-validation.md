[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="part-vii-rethinking-validation"></a>

# Part VII. Rethinking validation

The development experiments repeatedly produced small, inconsistent changes. The most useful change in research design was to stop asking which of many nearby endpoints led by a few dev sentences and instead ask what information made a validation task easy. The next studies used historical **training roots as queries**. Neither the official test nor the earlier 864-root selection split served as their evaluation set. A newly fitted model on such folds is a real trained model; a fold accuracy is still not an independent SST test.

### Three different boundaries

1. **Exact-input exclusion** withholds the sentence as a whole. It can leave highly informative labeled constituents available.
2. **Targeted removal with matched replacements** removes certain related phrases and withholds other phrases of matched length and polarity in the comparison. It estimates the consequence of a particular exposure policy, not complete source independence.
3. **Whole-component allocation** keeps all inputs linked under a specified graph together. This reduces direct and transitive contact as defined, but changes the fitting sample and does not guarantee independence by review, author, paraphrase or film.

The project progressed through these three boundaries. Applying the last definition to the first experiment after the fact changes the question and cannot turn the original result into a protocol violation by itself.

## 35. How much did a sparse probe gain from familiar phrases?

**27 Dec · 14:21 analysis; 14:26 integration record UTC · Training-fold sparse diagnostic.** Before committing CPU time to paired Transformer fits, the project used a faster lexical model to check the direction of the effect. The key control was equal fit size and matching on phrase length and label. Otherwise a simple difference in available supervision could be mistaken for the benefit of matching the query.

**Evidence:** [PR53](https://github.com/maxxie114/sentiment-transformer-experiment/pull/53) · [experiments/training_span_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/README.md) · `span_probe.py` · `aggregate.json`

A non-root phrase is exposed when its complete sequence of at least four content WordPieces occurs as a contiguous span in any root assigned to the current query fold. **5,774/6,047 roots (95.49%)** contain such a span. This does not establish common tree ancestry, and some phrases may be generic. After removing exact duplicate non-root sequences, no complete root was duplicated in the phrase pool.

| Fit policy | Correct / 6,047 | Training-fold agreement | Signed-score MSE |
|---|---:|---:|---:|
| Remove matched unrelated-to-query-span rows (`placebo`) | 4,721 | 78.07% | 0.70118 |
| Remove exactly matched exposed rows (`matched_block`) | 4,547 | 75.19% | 0.73747 |
| Keep all expansion rows (`all`) | 4,706 | 77.82% | 0.70492 |
| Remove all exposed expansion rows (`purged`) | 4,546 | 75.18% | 0.73747 |

“Unrelated” in this table means **no exact qualifying containment match**, not proven semantic or review independence. Each matched pair removes one non-root training row per condition with the same original training-phrase label and exact token length. Query-root labels play no role in matching or fold construction. Source identities, lexical difficulty and resulting feature variance can still differ. The same relative penalty rule is used for each fit, not an identical absolute penalty.

- **Primary, placebo − matched block:** 206 correct only under placebo, 32 correct only under matched blocking. Net +174/6,047 = **+2.8775 pp**.
- **Secondary, all − purged:** 180 correct only with all rows, 20 only with purging. Net +160/6,047 = **+2.6459 pp**.
- The prior root-only count result, reused without refitting, was 4,506/6,047 (74.52%). All-exposure purging still leaves 40 more correct decisions (+0.66 pp) than that reference. This is unpaired context only. It is not a causal breakdown of the effect of expansion.

| Fold | Query roots | Roots with a span | Exposed non-roots | Matched drops per arm | Placebo correct | Blocked correct | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,175 | 1,128 | 8,172 | 8,172 | 907 | 869 | +38 |
| 1 | 1,244 | 1,180 | 8,248 | 8,246 | 983 | 950 | +33 |
| 2 | 1,205 | 1,155 | 7,780 | 7,778 | 936 | 909 | +27 |
| 3 | 1,209 | 1,153 | 8,037 | 8,036 | 929 | 893 | +36 |
| 4 | 1,214 | 1,158 | 8,133 | 8,132 | 966 | 926 | +40 |

40,364 of 40,370 **fold–phrase incidences** matched exactly. The same non-root can occur in different fold exposures, so these are not unique phrases. The matched and purged policies were identical in fold 0; their predictions were reused by fit-index digest. Overlapping training folds are not independent replications. No threshold search or significance claim.

The initial implementation stopped before completing the first fold because the penalty cross-check treated repeated WordPiece positions as distinct matrix coordinates. On a synthetic example the stored-entry sum of squares was 3 while the count matrix's squared norm was 5. Coalescing repeated IDs restores the intended multiplicities. Two specific regression tests now cover this case. The design, strata and thresholds did not change. No result from the failed run entered the comparison. The original script and log are retained privately.

## 36. A 10.31-point difference in a compact Transformer

**27 Dec · 14:26 design; training ended 14:43; result 14:44 UTC · Five training folds × two starts, not official SST.** The pre-fit time calculation initially counted one seed instead of two. It was corrected before fitting. The executed design produced **20 models, 23,776 optimizer updates and 40 saved states**. The verification account checked 11,888 matched update positions. This compact student was not a continuation of the width-256 distilled model. It had a 32-dimensional lexical table projected to 64 dimensions, two encoder blocks, four heads, and a 64-position cap. It inherited the WordPiece vocabulary but did not use pretrained neural targets for these runs.

**Evidence:** [PR54](https://github.com/maxxie114/sentiment-transformer-experiment/pull/54), [PR55](https://github.com/maxxie114/sentiment-transformer-experiment/pull/55) · `experiments/training_span_transformer_v1/prefit/` · `results-v1/README.md` · `span-net/net_core.py`

**When matching phrases were retained, the compact Transformer agreed with 90.90% of omitted training-root labels. With the matched phrases blocked, agreement fell to 80.59%. This is not a 90% SST benchmark result.** The same direction appeared in all ten paired fits. The official development set, historical internal roots and original SST, IMDb and Yelp tests were not evaluated. No new model qualifies for release.

| Training policy | Correct decisions / 12,094 | Agreement | Mean log loss |
|---|---:|---:|---:|
| Retain matching phrases (`placebo`) | 10,994 | 90.90% | 0.25456 |
| Block matched phrases (`matched_block`) | 9,747 | 80.59% | 0.52079 |
| **Retained − blocked** | **+1,247** | **+10.311 pp** | **−0.26623** |

The locked fold-stratified paired 95% interval was **[+9.501, +11.129] percentage points**. The reported denominator is 6,047 distinct training roots each predicted once per seed per policy, not 12,094 independent sentences. Retention gave 1,510 correct-only decisions against 263 correct only with blocking. It helped on both starts for 459 roots and hurt on both for 48. On 18 roots the effects opposed one another. The remaining roots either changed on just one start or had unchanged correctness.

| Seed | Blocked correct / 6,047 | Retained correct / 6,047 | Retained-only / blocked-only | Difference |
|---|---:|---:|---:|---:|
| 601 | 4,872 | 5,497 | 756 / 131 | +10.336 pp |
| 607 | 4,875 | 5,497 | 754 / 132 | +10.286 pp |

| Fold | Query roots | Blocked correct, 601 / 607 | Retained correct, 601 / 607 | Mean Δ pp |
|---|---:|---:|---:|---:|
| 0 | 1,175 | 911 / 933 | 1,065 / 1,068 | +12.298 |
| 1 | 1,244 | 989 / 991 | 1,132 / 1,132 | +11.415 |
| 2 | 1,205 | 986 / 966 | 1,095 / 1,092 | +9.751 |
| 3 | 1,209 | 975 / 972 | 1,091 / 1,091 | +9.719 |
| 4 | 1,214 | 1,011 / 1,013 | 1,114 / 1,114 | +8.402 |

### Post-hoc: does the gap vary with the amount of text shared?

For each query root, take the longest complete training phrase **present only in the retained condition** and divide its length by the root’s capped content length. Special boundary tokens are excluded. No phrase is counted just because an unrelated word is shared. This grouping was chosen after seeing the primary result. It uses saved decisions, not another model pass.

| Longest exchanged span / root | Roots | Blocked | Retained | Δ pp | Retained-only / blocked-only |
|---|---:|---:|---:|---:|---:|
| No qualifying exchanged span | 273 | 83.88% | 82.97% | −0.92 | 20 / 25 |
| Above 0, below 50% | 497 | 79.07% | 82.39% | +3.32 | 78 / 45 |
| 50% to below 90% | 3,001 | 80.14% | 89.39% | +9.25 | 704 / 149 |
| At least 90% | 2,276 | 81.13% | 95.72% | +14.59 | 708 / 44 |

The largest observed difference was in roots with almost all their text available as a labeled phrase. The small no-span group went in the opposite direction. This is a useful warning, not a causal dose–response estimate: groups differ in sentence length, lexical coverage, difficulty, annotation and potentially other ways. A phrase match does not establish tree ancestry or guarantee that its label equals the whole sentence's.

- **Original training data only.** The earlier sparse audit, PR53 assigned five folds by a deterministic digest of sorted content WordPiece IDs. The same 6,047 training roots and 60,163 distinct non-root sequences are used here. All ten training-index digests matched. The inherited training cache had previously excluded exact known overlaps; no separate evaluation inputs were accessed for this trial.
- **Exposure definition.** A complete non-root of at least four WordPieces appears contiguously within an omitted root. 5,774 of 6,047 roots contained a qualifying span. Across folds, 40,364 of 40,370 exposed fold–phrase incidences could be paired exactly with non-exposed rows. Six unmatched incidences remained in both conditions. Blocking was extensive, not absolute. The query text determines the diagnostic intervention; its label cannot determine training matches. Each withheld root is fit data only in the other folds, with each fit starting afresh.
- **Student.** The locked implementation, PR54 adds a two-block 64-wide, four-head Transformer with a learned 32→64 lexical projection, 1,062,786 parameters. It inherits pretrained WordPiece tokenization, **not** prior neural weights or teacher supervision. Four full passes, batch size 192, no early stopping. Within each pair the initial state, all training slot labels and lengths, masks, schedules and stochastic streams match. The intentionally exchanged input text differs. This is an internal diagnostic, not a replacement for the prior 9.61M-parameter deployment model.
- **Interpretation.** The earlier sparse count model showed +2.8775 pp under the same exposure contrast. The new gap is larger. This is not an isolated architectural effect: the learners and optimization differ. The measured gap does not quantify bias in any other historical model or prove contamination of the official benchmark. Do not subtract it from a dev/test score or use it as a model-improvement claim.

The measured difference applies to these matched fits. It is not a correction factor to subtract from a previous dev or test result. A retained phrase can provide the right or the wrong polarity cue, which is why the next analysis stratified by agreement.

## 37. The longest exchanged phrase could help or hurt

**27 Dec · 14:51–14:55 UTC · Cached training-fold predictions.** A simple memorization account would predict that retaining the phrase pulls decisions toward its own label, whether or not that label is right for the complete sentence. The audit selected a phrase without consulting its polarity to break ties. Only after that selection did it compare agreement and disagreement. This is a stratified diagnostic of an existing experiment, not a new randomized assignment of phrase polarity.

**Evidence:** [PR56](https://github.com/maxxie114/sentiment-transformer-experiment/pull/56) · [experiments/training_span_transformer_v1/polarity-audit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/README.md) · `aggregate.json` · `checked.json`

Across the 5,774 training roots with a qualifying exchanged phrase, agreement **with the phrase label itself** rose from 9,195/11,548 (79.62%) when blocked to 10,639/11,548 (92.13%) when retained. That is +12.50 points, with 1,586 decisions switching toward the phrase and 142 away. The mean softmax score assigned to that label rose by 11.65 points. This comparison uses the selected phrase as the reference, not the root answer. It is not a measure of sentence accuracy.

The selected phrase and whole-sentence labels agreed on **5,373/5,774 roots (93.06%)**. That high agreement explains why moving toward a phrase label can improve the overall internal score while harming the contrasting cases. It describes an annotation relationship, not a model achievement.

We fixed the analysis rules after the earlier results were known, before computing these tables. For the strict analysis, take the distinct longest exchanged phrases. If they all have the same polarity, classify it as agreeing or conflicting with the complete sentence's label. The mixed-tie group fell below the 30-root reporting minimum, so we withhold its size and outcomes and coarsen the other strict groups as planned. Among roughly 5,400 agreeing roots, agreement rose **about 13 points**, and the mean score assigned to the sentence label rose about 12 points. Among roughly 400 conflicting roots, these changes were **about −12 and −11 points**, respectively.

For the exact tables below we use the separate prespecified **label-blind tie rule**: select the smallest salted digest of the longest eligible phrase's token sequence, breaking any digest tie by IDs. This includes every exposed root. The choice does not use either label or a prediction. The sentence label is used only after selection, for the retrospective groups and evaluation.

| Longest selected phrase | Distinct roots | Blocked | Retained | Difference | Retained only / blocked only correct |
|---|---:|---:|---:|---:|---:|
| Same label | 5,373 | 82.27% | 94.82% | +12.54 pp | 1,442 / 94 |
| Opposite label | 401 | 55.86% | 43.89% | −11.97 pp | 48 / 144 |
| No exchanged phrase | 273 | 83.88% | 82.97% | −0.92 pp | 20 / 25 |
| **All training roots** | **6,047** | **80.59%** | **90.90%** | **+10.31 pp** | **1,510 / 263** |

Each root has two starts per policy; cells count root–start decisions, not independent sentences. Contrasts use unrounded rates. The three contributions to the prior net count are **+1,348 − 96 − 5 = +1,247** out of 12,094 paired decisions. The mean softmax score assigned to the correct sentence label changed by +11.72 points for agreeing roots, −10.80 for conflicting roots and −0.89 for roots with no exchanged phrase. These are changes in model outputs, not evidence of calibration.

As a coverage check, on exchanged spans covering 50% to less than 90% of the root, the same-label difference was +11.51 pp and the opposite-label difference was −15.48 pp. The direction was not confined to the near-complete overlaps.

The effect is consistent with predictions shifting toward exposed phrase polarity, but it does not establish literal memorization. The two fits differ in thousands of phrases at once. Even the no-span subset can change because training examples elsewhere changed. Agreement with the phrase is algebraically related to agreement with the sentence for binary labels; it is a different reference, not independent confirmation. The prior paired fits share training data, and the exposure question was chosen after inspecting earlier results. No new significance test, best-case selection or selection of weights was performed.

## 38. Spelling features and the importance of a second comparator

**27 Dec · 14:55 report UTC · Training-root lexical diagnostic.** The spelling study asked whether related token strings supply useful information beyond counts, not whether arbitrary features can make predictions worse. The distinction between real versus rotated features and real versus no additional features became the template for several later three-way decisions.

**Evidence:** [PR57](https://github.com/maxxie114/sentiment-transformer-experiment/pull/57) · [experiments/training_spelling_screen_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/README.md) · `aggregate.json`

**Stop this feature proposal.** Genuine spelling features gave 42 more correct training-root decisions than a matched rotation, but only **2 more out of 6,047** than the archived count-only model. The fixed decision rule required at least 31 more than each comparator. Comparing only with the weaker rotated control would overstate the case for a Transformer trial.

| Representation | Correct / 6,047 | Agreement | Signed-score MSE |
|---|---:|---:|---:|
| WordPiece identity and actual character trigrams | 4,548 | 75.21% | 0.72876 |
| WordPiece identity and rotated character trigrams | 4,506 | 74.52% | 0.74879 |
| Archived WordPiece counts only, same exclusions | 4,546 | 75.18% | 0.73747 |

**Primary:** real minus rotated +0.695 percentage points: 328 correct only under the actual spelling map, 286 only under the rotated map. **Secondary:** real minus ordinary identity counts +0.033 pp. That is a net difference in totals, not necessarily two individual switches. Only the previous count aggregate is available here; no claim about its paired switches is made.

On the 1,789 roots containing at least one eligible ID absent from that fold’s fit set, real versus rotated gave **1,321 vs 1,306**, +0.84 pp (103 gains, 88 losses). On the other 4,258 it gave **3,227 vs 3,200**, +0.63 pp (225 gains, 198 losses). These are descriptive slices. They do not establish that spelling resolves unfamiliar words, and there is no archived count-only result for either slice.

### What was controlled

1. Reconstruct the exact five **`purged`** training memberships from PR53 and its verified archive. Omit each complete query root and remove every distinct non-root input of at least four content WordPieces found contiguously inside a query root. This includes the six unmatched fold–phrase incidences retained in the earlier matched comparison. Removal depends on input content, not query sentiment. Two independent membership algorithms and all five fit-index digests agreed. The rule is not full review or source-tree separation; shorter overlaps and related text can remain.
2. Retain unmodified token identities for ineligible entries. On each eligible ID split unit squared norm equally between its unique identity and the normalized bag of distinct boundary-marked character trigrams. The vocabulary provides **25,652** eligible entries and **6,005** distinct trigrams. For the sham, rotate only the spelling component within 38 exact groups defined by initial/continuation role, letter length and number of distinct trigrams. Five singleton groups cannot move. This preserves sparsity and norms, but not frequency-weighted co-occurrence or the resulting training penalty. The segmentation vocabulary is fixed, not built from the withheld folds.
3. Use PR53’s training-centered ridge rule with the same intercept, length scaling, regularization rule and strict sign prediction in every new fit. The fully purged count reference (4,546) comes from the saved PR53 result, not the 4,506 root-only reference in an earlier readout. The new rotated condition also happened to produce 4,506; they are different experiments.

## 39. Can dense phrase families be downweighted?

**27 Dec · 14:58 pre-fit; 15:01 result UTC · Fold 0 only, student reweighting.** The first fold had a special property under the existing removal procedure: the control had removed every qualifying match in that fold. It was an economical place to test reweighting within the remaining fit. The study reused the ordinary comparator and trained new aligned and rotated weights. It was not a five-fold trial, and apparent improvements in family balance or log loss were not substitutes for the fixed accuracy criteria.

**Evidence:** [PR58](https://github.com/maxxie114/sentiment-transformer-experiment/pull/58), [PR59](https://github.com/maxxie114/sentiment-transformer-experiment/pull/59) · `experiments/training_family_weight_v1/prefit/` · `results/README.md`

| Loss weighting | Seed 601 correct | Seed 607 correct | Pooled correct / 2,350 | Agreement | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Intact family weights | 909 | 937 | 1,846 | 78.553% | 0.57166 |
| Same weights rotated within strata | 915 | 942 | 1,857 | 79.021% | 0.57685 |
| Uniform, cached from earlier fits | 911 | 933 | 1,844 | 78.468% | 0.58080 |

| Contrast (left − right) | Correct only on left / right | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Family − rotated (primary)** | 69 / 80 | −0.468 pp | [−1.447, +0.511] | −0.00520 |
| Family − uniform | 74 / 72 | +0.085 pp | [−0.979, +1.149] | −0.00915 |
| Rotated − uniform | 69 / 56 | +0.553 pp | [−0.340, +1.447] | −0.00395 |

Family weighting lost to rotation on both starts (−6 and −5). Relative to the earlier uniform endpoints it lost two decisions on seed 601 and gained four on 607. The rotated control is not a retrospectively selected candidate. The prespecified rule required intact weights to beat both comparators at both starts, add at least 12 correct decisions relative to **each** in aggregate, and have no worse mean log loss than either. Only the loss requirement passed. These results do not establish that all forms of reweighting are ineffective.

- Fold 0 was the only PR54 matched-block fold with exactly the PR53 fully purged training membership. No qualifying contained phrase remained from the omitted roots. This does not exclude shorter overlaps, related reviews or alternative segmentation, and it is not proof of tree-disjointness. The earlier outcomes were already known. Limited storage constrained this to a one-fold pilot.
- All three methods used 56,863 fit examples, including 4,872 complete training roots. A non-root sequence of at least four content WordPieces counted as eligible if it occurred in exactly one fit root. This is a containment proxy; ancestry is not assumed. The active treatment assigned eligible phrases inverse-square-root weights by the number of eligible phrases in their family and normalized them to mean one within training label × exact length. Only fit examples and their own labels entered weighting. The sham rotated those weights deterministically within each stratum. The complete weight distribution per stratum stayed fixed; the mapping to rows changed. Root weights and all ineligible examples stayed at one.
- There were 31,577 eligible phrases and 4,626 nonempty families across 110 strata. Between intact and rotated assignments 29,292 weights differed. The coefficient of variation of total **eligible phrase weight per family** fell from 0.612 under uniform weighting to 0.351 under intact weighting, versus 0.628 under rotation. This confirms the intended redistribution, not similar gradient magnitudes or better generalization. Batch weight sums can differ. Weighting was applied before averaging over the number of batch examples, not divided by the weight sum.
- Four new random-initialization Transformers used the original fixed two starts, two blocks, 64-wide hidden representations and 1,062,786 parameters. They inherited the pretrained WordPiece vocabulary only, **no pretrained weights or teacher targets**. Masks, labels, learning rates, epoch ordering and dropout randomness matched the two previous uniform fits. The uniform endpoints used the framework's mean reduction; minor numerical differences from averaging a vector of weighted losses cannot be ruled out. They were not retrained or run again.

The four new fits involved 4,752 optimizer updates and 12 closed reservations. Both starts lost to rotation. This was a stopped pilot, not an estimate over all five folds.

## 40. What could a future 90% result mean?

**27 Dec · 15:07–15:13 UTC · Statistical planning only.** As the training proxy approached or exceeded some attractive thresholds, a separate planning exercise made the reporting standard explicit. The exact bound below is for a specified independent experiment. It is not a new score, a post hoc requirement imposed on the 1,821 original sentences, or a reason to call two starts on one example two independent observations.

**Evidence:** [PR60](https://github.com/maxxie114/sentiment-transformer-experiment/pull/60) · [experiments/independent_evidence_planning_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/README.md) · `analysis.json` · `checked.json`

**900 correct out of 1,000 is a 90% observation. It is not a one-sided 95% lower bound of 90%.** For a fixed model and 1,000 genuinely independent binary items, that exact lower bound is **88.30%**. The first count sufficient to reject a population success rate of at most 90% at the one-sided 5% level is **916**. The difference matters when communicating results.

| Independent binary units | Correct for an observed 90% | One-sided 95% lower bound there | Correct for stronger statement | Chance of meeting stronger count if true rate is 92% |
|---|---:|---:|---:|---:|
| 100 | 90 | 83.63% | 96 | 9.03% |
| 250 | 225 | 86.31% | 234 | 21.03% |
| 500 | 450 | 87.51% | 462 | 41.08% |
| 1,000 | 900 | 88.30% | 916 | 70.41% |
| 1,500 | 1,350 | 88.63% | 1,370 | 84.12% |
| 2,000 | 1,800 | 88.83% | 1,823 | 92.37% |

At a hypothetical true rate of 90%, 1,000 independent items give a 52.66% chance of observing at least 900 correct, but a 4.85% chance of at least 916. For any finite independent sample, even zero errors cannot establish perfect population accuracy.

### Why more sentences need not mean more independent evidence

Suppose 1,000 sentences come from 100 independent groups of ten. Within each group, with probability ρ all ten results come from one shared Bernoulli outcome; otherwise all ten are drawn independently. This mathematical illustration has within-group correlation ρ, but it is not an empirical model of movie reviews. The same correlation can arise from other joint laws with different tails.

| ρ | False positive probability at the independent cutoff of 916 when p = 90% | Critical count under this exact group law | Power at p = 92% under that count |
|---|---:|---:|---:|
| 0 | 4.85% | 916 | 70.41% |
| 0.10 | 11.05% | 921 | 51.08% |
| 0.30 | 20.29% | 929 | 32.31% |
| 1 | 32.09% | 960 | 9.03% |

Only attainable success counts are reported. With perfect dependence, 960 corresponds to 96 of 100 independent groups, not 960 independent events. Do not transplant these illustrative thresholds into real reviews. Unequal groups, shared films, authors, outlets and sampling probabilities need a defensible design and prespecified grouped analysis. Variance-equivalent sample counts in the JSON illustrate precision only, not a replacement binomial sample size.

The contemplated evaluation required an approved population, sampling rule, clear rights, overlap and group definitions, independent votes, a fixed sample size and a single committed candidate. A paired comparison with v0.5.0 would address a relative difference, not an absolute 90% floor. No observations were collected for this planning calculation.

## 41. A zero-start shared lexical basis

**27 Dec · 15:09 design; 15:13:44 training end; 15:15 result UTC · Fold 0 only, compact Transformer.** Sharing information between related token types might help rare ones. Starting the additional pathway at zero made the initial behavior easier to compare. The rotated version controlled some of the extra machinery, but it proved a poor stand-in for the production alternative of doing nothing. This is why the decision rule had required both comparisons from the outset.

**Evidence:** [PR61](https://github.com/maxxie114/sentiment-transformer-experiment/pull/61), [PR62](https://github.com/maxxie114/sentiment-transformer-experiment/pull/62) · `experiments/lexical_basis_v1/prefit/` · `results/README.md`

| Training method | Seed 601 correct | Seed 607 correct | Pooled correct / 2,350 | Agreement | Mean log loss |
|---|---:|---:|---:|---:|---:|
| Aligned lexical sharing | 914 | 937 | 1,851 | 78.766% | 0.55598 |
| Rotated lexical sharing | 885 | 912 | 1,797 | 76.468% | 0.61078 |
| Ordinary student, cached control | 911 | 933 | 1,844 | 78.468% | 0.58080 |

| Contrast (left − right) | Correct only on left / right | Δ agreement | Descriptive paired 95% interval | Δ log loss |
|---|---:|---:|---:|---:|
| **Aligned − rotated (primary)** | 159 / 105 | +2.298 pp | [+0.809, +3.787] | −0.05480 |
| Aligned − ordinary | 131 / 124 | +0.298 pp | [−1.149, +1.745] | −0.02483 |
| Rotated − ordinary | 98 / 145 | −2.000 pp | [−3.404, −0.596] | +0.02997 |

The aligned student surpassed both alternatives on both starts and reduced pooled log loss relative to both. Those two conditions passed. Its agreement improvement over ordinary training was below 2.0 percentage points, so the minimum-effect condition failed. This does not prove there is no effect. No rank, scale, seed or permutation tuning follows from this screen.

Each compact Transformer began at exactly the existing random student weights. Its train-time token lookup was `E[i] + Z[i]A`: a trainable token vector plus a shared correction. A began as a zero matrix, so the effective student at step zero was identical across conditions. Z contained the fixed, centered, row-normalized input vocabulary from the pretrained SST-2 DistilBERT teacher. The matched control permuted these same rows among IDs in the same fit-frequency and WordPiece-continuation strata. The permutation moved all 30,418 eligible IDs across 29 strata. Training used ordinary smoothed classification loss, not sentence-level teacher labels or the preceding family weights. Both arms had 1,087,362 trainable parameters during learning. Shared updates allow gradients from one token to affect other tokens. The control matches the feature multiset, not the training geometry or word meanings.

Each final correction was merged into the student token table. Reconstruction checked all 30,522 rows per model against a separate float64 calculation (maximum absolute error <1.85 × 10⁻⁷), including exact preservation of rows 0–103. All four resulting standalone student identities were sealed together **before** query scoring. The scorer rebuilt those exact tables, loaded the original 1,062,786-parameter architecture strictly, and used that model alone. Neither teacher vectors nor the extra trainable matrix are needed by this folded model at prediction time. The offline reconstruction of the folded weights does require the pinned basis. No weights are published.

The post hoc analysis found −1 net correct versus ordinary on the 346 roots with at least one absent content ID and +8 on the 829 roots with every ID seen. This was not evidence that the proposed mechanism primarily repaired missing vocabulary.
