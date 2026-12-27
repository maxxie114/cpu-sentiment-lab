# Retaining a phrase helped when its label agreed with the sentence and hurt when it conflicted

The previous compact Transformer study found a **+10.31 percentage-point** difference on omitted **training** sentences when their labeled phrases remained available. That average hides a reversal. For sentences where the longest exchanged phrase had the opposite label, retaining the phrase **reduced** agreement with the complete sentence by **11.97 points**. The reduction appeared with both random starts and within all three nonempty coverage bands.

This is a **post-hoc analysis of the same training folds**, not a benchmark result, a causal decomposition or another model run. It does not satisfy an independent 90% release criterion.

## Which label did the predictions follow?

Across the 5,774 training roots with a qualifying exchanged phrase, agreement **with the phrase label itself** rose from 9,195/11,548 (79.62%) when blocked to 10,639/11,548 (92.13%) when retained. That is +12.50 points, with 1,586 decisions switching toward the phrase and 142 away. The mean softmax score assigned to that label rose by 11.65 points. This comparison uses the selected phrase as the reference, not the root answer. It is not a measure of sentence accuracy.

The selected phrase and whole-sentence labels agreed on **5,373/5,774 roots (93.06%)**. That high agreement explains why moving toward a phrase label can improve the overall internal score while harming the contrasting cases. It describes an annotation relationship, not a model achievement.

### Strict analysis and tie handling

We fixed the [analysis rules](DESIGN.md) after the earlier results were known, before computing these tables. For the strict analysis, take the distinct longest exchanged phrases. If they all have the same polarity, classify it as agreeing or conflicting with the complete sentence's label. The mixed-tie group fell below the 30-root reporting minimum, so we withhold its size and outcomes and coarsen the other strict groups as planned. Among roughly 5,400 agreeing roots, agreement rose **about 13 points**, and the mean score assigned to the sentence label rose about 12 points. Among roughly 400 conflicting roots, these changes were **about −12 and −11 points**, respectively.

For the exact tables below we use the separate prespecified **label-blind tie rule**: select the smallest salted digest of the longest eligible phrase's token sequence, breaking any digest tie by IDs. This includes every exposed root. The choice does not use either label or a prediction. The sentence label is used only after selection, for the retrospective groups and evaluation.

## Agreement with the complete sentence

| Longest selected phrase | Distinct roots | Blocked | Retained | Difference | Retained only / blocked only correct |
|---|---:|---:|---:|---:|---:|
| Same label | 5,373 | 82.27% | 94.82% | +12.54 pp | 1,442 / 94 |
| Opposite label | 401 | 55.86% | 43.89% | −11.97 pp | 48 / 144 |
| No exchanged phrase | 273 | 83.88% | 82.97% | −0.92 pp | 20 / 25 |
| **All training roots** | **6,047** | **80.59%** | **90.90%** | **+10.31 pp** | **1,510 / 263** |

Each root has two starts per policy; cells count root–start decisions, not independent sentences. Contrasts use unrounded rates. The three contributions to the prior net count are **+1,348 − 96 − 5 = +1,247** out of 12,094 paired decisions. The mean softmax score assigned to the correct sentence label changed by +11.72 points for agreeing roots, −10.80 for conflicting roots and −0.89 for roots with no exchanged phrase. These are changes in model outputs, not evidence of calibration.

| Seed | Agreeing: correct, blocked → retained | Difference | Conflicting: correct, blocked → retained | Difference |
|---|---:|---:|---:|---:|
| 601 | 4,415 → 5,087 | +12.51 pp | 227 → 182 | −11.22 pp |
| 607 | 4,426 → 5,102 | +12.58 pp | 221 → 170 | −12.72 pp |

## Does the sign survive comparable phrase coverage?

| Longest exchanged span / content length | Agreeing roots | Δ agreement | Conflicting roots | Δ agreement |
|---|---:|---:|---:|---:|
| Below 50%, nonzero | 407 | +4.91 pp | 90 | −3.89 pp |
| 50% to below 90% | 2,749 | +11.51 pp | 252 | −15.48 pp |
| At least 90% | 2,217 | +15.22 pp | 59 | −9.32 pp |

The direction persists in every band, although the highest-coverage conflict group has only 59 roots. Giving both groups the same observed distribution of coverage (497, 3,001 and 2,276 roots) yields **+12.41 pp** for agreement and **−12.05 pp** for conflict. Corresponding standardized changes in score assigned to the sentence label are +11.59 and −11.78 points. This standardization adjusts only for those three bands, not difficulty, vocabulary, annotation ambiguity, length within bands or review ancestry.

## What to do differently

**Build folds before expanding training phrases.** Keep source families together when provenance permits, then screen for remaining exact nested phrases using token content alone. Apply the same exclusion policy regardless of sentiment. In particular, *do not block only the phrases that disagree with a query answer*: doing so would use the answer to choose the training set. Report residual overlap and a root-only comparison when applicable. This is a safeguard for future internal comparisons, not an adjustment to earlier official results.

The effect is consistent with predictions shifting toward exposed phrase polarity, but it does not establish literal memorization. The two fits differ in thousands of phrases at once. Even the no-span subset can change because training examples elsewhere changed. Agreement with the phrase is algebraically related to agreement with the sentence for binary labels; it is a different reference, not independent confirmation. The prior paired fits share training data, and the exposure question was chosen after inspecting earlier results. No new significance test, best-case selection or selection of weights was performed.

## Data boundaries and verification

- [PR53 training-fold audit](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) fixed the five folds, matched removal sets and definition of contiguous spans. [PR54](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) fixed the compact Transformer study. These randomly initialized students used pretrained WordPiece segmentation but no pretrained weights or teacher targets. The unmodified [parent evidence ZIP](https://pub.hyperagent.com/api/published/pbf01MAVZEN2M_PQ6QX77HM9MV21KR/sst-training-span-transformer-results-v1.zip) has SHA-256 `5ef78a44574787fb331a8e62a6ac5171fa9a13cebadedacf47973d52e5ddc8d5`.
- For each fold only **matched exposed phrases** were eligible: a complete non-root training input of at least four WordPieces within a query root, present in `placebo` but absent in `matched_block`. Six unmatched fold–phrase incidences shared across policies were excluded from this definition. Repeated occurrences of the same phrase were not counted as separate choices. All lengths refer to capped content sequences without boundaries or padding.
- [Primary reconstruction](polarity.py) used two span enumerators, two exact pairing implementations and a descending longest-span check. [Independent reconstruction](check_cached.py) used the frozen PR53 code to form fit-set differences, NumPy for decisions and SciPy for probabilities. Both verified all ten fit rosters and 24,188 cached decisions; the maximum difference across 44 independently checked score means was 2.23 × 10⁻¹⁶ or less. See [results](aggregate.json), [second check](checked.json) and [tests](tests.log).
- No new inference or optimizer updates. No official development, historical internal or test evaluation. No teacher outputs, private dataset rows, predictions, model parameters or storage references are included. The existing nominee and deployment recommendation remain unchanged.

```sh
sha256sum -c SHA256SUMS
python -B verify_polarity.py
python -B -m unittest -v test_polarity test_public
# Optional: cross-check the three unmodified parent records
python -B verify_polarity.py --prior /path/to/parent-results/evidence
```

The public verifier and 33 tests use only the Python standard library. They check the source and result digests, historical tables, exact aggregate identities, suppression rules, complements and weighting. The public bundle cannot reproduce the private labels or per-root assignments. Only an authorized operator with the previous private training cache and query receipts can run `polarity.py` (NumPy) and `check_cached.py` (NumPy, SciPy and the exact PR53 directory on `PYTHONPATH`). See `--help` for inputs; give each a new output location. Suggested additive destination: `experiments/training_span_transformer_v1/polarity-audit/`.
