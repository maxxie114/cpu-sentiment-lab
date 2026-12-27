# A lexical model corrected student errors across all five training folds

**The fixed probability average improved on the compact student by 2.16 percentage points. The lexical classifier alone did better than either the student or the average.** The comparison passed all six conditions for *testing* whether that signal can be transferred to one Transformer. It has not yet shown that a student can learn it.

This is **training-fold analysis only**: 6,047 original training sentences, two previously scored compact student starts, and new linear classifiers. No student was run again. A pooled decision is an ensemble diagnostic, **not a Transformer accuracy result**. The [pre-fit design](https://pub.hyperagent.com/api/published/pbf01MAW1EYNZ_7JMN8NKB6T284R5C/sst-lexical-complement-prefit-v1.zip) fixed the model, equal probability average, comparisons and resource decision in advance. Earlier fold results were known. There was no original dev, historical internal or test evaluation. No release or nominee change.

## Same training rows as each student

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

The primary difference is **261 additional correct decisions** against the 121 required. The lexical model and the student frequently disagree. With equal probabilities, 395 student errors were corrected and 134 previous successes became errors. Relative to using the ratio classifier by itself, however, that average was **1.06 points lower**. A better average than the student does not prove that the two methods create a better predictor than the best component. Nor does this identify log-count scaling as the important ingredient: plain lexical accuracy was only two decisions lower, and both scaling contrasts include zero in their descriptive intervals.

### All folds and starts

| Fold | Roots | Ratio correct | Plain correct | Student correct, two starts | Ratio average correct | Plain average correct | Primary Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,175 | 982 | 990 | 1,844 | 1,913 | 1,911 | +2.94 pp |
| 1 | 1,244 | 1,036 | 1,039 | 1,980 | 2,039 | 2,021 | +2.37 pp |
| 2 | 1,205 | 1,006 | 1,009 | 1,952 | 1,981 | 1,985 | +1.20 pp |
| 3 | 1,209 | 1,006 | 993 | 1,947 | 1,997 | 1,994 | +2.07 pp |
| 4 | 1,214 | 1,038 | 1,035 | 2,024 | 2,078 | 2,068 | +2.22 pp |

Seed 601 improved from 4,872 to 5,001 (199 gains, 70 losses). Seed 607 improved from 4,875 to 5,007 (196 gains, 64 losses). Each denominator is 6,047. The pooled difference weights roots equally, not folds equally.

## Residual-overlap sensitivity

The primary comparison uses exactly the [PR55 `matched_block` memberships](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0). These remove 40,364 of 40,370 fold–phrase incidences: exact contained non-root inputs of at least four content WordPieces. The six unmatched incidences are distributed 0, 2, 2, 1, 1. Using the [PR53 complete purge](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) **on the lexical side only** yielded 5,069/6,047 for ratio and 5,066/6,047 for plain. The ratio average changed three decisions, reaching 10,011/12,094 and **+2.183 pp** versus the same student [+1.769, +2.588]. The plain average changed one, reaching 9,980/12,094. Fold zero was reused by fit-index digest rather than refit.

The old students did not change, so the sensitivity is not a completely purged student evaluation. Exact containment does not prove tree ancestry or eliminate shared reviews, paraphrases, shorter fragments or common sources. No clean independent data appeared through this analysis.

## Decision and implications

All required conditions passed: at least +1.00 pp, positive direction on both starts and at least four folds (observed five), lower log loss, more correct than the plain average, and positive lexical-side purge sensitivity. Passing this heuristic is not a statistical decision about deployment. The most useful follow-up is a prospectively controlled **single-student transfer** test against both ordinary training and a matched sham. Auxiliary targets must be built from permitted fit data only, never from an omitted root's true label or a model that trained on it. Do not use any inference-time blend in the student evaluation.

## Verification and limitations

- Model: sparse logistic regression over **binary WordPiece unigrams and ordered adjacent bigrams**, either scaled by smoothed class log-count ratios or unscaled. Features and class counts fit separately on each roster. Row L2 normalization, then intercept. Fixed summed logistic loss plus 0.25/2 times squared parameter norm, including intercept. This is inspired by [Wang and Manning (2012)](https://aclanthology.org/P12-2018/), not their exact loss or benchmark. The [compact student protocol](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) and lexical models inherit pretrained WordPiece segmentation only. No neural teacher targets or weights.
- Five folds × two roster policies yield nine distinct fit sets and 18 new fits. Vocabulary sizes were 78,225–78,624 with no empty query rows. Independent feature reconstruction verified all nine fit dictionaries and 18 scaling commitments. Newton-CG and L-BFGS-B agreed on every one of 21,838 distinct lexical decisions; the largest margin discrepancy was below 1.05 × 10⁻⁶. The smallest absolute primary margin was greater than 0.00017, against a maximum gradient-based optimization radius below 3.50 × 10⁻⁹. This checks numerical convergence, not generalization.
- All fits were committed before joining the 12,094 cached student decisions. A second implementation checked the scalar probability averages, integer switches, losses, gate and all 12 paired intervals. The 20,000 draws resample roots within folds, carrying both starts, methods and policies together. A further public numerical convolution of the empirical paired patterns checked both primary intervals to within one net decision at each endpoint. The intervals depend on the fixed fitted models and selected folds, not retraining, publication/source sampling or adaptive method selection.
- Fit segments took 107.79 wall seconds and 213.83 CPU seconds; peak RSS was 397.33 MiB. This excludes shared preparation and separate scoring, checks and packaging. An initial import check found a module-name collision before real fitting; the final `nb_trial.py` name and its 21 synthetic tests were locked before launch. No failed or repeated real fits. The private recovery copy was re-downloaded and verified against 83 original files. No individual data, margins, lexical weights, neural checkpoints or private file references are distributed.

[Report including every comparison and fold](evidence/report.json) · [Joint patterns](evidence/patterns.json) · [Numerical freeze](evidence/freeze.json) · [Score audit](evidence/audit.json) · [Feature check](evidence/features.json) · [Tests](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_lexical_results.py
python -B -m unittest -v test_lexical_results
# Optional: external lock, PR53 and PR55 checks
python -B verify_lexical_results.py --protocol /path/to/prefit/protocol.json \
  --sparse /path/to/PR53 --previous /path/to/PR55/evidence
```

The public verifier and 23 tests need only the Python standard library. They recompute the aggregate consistency checks, paired arithmetic, numerical bounds and empirical distribution checks, not private predictions or row-ordered random draws. `verify_lexical_lock.py` and `protocol.json` are verbatim copies from the pre-fit package; run the lock checker in the original pre-fit directory. `check_features.py` is only for an authorized private operator with NumPy, SciPy, PR53 on `PYTHONPATH` and the original training cache and fit records. Suggested location: `experiments/training_lexical_complement_v1/results/`.
