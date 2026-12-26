# SST Transformer research follow-on: confidence selection and unlabeled pretraining

This additive supplement is delivered against merged PR #13 of `sentiment-transformer-experiment`; the pretraining job began on PR #12 before that merge. It does not change the v0.5.0 recommendation, v0.6.0 assets, IMDb document test or Yelp sentence outcomes. All student checkpoints are SST development-only; the original SST test was not reopened.

## Random initialization and additional unlabeled pretext data

Fresh identical Transformer initialization for both arms; the replaced-token arm used 36,000 unlabeled movie snippets for two epochs, plus 1,024 pretext-internal sentences. The detector is removed for SST. Both arms used the same downstream train rows, cached teacher objective, update counts and internal checkpoint-selection rule. The pretext arm receives extra data and compute; this is not a compute-matched claim.

| Arm | Checkpoint | Train-internal accuracy | Original SST dev | Dev CE | Downstream checkpoint wall s |
|---|---|---:|---:|---:|---:|
| no-pretext | root E1 | 91.78% | 79.36% (692/872) | 0.7329 | 457.9 |
| unlabeled-pretext | expanded E3 | 91.32% | 79.36% (692/872) | 0.7178 | 470.4 |

Development difference: **+0 sentences**, +0.00 pp. Pretext training checkpoint wall time 192.3 s. Pretext-internal token replacement balanced accuracy went from 62.08% to 65.82%; that is not sentiment accuracy.

## Reuse existing teacher cache: confidence selection

Stratum-matched same-size random vs highest-margin selections: 13,197 snippets per arm, 7,932 shared. Original SST dev **81.08%** vs **82.22%**. Same prior random-origin feature student. Teacher margins were not assumed to be calibrated.

## Exploratory development-only error slices

| Slice | n | Incumbent | High margin | No pretext | Unlabeled pretext |
|---|---:|---:|---:|---:|---:|
| all_rows | 872 | 81.65% | 82.22% | 79.36% | 79.36% |
| contrast | 165 | 72.12% | 74.55% | 72.12% | 72.73% |
| long_21_plus | 392 | 78.32% | 80.36% | 75.00% | 76.02% |
| negation | 180 | 71.67% | 72.78% | 69.44% | 72.78% |
| short_to_10 | 144 | 88.19% | 86.81% | 85.42% | 89.58% |
| superlative_intensity | 89 | 83.15% | 85.39% | 79.78% | 78.65% |

Paired descriptive intervals on repeatedly used SST dev (not a fresh significance test):

- `stratified-high-margin_minus_stratified-random`: +1.15 pp, exact-group 95% interval [-0.23, +2.64] pp.
- `unlabeled-pretext_minus_no-pretext`: +0.00 pp, exact-group 95% interval [-2.18, +2.18] pp.

95 examples were wrong for all five compared snapshots; this is not a noise-floor or irreducible-error estimate. The regular-expression subsets overlap, are not causally isolated, and the development set has been used repeatedly. Historically, the incumbent has 81.65% original SST dev and 82.76% known secondary original test. No new test result is claimed.


Recovery record: Original run lacked load_bundle import at post-training dev serialization. Only import added; all training and selection protocol unchanged. Resume from phase-end durable checkpoint.


## Train-tree structural ranking, original SST development only

2,216 genuine gold polarity reversals from verified train trees; same class-matched child texts and root replay, with only the relationship shuffled in control.

| Arm | Original SST dev | Frozen negation slice |
|---|---:|---:|
| shuffled-same-label-child | 81.19% (708/872) | 70.00% (126/180) |
| true-parent-child | 81.54% (711/872) | 72.22% (130/180) |

The original train-tree mirror position check was rejected; exact normalized content-and-label multisets then matched all 8,544 official training roots. Only that verified alignment was used. No tree is used at inference, and no test was opened.
