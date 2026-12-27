# Does lexical supervision help on less familiar combinations?

**Yes, in the observed training folds.** On the half with more unfamiliar adjacent WordPiece pairs, aligned lexical supervision produced 71 more correct decisions than ordinary training: **+1.457 percentage points** (descriptive paired 95% interval +0.595 to +2.319). The gain on the more familiar half was +0.616 points. The **difference in gains** was +0.842 points, with an interval from −0.267 to +1.950. The first finding does not establish that unfamiliar combinations benefit *more*.

The improvement is not confined to the more familiar half. But the less familiar sentences were still harder: aligned accuracy was 79.823%, against 85.489% on the more familiar half. A gain within a group and the remaining performance gap between groups answer different questions.

This is a post hoc analysis of the **same 4,872 omitted training sentences** as [PR67](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b). It adds no new predictions, trained models or independent evidence. The [plan](PLAN.md) was fixed with earlier overall results known, before computing the group assignments and comparing outcomes. The groups were sealed before any cached predictions or reference labels were opened for this analysis.

## What counts as unfamiliar?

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

## Student performance

The PR67 student is a randomly initialized Transformer using pretrained WordPiece segmentation and training-only lexical supervision. Aligned training used probabilities from inner lexical classifiers that omitted the receiving overlap group. Rotation reassigned those same probability values within matched strata. Ordinary training used smoothed gold labels. **All three used a single Transformer at inference**, with no lexical model or ensemble. The balanced rows are subsets of the full rows, not extra observations.

| Sample | Group | Decisions | Aligned correct | Ordinary correct | Rotated correct |
|---|---|---:|---:|---:|---:|
| Full | Less familiar | 4,872 | 3,889 (79.823%) | 3,818 (78.366%) | 3,784 (77.668%) |
| Full | More familiar | 4,872 | 4,165 (85.489%) | 4,135 (84.873%) | 4,131 (84.791%) |
| Balanced | Less familiar | 2,434 | 1,969 (80.896%) | 1,951 (80.156%) | 1,914 (78.636%) |
| Balanced | More familiar | 2,434 | 2,067 (84.922%) | 2,061 (84.675%) | 2,051 (84.265%) |

Mean unsmoothed binary log loss (lower is better):

| Sample | Group | Aligned | Ordinary | Rotated |
|---|---|---:|---:|---:|
| Full | Less familiar | 0.44455 | 0.57024 | 0.50115 |
| Full | More familiar | 0.34513 | 0.41323 | 0.37324 |
| Balanced | Less familiar | 0.42419 | 0.53563 | 0.48939 |
| Balanced | More familiar | 0.35289 | 0.42571 | 0.38158 |

### Paired changes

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

### Variation by fold and initialization

Each result column gives **net correct decisions, start 601 / start 607**. The full less familiar group improved against ordinary in each fold when the two starts were pooled (+19, +9, +27, +16). The gain was not positive in every individual fit: one declined and one tied. Starts contribute +44 and +27 in total. On the balanced subset they contribute +11 and +7.

| Sample | Fold | Roots less / more | Ordinary less | Ordinary more | Rotation less | Rotation more |
|---|---:|---:|---:|---:|---:|---:|
| Full | 1 | 622 / 622 | +15 / +4 | -7 / -1 | +17 / +7 | -5 / +11 |
| Full | 2 | 602 / 603 | -5 / +14 | +7 / +6 | +16 / +16 | +5 / +1 |
| Full | 3 | 605 / 604 | +18 / +9 | +4 / +4 | +20 / +22 | +3 / +7 |
| Full | 4 | 607 / 607 | +16 / 0 | +9 / +8 | +9 / -2 | +3 / +9 |
| Balanced | 1 | 327 / 327 | +5 / 0 | -8 / -7 | +7 / -3 | -6 / 0 |
| Balanced | 2 | 303 / 303 | -7 / +3 | +4 / +2 | +8 / +8 | +6 / +3 |
| Balanced | 3 | 288 / 288 | +5 / +2 | +2 / +2 | +8 / +12 | -3 / +7 |
| Balanced | 4 | 299 / 299 | +8 / +2 | +7 / +4 | +10 / +5 | +2 / +7 |

### Split and evidence checks

We reconstructed the exact [PR53 purged fit membership](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) for each fold. Complete non-root training inputs of at least four pieces contained in an omitted sentence were removed. We did not use the earlier matched-block rosters with six residual exposures. Tuple sets and an independent integer representation matched every pair count and the [PR63](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) feature dictionary hashes for both feature maps. PR63 was used for public dictionary metadata, never its prediction rows.

| Fold | Fit inputs | Distinct fit pairs | Boundary fraction | Boundary ties less / more |
|---|---:|---:|---:|---:|
| 1 | 56,718 | 67,245 | 5/16 | 2 / 10 |
| 2 | 57,225 | 67,310 | 1/3 | 37 / 17 |
| 3 | 56,964 | 67,191 | 1/3 | 58 / 1 |
| 4 | 56,863 | 67,356 | 8/25 | 1 / 5 |

The same fraction occurred on both sides of every boundary. Tied sentences have the same measured novelty. We used the fixed salted digest and ordinal tie-breaker in the [plan](PLAN.md), not labels or scores. The odd folds with an odd sample count gave the extra sentence to the less familiar half; even folds with an odd count gave it to the more familiar half. The overall halves are exactly equal.

Only after reproducing the [sealed group receipt](membership.json) did the operator authenticate and open the 24 original PR67 student caches and select the 4,872 training references. All 29,232 cached decisions were independently checked. Counts, loss sums and paired switch patterns reconcile with the original receipts. The maximum group-level difference between scalar and vectorized mean loss was below 10⁻¹⁵. No new model or inference was run.

Each interval uses the full empirical distribution for resampling roots with replacement within each fold and half. Both starts travel together. We computed polynomial powers and independently summed individual draw distributions; all six sets of inverse-CDF endpoints matched. Intervals condition on the current grouping, fits and corpus. They do not account for related reviews, overlapping fit sets, other tokenizations, method selection or new model starts. No multiplicity adjustment was made for secondary contrasts. The subgroup results are not causal evidence about composition or language understanding.

**Implication:** retain the original aligned method as a research candidate, without promoting it to deployment. A future independent comparison should freeze the vocabulary, training dictionary and evaluation rules first, then examine familiarity as a prespecified secondary breakdown. The primary endpoint must remain all eligible examples, not a favorable subset. No evaluation nominee, deployment recommendation or ≥90% independent release criterion changes. No original development, historical internal, pilot endpoint, plain-ranking endpoint, SST, IMDb or Yelp test results were accessed for this diagnostic.

## Reproducibility

[Design](PLAN.md) · [Membership receipt](membership.json) · [Aggregate evidence](outcomes.json) · [Pooled summary](summary.json) · [Portable verification](verify_pairs.py) · [Tests](tests.log)

Run inside a new extraction. The first three commands need only Python and a checksum tool. The last test command also requires NumPy. The three optional reference arguments accept the [PR53 aggregate](https://pub.hyperagent.com/api/published/pbf01MAVY0VC4_1M4YBC789HX7N4N5/sst-training-span-audit-v1.zip), [PR63 results root](https://pub.hyperagent.com/api/published/pbf01MAW1PDH1_FMS1EWAAJVQFC0EX/sst-lexical-complement-results-v1.zip) and [PR67 results root](https://pub.hyperagent.com/api/published/pbf01MAW49NN5_80P51TQJNQ5WEBA7/sst-nested-replication-results-v1.zip).

```sh
sha256sum -c SHA256SUMS
python -B verify_pairs.py
python -B -m unittest -v test_pairs
python -B verify_pairs.py --sparse /path/to/PR53/aggregate.json \
  --lexical /path/to/PR63/results --students /path/to/PR67/results
python -B -m unittest -v test_census test_operator test_pairs
```

The public verifier checks the commitments, cohort arithmetic, subgroup totals, all paired changes, loss constraints, six intervals, full summary and 36 numerical rows. With the three public parents it also checks fit identities, query ordering, vocabulary hashes and the original outcomes. It cannot reconstruct individual assignments or predictions without the private training and score caches. `anchors.py` is an unmodified PR68 public-chain helper; this analysis uses its own plan digest in `cohorts.py` and `aggregates.py`. The private-operator entry points `cohorts.py` and `join.py` require absolute paths and unused output files outside the data and source directories. They are not an integration or CI step. No texts, individual token sequences, labels, predictions, weights or private storage links are included. Suggested path: `experiments/training_pair_novelty_v1/`.
