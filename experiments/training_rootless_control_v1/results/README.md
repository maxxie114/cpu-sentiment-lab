# Restoring rootless inputs recovered less than half of the previous deficit

**The primary ratio classifier gained 17 correct decisions on 6,047 training sentences** when every input from a component with no complete sentence was kept in training. The change was **+0.281 percentage points**, with a paired component interval that spans zero. On the narrower 4,872-sentence comparison used in the previous study, the same intervention recovered **19 of 67 net losses (28.36%)**. Recovering half required 34. This is a lexical diagnostic, not a Transformer score or evidence of independent performance.

A root is a complete training sentence. In the original graph, two inputs are linked when one complete input with at least four content pieces occurs inside the other or when their token multisets agree. A **rootless component** has no path to any of the 6,047 sentence roots under those rules. It is not simply a non-root row or a component without a query in one particular block.

### One change to the training sets

The [five grouped fits](https://pub.hyperagent.com/api/published/pbf01MAW6A10D_RT43EFAJJJPF9MQJ/sst-grouped-lexical-results-v1.zip) each withheld 13,242 inputs, including some rootless groups. We restored only the rootless rows that each fit had omitted. The same 18,075 rows from 13,889 groups now appear in every fit. We did **not** add 18,075 new examples to each fit. Each of these rows was absent from just one of the original five fits.

All five query sets and all root-bearing groups kept their prior assignments. No held root-bearing component or defined link crossed into its fit. The rootless groups are now shared training data rather than part of a five-way holdout. The intervention changes training size and composition together. It does not identify the value of arbitrary extra rows, prove that all examples are independent, or isolate leakage.

## Primary comparison: all 6,047 sentence roots

Each learner has one out-of-fold decision per sentence. “Repairs” are previously incorrect decisions that became correct; regressions went the other way. Accuracies are pooled over sentences, not averages of the five block percentages.

| View | Grouped correct | Restored correct | Repairs / regressions | Net | Δ accuracy (pp) | Component 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ratio | 4,976 (82.289%) | 4,993 (82.570%) | 69 / 52 | +17 | +0.281 | [-0.066, +0.643] |
| Plain | 4,990 (82.520%) | 4,993 (82.570%) | 63 / 60 | +3 | +0.050 | [-0.307, +0.419] |

The two learners reached the same correct count; that does not mean their decisions were identical. Ratio improved accuracy on four blocks and mean log loss on all five. Plain improved accuracy on three, tied on one and declined on one. Both pooled loss changes favored restoration, but neither accuracy interval excludes zero.

| View | Grouped loss | Restored loss | Δ loss | Blocks with positive accuracy change |
|---|---:|---:|---:|---:|
| Ratio | 0.39426 | 0.39164 | -0.00262 | 4/5 |
| Plain | 0.40060 | 0.39798 | -0.00261 | 3/5 |

## How much of the earlier decline returned?

This calculation uses only the **4,872 original nonpilot queries** in old folds 1–4. The comparator is the earlier fully purged PR63 fit, not a matched-block model. The two populations differ, which is why the primary +17 and the recovery numerator +19 are different. For ratio, 4,087 → 4,020 → 4,039 means **−67 + 19 = −48**. We measure a net count, not how many specific prior failures were reversed.

| View | Purged correct | Grouped correct | Restored correct | Net regained | Fraction regained | Still vs. purged |
|---|---:|---:|---:|---:|---:|---:|
| Ratio | 4,087 | 4,020 | 4,039 | +19 | 28.36% | -48 |
| Plain | 4,076 | 4,022 | 4,029 | +7 | 12.96% | -47 |

The prespecified descriptive half-recovery flag is **false** for ratio. The interval on the restoration change starts at exactly zero in this subset. The negative residuals versus the historical fits persist for both methods. The half-recovery rule uses the point count only; it does not establish a population bound. In particular, the residual is not a causal estimate of the effect of taking away related inputs.

| View | Paired comparison | Repairs / regressions | Δ accuracy (pp) | Component 95% interval (pp) | Δ loss |
|---|---|---:|---:|---:|---:|
| Ratio | Restored − grouped | 60 / 41 | +0.390 | [+0.000, +0.784] | -0.00302 |
| Ratio | Restored − purged | 134 / 182 | -0.985 | [-1.691, -0.224] | +0.02118 |
| Plain | Restored − grouped | 53 / 46 | +0.144 | [-0.261, +0.551] | -0.00320 |
| Plain | Restored − purged | 92 / 139 | -0.965 | [-1.866, -0.090] | +0.01728 |

## All five blocks

The old fit size was 52,968 in each new block. We confirmed both component membership and reachability from every root before opening the individual training references. The added rows were fixed by the graph, not their labels. The label counts below were computed after the joint freeze.

| Block | Queries | Rows restored | Positive restored | New fit | Positive fit |
|---|---:|---:|---:|---:|---:|
| 0 | 1,210 | 4,482 | 2,674 | 57,450 | 32,984 |
| 1 | 1,209 | 3,381 | 2,062 | 56,349 | 31,580 |
| 2 | 1,210 | 3,511 | 2,227 | 56,479 | 31,452 |
| 3 | 1,209 | 3,382 | 2,065 | 56,350 | 31,531 |
| 4 | 1,209 | 3,319 | 2,026 | 56,287 | 31,331 |

| Block | View | Grouped correct | Restored correct | Repairs / regressions | Net | Δ accuracy (pp) | Δ loss |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Ratio | 960 | 962 | 17 / 15 | +2 | +0.165 | -0.00030 |
| 0 | Plain | 982 | 979 | 10 / 13 | -3 | -0.248 | -0.00192 |
| 1 | Ratio | 986 | 990 | 12 / 8 | +4 | +0.331 | -0.00307 |
| 1 | Plain | 998 | 999 | 12 / 11 | +1 | +0.083 | -0.00298 |
| 2 | Ratio | 1,029 | 1,027 | 9 / 11 | -2 | -0.165 | -0.00503 |
| 2 | Plain | 1,025 | 1,026 | 12 / 11 | +1 | +0.083 | -0.00384 |
| 3 | Ratio | 1,000 | 1,007 | 14 / 7 | +7 | +0.579 | -0.00100 |
| 3 | Plain | 980 | 980 | 17 / 17 | +0 | +0.000 | +0.00011 |
| 4 | Ratio | 1,001 | 1,007 | 17 / 11 | +6 | +0.496 | -0.00370 |
| 4 | Plain | 1,005 | 1,009 | 12 / 8 | +4 | +0.331 | -0.00442 |

## What this changes for the student study

Keep the original PR72 split as the reference for any future grouped Transformer comparison. This control provides little basis for changing that split to favor a higher score. It does not show that the split is optimal. Test students against controls on identical memberships or do not draw a student conclusion. Do not transfer lexical accuracies or subtract the historical residual from previous student results.

The input representation uses pretrained WordPiece segmentation, binary unigram and ordered bigram presence. The fixed ratio view rescales those features by fit-only smoothed class log-count ratios. Both views use the same normalization and penalized logistic objective as the previous diagnostic. No pretrained neural weights, teacher outputs, neural inference, pilot prediction caches, original development, historical internal evaluation or sealed SST, IMDb or Yelp tests were used. The broader project remains adaptive; the nominee, deployment recommendation and independent ≥90% release condition are unchanged.

## Verification

[Pre-fit archive](https://pub.hyperagent.com/api/published/pbf01MAW6J6KP_SHPP7SPVZVMGE0WP/sst-rootless-control-prefit-v1.zip) · [Protocol](protocol.json) · [Joint freeze](freeze.json) · [Comparison marker](analysis-start.json) · [Aggregate results](results.json) · [Resample frequencies](frequencies.json) · [Portable verifier](check_results.py) · [Tests](tests.log)

The operator closed all ten new cells before comparison. Newton-CG and L-BFGS-B agreed on 12,094 fresh signs, with a maximum margin difference below 0.00000190. We authenticated 12,094 prior grouped and 9,744 PR63 purged decisions against their two solver outputs. All three contrasts on shared roots reconcile in net decisions and mean loss. The machine-readable `grouped` and `historical` keys inside each paired metric are inherited left and right operands: `add` means restored minus grouped, `residual` means restored minus purged, `old` means grouped minus purged. The full panel is restored minus grouped.

For the full panel we sampled 5,213 represented components with replacement, for the historical panel 4,232. Each population had 20,000 paired draws, retaining whole groups and weighting every sampled root once. Root counts ranged from 5,432 to 8,228 and from 4,369 to 7,071 respectively. Direct index and independent multiplicity calculations agreed throughout. The unordered frequencies contain only aggregate `root count:net change` cells. Exact fraction ordering reproduces ranks 500 and 19,500. No member list, ordered draws, individual scores, labels or model payloads are included. These are conditional sensitivity intervals, not independent-review confidence guarantees; they omit research selection, shared training inputs, refitting and uncertainty over the graph definition.

```sh
sha256sum -c SHA256SUMS
python -B check_results.py
python -B -m unittest -v test_evidence
# Full optional parent checks after extracting the referenced public packages:
python -B check_results.py --prefit ../prefit --grouped /path/to/grouped/results \
  --structural /path/to/PR72 --lexical /path/to/PR63/results \
  --membership /path/to/component-sensitivity/membership.json
```

Public parents: [grouped lexical](https://pub.hyperagent.com/api/published/pbf01MAW6A10D_RT43EFAJJJPF9MQJ/sst-grouped-lexical-results-v1.zip), [PR72 graph](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip), [PR63 lexical](https://pub.hyperagent.com/api/published/pbf01MAW1PDH1_FMS1EWAAJVQFC0EX/sst-lexical-complement-results-v1.zip), [component membership](https://pub.hyperagent.com/api/published/pbf01MAW5Y7CB_ZXYTZ52B81DRMV08/sst-training-component-sensitivity-v1.zip). The portable checks verify commitments and aggregate arithmetic, not reconstruction of private fits or individual decisions. Suggested destination: `experiments/training_rootless_control_v1/results/`.
