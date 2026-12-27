# The grouped split reduced lexical accuracy on the same training sentences

**The ratio classifier made 67 fewer correct decisions on the same 4,872 sentences.** It fell from 83.888% on the historical fully purged split to 82.512% on the new whole-component split, a change of **−1.375 percentage points**. The plain classifier also declined. Both lost accuracy in each of the four historical query cohorts. Neither result is a Transformer score.

The [pre-fit plan](https://pub.hyperagent.com/api/published/pbf01MAW66A4S_FSTJKM3VAR0D0ABF/sst-grouped-lexical-prefit-v1.zip) specified the ratio model and a material-drop flag of at least 49 net losses on these 4,872 roots. The observed −67 activates the flag. The interval also includes declines of less than one point. The flag describes the point estimate; it is not evidence of a one-point minimum effect.

## The paired comparison

One decision per complete training sentence. Each row compares the **same method and same query roots** across two different training rosters. A repair is a previously incorrect decision that became correct. A regression is the reverse. Positive accuracy changes would favor grouping. Old folds 1–4 supply the comparison; no old fold-0 output was used.

| View | Historical fully purged | Whole component | Repairs / regressions | Net | Change (pp) | Component 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ratio | 4,087/4,872 (83.888%) | 4,020/4,872 (82.512%) | 140 / 207 | -67 | -1.375 | [-2.106, -0.579] |
| Plain | 4,076/4,872 (83.662%) | 4,022/4,872 (82.553%) | 106 / 160 | -54 | -1.108 | [-1.998, -0.225] |

Mean gold log loss also worsened; lower is better.

| View | Historical | Grouped | Change |
|---|---:|---:|---:|
| Ratio | 0.36672 | 0.39092 | +0.02420 |
| Plain | 0.38045 | 0.40093 | +0.02048 |

### Changes by original query cohort

The two right columns show net correct changes and, in parentheses, percentage points. A historical cohort is not a new block. Its queries are distributed across all five new blocks.

| Old cohort | Queries | Ratio net (pp) | Plain net (pp) |
|---|---:|---:|---:|
| 1 | 1,244 | -21 (-1.688) | -13 (-1.045) |
| 2 | 1,205 | -12 (-0.996) | -3 (-0.249) |
| 3 | 1,209 | -16 (-1.323) | -15 (-1.241) |
| 4 | 1,214 | -18 (-1.483) | -23 (-1.895) |
| Total | 4,872 | -67 (-1.375) | -54 (-1.108) |

Original-to-new query intersections, joined by the original root ordinal rather than by array position:

| Old cohort | New 0 | New 1 | New 2 | New 3 | New 4 |
|---|---:|---:|---:|---:|---:|
| 1 | 255 | 232 | 232 | 266 | 259 |
| 2 | 236 | 232 | 258 | 245 | 234 |
| 3 | 227 | 259 | 253 | 228 | 242 |
| 4 | 264 | 254 | 242 | 220 | 234 |
| Total | 982 | 977 | 985 | 959 | 969 |

## All five grouped blocks, a separate population

The grouped run queried all **6,047** complete training sentences once each. These pooled scores have a different denominator from the paired historical comparison. Do not subtract these values from the historical 4,872-root scores. No block, threshold or learner was selected after observing outcomes.

| New block | Ratio correct | Ratio loss | Plain correct | Plain loss |
|---|---:|---:|---:|---:|
| 0 | 960/1,210 (79.339%) | 0.44727 | 982/1,210 (81.157%) | 0.42224 |
| 1 | 986/1,209 (81.555%) | 0.38587 | 998/1,209 (82.548%) | 0.39468 |
| 2 | 1,029/1,210 (85.041%) | 0.35384 | 1,025/1,210 (84.711%) | 0.36807 |
| 3 | 1,000/1,209 (82.713%) | 0.39376 | 980/1,209 (81.059%) | 0.41953 |
| 4 | 1,001/1,209 (82.796%) | 0.39057 | 1,005/1,209 (83.127%) | 0.39848 |
| Total | 4,976/6,047 (82.289%) | 0.39426 | 4,990/6,047 (82.520%) | 0.40060 |

### Balanced counts did not imply balanced classes

Each new block withheld 13,242 rows and left 52,968 fit rows. The fit population includes complete sentences and shorter non-root inputs; the query population contains complete roots only. These aggregate class counts were tabulated after the joint freeze.

| New block | Positive fit rows | Fit share | Positive queries | Query share |
|---|---:|---:|---:|---:|
| 0 | 30,310 | 57.22% | 551 | 45.54% |
| 1 | 29,518 | 55.73% | 645 | 53.35% |
| 2 | 29,225 | 55.17% | 647 | 53.47% |
| 3 | 29,466 | 55.63% | 661 | 54.67% |
| 4 | 29,305 | 55.33% | 670 | 55.42% |

The lowest ratio score was on new block 0. Its query-positive share was 45.54%, compared with 57.22% among fit inputs. That difference is descriptive; it does not establish why this block was harder. No rebalancing was performed.

## Interpretation for the Transformer study

- The [historical fully purged protocol](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) removed qualifying non-roots inside query sentences. The new [whole-component partition](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43605a74026e17f1dd0199575c90d375c7b3b2f1) assigns whole groups connected by complete containment of inputs with at least four content WordPieces or identical token multisets. No such component crosses blocks. These groups are not known review IDs.
- Training size changes as well. The four old fits averaged 56,942.5 inputs. Each new fit had 52,968, about **6.98% fewer** compared with that unweighted mean. Each new block also withheld 3,319–4,482 rows in components with no complete sentence root. Thus these measurements do not isolate the effect of structural links, establish leakage or show how a Transformer will respond. A distinct future check could retain all rootless components while holding every root-bearing assignment fixed.
- The [PR67 component sensitivity study](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dfd65e85cb07407d85b1c2458b41cd815cc87a89) changed how *existing student decisions* were summarized. Here the lexical learners were **refit** on different inputs. The two studies answer different questions. It would be incorrect to subtract this loss from a student score, or to claim the previous student improvement disappears.
- These are adaptive training-fold diagnostics, not independent validation. The vocabulary uses inherited WordPiece segmentation, but there is no neural teacher, pretrained parameter, student inference or ensemble. The historical internal, development, original SST, IMDb and Yelp tests remain closed. Seed201, v0.5 and the independent ≥90% release requirement remain unchanged.

## Checks and uncertainty

We reproduced both allocation implementations and all five query and fit commitments. The PR63 `linear.py` file was unchanged. Plain uses binary unigram and ordered bigram presence. Ratio rescales those columns by smoothed class log-count ratios computed on fit inputs only. Both use row normalization, an intercept, and the same penalized logistic objective. Independent count checks reproduced the vocabulary and scales. Newton-CG and L-BFGS-B agreed on all 12,094 fresh classifications; the largest absolute margin difference was below 0.00000146. All ten fits closed before the first comparison. The two earlier solvers also agreed on 9,744 eligible historical classifications. Prior counts and losses matched PR63, and scalar checks reproduced the paired decisions and loss arithmetic.

The component intervals use the same 4,232 represented groups as the [membership receipt](https://pub.hyperagent.com/api/published/pbf01MAW5Y7CB_ZXYTZ52B81DRMV08/sst-training-component-sensitivity-v1.zip). Each of 20,000 paired draws samples 4,232 groups with replacement, keeping their roots together. The denominator is the actual number of sampled roots, **not twice that count**. It ranged from 4,373 to 7,126. The two views use the same draws. Direct indexing and independent multiplicity checks agreed on every numerator and denominator. The published frequencies record `root count:net change` for aggregate resamples only. The portable verifier orders their exact fractions and selects ranks 500 and 19,500. The interval is conditional on the fitted models and this particular definition of a group. It omits retraining, shared-fit and research-selection uncertainty.

### Portable verification

[Protocol](protocol.json) · [Joint freeze](freeze.json) · [Comparison marker](analysis-start.json) · [Results](results.json) · [Resample frequencies](frequencies.json) · [Checks](verify_results.py) · [Test log](tests.log)

```sh
sha256sum -c SHA256SUMS
python -B verify_results.py
python -B -m unittest -v test_results
# With this study's pre-fit folder and all three extracted prior inputs:
python -B verify_results.py --prefit ../prefit --lexical /path/to/PR63/results \
  --structural /path/to/PR72 --membership /path/to/component-sensitivity/membership.json
```

The standard-library verifier checks all 25 reported rows, the original solver and split commitments, aggregate identities, planning flag and exact quantiles. Optional parents: [PR63 results](https://pub.hyperagent.com/api/published/pbf01MAW1PDH1_FMS1EWAAJVQFC0EX/sst-lexical-complement-results-v1.zip), [PR72](https://pub.hyperagent.com/api/published/pbf01MAW5NQ3Z_56FPB1XF24RF3RSD/sst-training-component-feasibility-v1.zip), [component sensitivity](https://pub.hyperagent.com/api/published/pbf01MAW5Y7CB_ZXYTZ52B81DRMV08/sst-training-component-sensitivity-v1.zip). Public data cannot reproduce private fits, source examples, individual classifications or the allocation from raw content. Those checks were performed by the operator. No weights, individual predictions, training labels, texts or private recovery locations are included. Suggested destination: `experiments/training_grouped_lexical_v1/results/`.
