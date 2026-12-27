# Do different SST students make the same mistakes?

**Of the 119 sentences missed by all twelve models in the previous comparison, 72 were answered correctly by at least one of the 27 other students. But just 21 were recovered by all three seeds of any one alternative recipe.** On the remaining 51 recovered sentences no single recipe succeeded at all three starts. Another **47** were missed by every one of the 43 archived endpoints.

These are **error-overlap counts, not a new accuracy estimate**. No classifier, router, ensemble or selector was fitted. No forward pass was made. All comparisons use cached decisions on the **same repeatedly reused 872 original SST binary development sentences**. The study is retrospective. No SST, IMDb or Yelp test data were accessed. There is no new independent validation and no change in model-release eligibility.

## Two groups, with no duplicate controls

The related block has four [full-root L2-SP controls and four sham siblings](https://pub.hyperagent.com/api/published/pbf01MATZKN0G_8KDVPG4T97366652/sst-full-root-pr27-source-results.zip), plus the eight [lexical transport variants](https://pub.hyperagent.com/api/published/pbf01MAVW9GW6_Q73NEMEYAXVD8JCW/sst-lexical-transport-results-v1.zip). All descend from seed201. Adding the four sham runs to the previously analyzed twelve did not reduce the 119 common misses. The other 27 use three different starts (503, 509, 521) and nine recipes. The confidence branches share early training, and variants share substantial training data, initialization, WordPiece vocabulary and pretrained SST-2 DistilBERT supervision. These are not 43 independent fits. All are students of random-initialization lineage.

| 16 related models ↓ / 27 alternatives → | All correct | Mixed | All wrong |
|---|---:|---:|---:|
| All correct | 489 | 216 | 1 |
| Mixed | 3 | 42 | 2 |
| All wrong | 0 | 72 | 47 |

Disagreement creates opportunities **and** regressions. For example, 217 sentences that all 16 related models classified correctly had at least one mistake among the alternatives. An observed correct alternative is not a rule for recognizing that answer at inference. No evaluation example is picked for training.

## On the same 119 persistent misses

Each row counts the number of sentences with 0, 1, 2 or 3 correct starts for that recipe. Counts overlap across rows; do not add down columns.

| Recipe | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| [Clean replay](https://pub.hyperagent.com/api/published/pbf01MAVBCKB3_GJ5Y020AHJPZZMZD/sst-nine-arm-results-v1.zip) | 82 | 18 | 14 | 5 |
| Edit | 78 | 24 | 14 | 3 |
| Anneal | 77 | 20 | 14 | 8 |
| [Confidence aligned](https://pub.hyperagent.com/api/published/pbf01MAVC9WM4_K9Z1EVYYJDZYY0JM/sst-confidence-results-v1.zip) | 77 | 24 | 11 | 7 |
| Confidence capped | 76 | 24 | 11 | 8 |
| Confidence rotated | 78 | 22 | 12 | 7 |
| [Six blocks](https://pub.hyperagent.com/api/published/pbf01MAVKGGMC_EGGBS19TYPV4A2N9/sst-depth-six-results-v1.zip) | 73 | 23 | 14 | 9 |
| [Type-context](https://pub.hyperagent.com/api/published/pbf01MAVQRSV5_VQV3G1YDPT6VG95J/sst-type-context-results-v1.zip) | 77 | 23 | 12 | 7 |
| [Lexical priming](https://pub.hyperagent.com/api/published/pbf01MAVVXX8F_ZBCJ5T0ERXTB8M1S/sst-lexical-prime-results-v1.zip) | 81 | 19 | 4 | 15 |

## Checking the effect of group size

All four three-member subsets of the original four L2-SP parents had 128–132 common errors, averaging 130.5. The three clean-replay starts had 109. They also had only 613 unanimously correct sentences, versus 718–720 in the related triples. More diversity is not necessarily better performance.

| Comparison | Pairs | Mean disagreement | Mean common errors | Fixed-marginal reference | Mean error Jaccard |
|---|---:|---:|---:|---:|---:|
| Within 16 related endpoints | 120 | 2.03% | 132.48 | 22.90 | 0.883 |
| Among 27, same seed | 108 | 9.42% | 138.31 | 36.91 | 0.635 |
| Among 27, different seeds | 243 | 11.81% | 127.87 | 36.89 | 0.554 |
| Across blocks | 432 | 11.89% | 108.51 | 29.07 | 0.512 |

For a pair with error counts `a,b`, the independent-placement reference is `a × b / 872`. It is not a realistic model of sentence difficulty or a significance test. Jaccard is the pair's error intersection divided by the union, averaged across pairs. The 903 pairs reuse the same models and rows. These aggregates cannot isolate whether disagreements arise from data, seeds or training changes. They motivate testing qualitatively different contextual supervision instead of choosing among these models using dev answers.

## Reproduction boundary

[Design](DESIGN.md) · [Evidence hashes](bindings.json) · [Counts](results.json) · [Operator extraction](overlap.py)

The extractor verifies ordered labels and normalized text by the original row digest, checks the token commitment where present, and binds cache bytes to the earlier reports, freezes, receipts, audits and model identities. The eight historical full-root records have integer predictions and summary metrics but no saved per-sentence logits. For the 35 other records stored logits reproduce the integer argmaxes. Exactly 43 distinct endpoint digests and 37,496 decisions enter the two calculations. A numeric matrix calculation and a separate set calculation agreed exactly on all summaries. This is a cross-check of the same inputs, not an independent sample. Earlier overlap findings informed the [design](DESIGN.md).

```sh
sha256sum -c SHA256SUMS
python verify_overlap.py
python -B -m unittest -q test_verify
# With pinned CPU dependencies, PR27 src, fresh study and evaluator on PYTHONPATH:
python -B -m pytest -q -p no:cacheprovider
```

The public checker verifies all hash bindings internal to this package, cohort totals, marginal bounds, triad arithmetic and pair identities; it does not recover private predictions. An authorized operator with all original private files may run `overlap.py --workspace ROOT --out NEW_JSON` on the pinned two-thread offline environment. The package contains no text, token arrays, labels, ordered predictions, model weights or private file links. Add under `experiments/error_overlap_v1/` without modifying any prior evidence.
