# Training phrase overlap changed a Transformer’s internal score by 10.31 points

**When matching phrases were retained, the compact Transformer agreed with 90.90% of omitted training-root labels. With the matched phrases blocked, agreement fell to 80.59%. This is not a 90% SST benchmark result.** The same direction appeared in all ten paired fits. The official development set, historical internal roots and original SST, IMDb and Yelp tests were not evaluated. No new model qualifies for release.

The change was not simply fewer examples. Within each fold, both policies omitted the same complete query sentences, dropped the same number of training phrases, and used identical labels and lengths at every training slot. One policy removed phrases contained inside query sentences. The other removed same-label, same-length phrases that were not contained in a query. The retained phrases can provide much of a sentence and its sentiment even though the complete sentence was withheld.

## Fixed primary result

| Training policy | Correct decisions / 12,094 | Agreement | Mean log loss |
|---|---:|---:|---:|
| Retain matching phrases (`placebo`) | 10,994 | 90.90% | 0.25456 |
| Block matched phrases (`matched_block`) | 9,747 | 80.59% | 0.52079 |
| **Retained − blocked** | **+1,247** | **+10.311 pp** | **−0.26623** |

The locked fold-stratified paired 95% interval was **[+9.501, +11.129] percentage points**. The reported denominator is 6,047 distinct training roots each predicted once per seed per policy, not 12,094 independent sentences. Retention gave 1,510 correct-only decisions against 263 correct only with blocking. It helped on both starts for 459 roots and hurt on both for 48. On 18 roots the effects opposed one another. The remaining roots either changed on just one start or had unchanged correctness. [Report](evidence/report.json) · [Anonymous paired patterns](evidence/audit.json)

| Seed | Blocked correct / 6,047 | Retained correct / 6,047 | Retained-only / blocked-only | Difference |
|---|---:|---:|---:|---:|
| 601 | 4,872 | 5,497 | 756 / 131 | +10.336 pp |
| 607 | 4,875 | 5,497 | 754 / 132 | +10.286 pp |

The sample SD of the two effects was 0.035 pp. Both starts gave the same retained total, not the same sentence decisions. Seeds are paired within fold and the same two pristine starts recur across folds.

| Fold | Query roots | Blocked correct, 601 / 607 | Retained correct, 601 / 607 | Mean Δ pp |
|---|---:|---:|---:|---:|
| 0 | 1,175 | 911 / 933 | 1,065 / 1,068 | +12.298 |
| 1 | 1,244 | 989 / 991 | 1,132 / 1,132 | +11.415 |
| 2 | 1,205 | 986 / 966 | 1,095 / 1,092 | +9.751 |
| 3 | 1,209 | 975 / 972 | 1,091 / 1,091 | +9.719 |
| 4 | 1,214 | 1,011 / 1,013 | 1,114 / 1,114 | +8.402 |

The primary effect pools roots, not five equally weighted fold percentages. It is the mean difference across paired starts. The 20,000 resamples preserve fold sizes, sampling roots within folds and carrying both starts and both policies together, NumPy RNG seed 20270105. This describes the fixed fits and query roots. It does not account for retraining, overlapping training folds, possible related reviews, repeated use of this training corpus or selection across experiments. A separate numerical convolution of the five empirical laws gives [+9.509, +11.121] pp, within one decision at each endpoint. The locked seeded interval remains authoritative.

## Post-hoc: does the gap vary with the amount of text shared?

For each query root, take the longest complete training phrase **present only in the retained condition** and divide its length by the root’s capped content length. Special boundary tokens are excluded. No phrase is counted just because an unrelated word is shared. This grouping was chosen after seeing the primary result. It uses saved decisions, not another model pass.

| Longest exchanged span / root | Roots | Blocked | Retained | Δ pp | Retained-only / blocked-only |
|---|---:|---:|---:|---:|---:|
| No qualifying exchanged span | 273 | 83.88% | 82.97% | −0.92 | 20 / 25 |
| Above 0, below 50% | 497 | 79.07% | 82.39% | +3.32 | 78 / 45 |
| 50% to below 90% | 3,001 | 80.14% | 89.39% | +9.25 | 704 / 149 |
| At least 90% | 2,276 | 81.13% | 95.72% | +14.59 | 708 / 44 |

The largest observed difference was in roots with almost all their text available as a labeled phrase. The small no-span group went in the opposite direction. This is a useful warning, not a causal dose–response estimate: groups differ in sentence length, lexical coverage, difficulty, annotation and potentially other ways. A phrase match does not establish tree ancestry or guarantee that its label equals the whole sentence's. [Raw aggregate strata](evidence/strata.json) · [Independent membership reconstruction](span_strata.py)

## Method and interpretation

- **Original training data only.** The [earlier sparse audit, PR53](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) assigned five folds by a deterministic digest of sorted content WordPiece IDs. The same 6,047 training roots and 60,163 distinct non-root sequences are used here. All ten training-index digests matched. The inherited training cache had previously excluded exact known overlaps; no separate evaluation inputs were accessed for this trial.
- **Exposure definition.** A complete non-root of at least four WordPieces appears contiguously within an omitted root. 5,774 of 6,047 roots contained a qualifying span. Across folds, 40,364 of 40,370 exposed fold–phrase incidences could be paired exactly with non-exposed rows. Six unmatched incidences remained in both conditions. Blocking was extensive, not absolute. The query text determines the diagnostic intervention; its label cannot determine training matches. Each withheld root is fit data only in the other folds, with each fit starting afresh.
- **Student.** The [locked implementation, PR54](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) adds a two-block 64-wide, four-head Transformer with a learned 32→64 lexical projection, 1,062,786 parameters. It inherits pretrained WordPiece tokenization, **not** prior neural weights or teacher supervision. Four full passes, batch size 192, no early stopping. Within each pair the initial state, all training slot labels and lengths, masks, schedules and stochastic streams match. The intentionally exchanged input text differs. This is an internal diagnostic, not a replacement for the prior 9.61M-parameter deployment model.
- **Interpretation.** The earlier [sparse count model](evidence/prior-audit.json) showed +2.8775 pp under the same exposure contrast. The new gap is larger. This is not an isolated architectural effect: the learners and optimization differ. The measured gap does not quantify bias in any other historical model or prove contamination of the official benchmark. Do not subtract it from a dev/test score or use it as a model-improvement claim.

**Recommendation:** assign groups before expanding training phrases, exclude related training phrases from any validation fold used for model selection, and document residual overlap. When reliable tree or review provenance is unavailable, distinguish a token-containment screen from full source-disjointness. The blocked score remains an internal measurement. Neither condition provides independent validation. Keep seed201 as the fixed independent-evaluation nominee and v0.5 as the deployment recommendation. No checkpoint publication.

## Execution, recovery and verification

All 20 fits reached their final endpoints in the original single-writer run, without a restart. All 23,776 updates, 11,888 paired training traces and 40 full model, AdamW and RNG state payloads were checked. All 60 time reservations closed; charged wall time totaled **975.23 s**, summed training segments 974.31 s, process CPU time for those segments 1,923.70 s and cumulative peak RSS 713.65 MiB. The maximum single-arm charge was 63.40 s of 180 s. Shared preparation and validation, pilot, frozen scoring, independent audit and backup transfers are separate overhead. The scoring stage recorded 19.63 wall seconds. The [locked design and timing correction](https://pub.hyperagent.com/api/published/pbf01MAVYA8D1_BRZB6AX4YM73P0JZ/sst-training-span-transformer-prefit-v1.zip) were verified before fitting. The earlier local arithmetic draft omitted the second seed in the total time projection; its corrected total was 1,058.62 s, with no alteration to per-arm limits or the scientific design.

After the all-model freeze, each model was scored once on its own omitted training roots. The independent audit checked every integer argmax, all log losses, pair counts and the seeded interval using different arithmetic and resampling chunk sizes. Maximum absolute log-loss discrepancy was below 7.40 × 10⁻⁸. A separate post-hoc implementation reconstructed all ten training index sets. All five private fold ZIPs passed a fresh download check against 66 original members each. The 40 states occupied 515,826,880 bytes. No model tensors, per-example data, predictions, private locations or learned parameters appear here.

| Record | SHA-256 |
|---|---|
| [Protocol](evidence/protocol.json) | `4d24320a049f06cda83e8e86a71c46a2537df18d8c44f10a34653b37bf95ca8f` |
| [Execution ledger](evidence/execution.json) | `2ab0523f2daf1eb15dfa5d8519aefb3695b6ce48a5dd9198db75936df3c73d2e` |
| [Joint freeze](evidence/freeze.json) | `5676565a3c83a56bfa965ee201e73a0dcfe5ac552b084cd1546966f3726cdd01` |
| [Report](evidence/report.json) | `fcf2f4ca03cfd026f4ed5b2931efd89bf91a6e7aa2807530348f07ddc65ad38b` |
| [Receipt](evidence/receipt.json) | `fc938d31c18440b279f83c7e6c58c002f05f5bbdd6422949d30b6dea7af747c9` |
| [Audit](evidence/audit.json) | `cd0acf480589b10564763c0d53e100ff96ad81e80a9b409f5155f494068a69ab` |

```sh
sha256sum -c SHA256SUMS
python -B verify_span_net_results.py
python -B -m unittest -v test_span_net_results
```

Use `--protocol PATH` for the exact PR54 pre-fit protocol and `--prior PATH` for the original PR53 `aggregate.json` to cross-check previous releases. The verifier and 19 tests are standard-library only. Public checks recompute link, summary and resampling-distribution arithmetic, not private prediction generation or the exact seeded row order. Regenerating `span_strata.py` output requires the authorized private training and prediction cache and NumPy. Suggested additive location: `experiments/training_span_transformer_v1/results-v1/`. Preserve earlier files unchanged.
