# Training-root validation: what changes when matching phrases are blocked?

**Keeping phrases found inside the query sentences raised a sparse probe's training-fold agreement by 2.88 percentage points, even with equal training-set sizes and exactly matched phrase lengths and labels.** The gap was positive in all five folds. This is a warning about how to construct internal comparisons, not an adjustment to subtract from published SST scores.

This is a new **training-only simulation**. It uses 6,047 original training roots, with each complete root assigned to a query fold once, and 60,163 distinct other training sequences. Neither the original development split, the historical 864 internal roots, any test inputs or answers, teacher features nor any trained student was loaded for this analysis. WordPiece segmentation was inherited from the existing pretrained vocabulary. A linear count model is the measurement instrument; **none of these percentages is Transformer accuracy or independent validation**.

## Main result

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
- The [prior root-only count result](prior-readout.json), reused without refitting, was 4,506/6,047 (74.52%). All-exposure purging still leaves 40 more correct decisions (+0.66 pp) than that reference. This is unpaired context only. It is not a causal breakdown of the effect of expansion.

## Every fold

| Fold | Query roots | Roots with a span | Exposed non-roots | Matched drops per arm | Placebo correct | Blocked correct | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,175 | 1,128 | 8,172 | 8,172 | 907 | 869 | +38 |
| 1 | 1,244 | 1,180 | 8,248 | 8,246 | 983 | 950 | +33 |
| 2 | 1,205 | 1,155 | 7,780 | 7,778 | 936 | 909 | +27 |
| 3 | 1,209 | 1,153 | 8,037 | 8,036 | 929 | 893 | +36 |
| 4 | 1,214 | 1,158 | 8,133 | 8,132 | 966 | 926 | +40 |

40,364 of 40,370 **fold–phrase incidences** matched exactly. The same non-root can occur in different fold exposures, so these are not unique phrases. The matched and purged policies were identical in fold 0; their predictions were reused by fit-index digest. Overlapping training folds are not independent replications. No threshold search or significance claim.

## What this changes

For future *internal* expanded-training comparisons, withhold whole query roots and remove corresponding exact contained phrases **before fitting**. Separately report coverage and remaining overlaps. Treat a random root split that leaves phrase exposure as a different, easier diagnostic for this count model. The rule does not protect against shorter spans, longer windows containing a query fragment, paraphrases or shared reviews. It does not demonstrate contamination of the official benchmark and does not estimate the effect on an earlier Transformer or any individual score. Existing records, recommendations and test seals remain unchanged.

## Reproducibility and failure record

The [design](DESIGN.md) fixed the comparison, four-token minimum and exact match before tabulation. Use the same multiset folds as the [earlier training-only readout](https://pub.hyperagent.com/api/published/pbf01MAVW2HCG_QBA1E62RM6K1NFCD/sst-lexical-readout-v1.zip), with the [original clean cache](https://pub.hyperagent.com/api/published/pbf01MAV0NK8H_BMGM6QBMDAZY3S75/sst-fresh-seed-prefit-v1.zip). The [prior phrase-witness audit](https://github.com/maxxie114/sentiment-transformer-experiment/blob/8300039993b851443c2954937e7c1fd6b98653f7/docs/research/SST_PHRASE_COVERAGE_AUDIT_ADDENDUM.md) concerned matching selected tree witnesses rather than this fold comparison. [Measurements](aggregate.json) · [Source](span_probe.py) · [Tests](tests.log)

Two methods (slice lookup and trie traversal) agreed on exposure membership. Separate matching implementations reproduced both exclusion sets. Two sparse solvers (centered LSQR and an intercept-inclusive conjugate-gradient system) agreed on every decision in 19 distinct fit sets. Maximum absolute signed-score difference was under 4.66 × 10⁻¹¹. The complete analysis took 11.96 wall seconds, 20.05 process CPU seconds, peak RSS 239.87 MiB on two threads. This excludes setup, the earlier incomplete attempt, tests and packaging.

The initial implementation stopped before completing the first fold because the penalty cross-check treated repeated WordPiece positions as distinct matrix coordinates. On a synthetic example the stored-entry sum of squares was 3 while the count matrix's squared norm was 5. Coalescing repeated IDs restores the intended multiplicities. Two specific regression tests now cover this case. The design, strata and thresholds did not change. No result from the failed run entered the comparison. The original script and log are retained privately.

```sh
sha256sum -c SHA256SUMS
python -B verify_span.py
python -B -m unittest -q test_public_span
# With the recorded CPU NumPy and SciPy versions, 17 tests total:
python -B -m pytest -q -p no:cacheprovider
```

The public verification checks pins, arithmetic, arm sizes, pair totals, fold counts and stored solver tolerances. Add `--prior PATH` to compare the exact earlier `aggregate.json`. Only an authorized operator with the previous clean training cache can reconstruct memberships and individual model fits; run `span_probe.py --cache CACHE --out NEW_JSON` with two CPU threads. Runtime fields vary. No text, token lists, ordered predictions, model weights or private storage pointers are included. Suggested location: `experiments/training_span_audit_v1/`.
